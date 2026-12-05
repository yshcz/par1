//! Nullability predicate evaluation (`IsNull` / `IsNotNull`) for [`FlatLeaf`],
//! exploiting page header metadata and uncompressed Data Page v2 levels before
//! touching page value payloads.

use par1_format::errors::{ParquetError, Result};
use par1_ir::Bitmap;
use par1_ir::bit::BitChunks;
use par1_ir::bitmap::BitBufferBuilder;
use par1_kernel::bitpack::low_bits;
use par1_kernel::levels::LevelDecoder;

use super::super::page::{DataHeader, DataKind};
use super::super::value::ValueDecoder;
use super::FlatLeaf;
use super::page_decoder::{PageDecoder, PageStage, validate_sparse_location};

/// Returns whether a data page has a constant nullability result (`Some(true)`
/// for all-null, `Some(false)` for all-non-null) known from header metadata
/// alone, without reading or decompressing the page body.
fn constant_page_nullability(nullable: bool, header: &DataHeader) -> Option<bool> {
    if !nullable {
        return Some(false);
    }
    match header.kind {
        DataKind::V2 {
            num_nulls: Some(0),
            num_values,
            ..
        } if num_values as usize == header.rows => Some(false),
        DataKind::V2 {
            num_nulls: Some(nn),
            num_values,
            ..
        } if nn == num_values && num_values as usize == header.rows => Some(true),
        _ => None,
    }
}

/// Decodes `n` definition levels and appends `IsNull` (`keep_nulls = true`) or
/// `IsNotNull` (`keep_nulls = false`) bits to `out`, returning the count of
/// non-null (valid) rows consumed.
fn append_null_eval(
    levels: &mut LevelDecoder<'_>,
    n: usize,
    keep_nulls: bool,
    scratch: &mut BitBufferBuilder,
    out: &mut BitBufferBuilder,
) -> Result<usize> {
    scratch.truncate(0);
    let nulls = levels.decode_validity(n, scratch)?;
    let valid = n - nulls;
    if nulls == 0 {
        out.append_n(n, !keep_nulls);
    } else if valid == 0 {
        out.append_n(n, keep_nulls);
    } else if !keep_nulls {
        out.append_packed_range(0..n, scratch.as_slice());
    } else {
        let chunks = BitChunks::new(scratch.as_slice(), 0, n);
        for w in &chunks {
            out.append_word(!w, 64);
        }
        let rem = chunks.remainder_len();
        if rem > 0 {
            out.append_word(!chunks.remainder_bits() & low_bits(rem as u32), rem);
        }
    }
    Ok(valid)
}

impl<F: ValueDecoder> FlatLeaf<F> {
    pub(super) fn eval_nulls_rows(&mut self, n: usize, keep_nulls: bool) -> Result<Bitmap> {
        let n = n.min(usize::try_from(self.rows_left).unwrap_or(usize::MAX));
        let mut out = BitBufferBuilder::new(n);
        let mut done = 0usize;
        while done < n {
            if self.retire_page_if_empty()? {
                continue;
            }
            if let Some(page) = self.page.as_mut() {
                let rows_left = page.rows_left();
                let k = (n - done).min(rows_left);
                match &mut page.stage {
                    PageStage::Parsed { header, .. } => {
                        if let Some(all_null) = constant_page_nullability(self.nullable, header) {
                            let bit = if all_null { keep_nulls } else { !keep_nulls };
                            out.append_n(k, bit);
                            page.advance(k);
                            done += k;
                            self.cursor_row += k as u64;
                            self.retire_page_if_empty()?;
                            continue;
                        }
                        // Mixed-null page entered via a prior skip: promote
                        // to LevelsOpened (no value decompression) or full
                        // Materialized page.
                        let page = self.page.take().expect("checked Some above");
                        let rows_consumed = page.rows_consumed;
                        let PageStage::Parsed { header, .. } = page.stage else {
                            unreachable!()
                        };
                        if let DataKind::V2 {
                            rep_levels_len,
                            def_levels_len,
                            ..
                        } = header.kind
                        {
                            self.load_v2_levels_only(
                                header,
                                rep_levels_len,
                                def_levels_len,
                                rows_consumed,
                            )?;
                        } else {
                            self.page = Some(PageDecoder::parsed(header, rows_consumed, false));
                            self.materialize_page()?;
                        }
                        continue;
                    }
                    PageStage::LevelsOpened { levels, .. } => {
                        if !self.nullable {
                            out.append_n(k, !keep_nulls);
                        } else {
                            append_null_eval(
                                levels.get_mut(),
                                k,
                                keep_nulls,
                                &mut self.scratch,
                                &mut out,
                            )?;
                        }
                        page.advance(k);
                        done += k;
                        self.cursor_row += k as u64;
                        self.retire_page_if_empty()?;
                        continue;
                    }
                    PageStage::DictKeysOpened {
                        pinned,
                        values_consumed,
                        ..
                    } => {
                        let dk = pinned.get_mut();
                        let valid = if !self.nullable {
                            out.append_n(k, !keep_nulls);
                            k
                        } else {
                            append_null_eval(
                                &mut dk.levels,
                                k,
                                keep_nulls,
                                &mut self.scratch,
                                &mut out,
                            )?
                        };
                        if k < rows_left && valid > 0 {
                            dk.indices.skip(valid)?;
                        }
                        *values_consumed += valid;
                        page.advance(k);
                        done += k;
                        self.cursor_row += k as u64;
                        self.retire_page_if_empty()?;
                        continue;
                    }
                    PageStage::Decompressing {
                        levels,
                        deferred_value_skips,
                        ..
                    } => {
                        let valid = if !self.nullable {
                            out.append_n(k, !keep_nulls);
                            k
                        } else {
                            append_null_eval(
                                levels.decoder_mut(),
                                k,
                                keep_nulls,
                                &mut self.scratch,
                                &mut out,
                            )?
                        };
                        *deferred_value_skips += valid;
                        page.advance(k);
                        done += k;
                        self.cursor_row += k as u64;
                        self.retire_page_if_empty()?;
                        continue;
                    }
                    PageStage::Materialized(data) => {
                        let valid = if !self.nullable {
                            out.append_n(k, !keep_nulls);
                            k
                        } else {
                            append_null_eval(
                                data.levels_mut(),
                                k,
                                keep_nulls,
                                &mut self.scratch,
                                &mut out,
                            )?
                        };
                        data.deferred_value_skips += valid;
                        page.advance(k);
                        done += k;
                        self.cursor_row += k as u64;
                        self.retire_page_if_empty()?;
                        continue;
                    }
                }
            }

            let Some(header) = self.next_data_page()? else {
                break;
            };
            validate_sparse_location(&header, self.cursor_row)?;
            if header.rows == 0 {
                continue;
            }
            if let Some(all_null) = constant_page_nullability(self.nullable, &header) {
                let bit = if all_null { keep_nulls } else { !keep_nulls };
                if header.rows <= n - done {
                    out.append_n(header.rows, bit);
                    done += header.rows;
                    self.cursor_row += header.rows as u64;
                    self.pages.record_page_skipped();
                } else {
                    self.page = Some(PageDecoder::parsed(header, 0, true));
                }
            } else if let DataKind::V2 {
                rep_levels_len,
                def_levels_len,
                ..
            } = header.kind
            {
                self.load_v2_levels_only(header, rep_levels_len, def_levels_len, 0)?;
            } else {
                self.load(&header)?;
            }
        }

        if done == 0 && n > 0 {
            return Err(ParquetError::General(format!(
                "column chunk read no row of the {} it has left",
                self.rows_left
            )));
        }
        self.rows_left -= done as u64;
        Ok(out.finish_bitmap())
    }
}
