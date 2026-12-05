//! Tiled zero-copy streaming for large compressed PLAIN `BYTE_ARRAY` view pages.

use par1_format::errors::{ParquetError, Result};
use par1_ir::Mask;
use par1_kernel::plain::decode_bytes::decode_views_available;
use par1_kernel::spread::spread_in_place;

use super::super::bytes::PendingViewBuffer;
use super::super::page::{DataHeader, DecompressingPage, Pages};
use super::super::value::{ValueDecoder, Values};
use super::FlatLeaf;
use super::page_decoder::{PageDecoder, prepare_stream_levels};

/// Decodes `rem` consecutive PLAIN byte-array values from `stream` into
/// `views_vec` in L2-hot tiles of `tile_step` bytes without creating any
/// immutable `Bytes` alias while filling.
#[expect(
    clippy::too_many_arguments,
    reason = "internal tiled zero-copy PLAIN view decoder"
)]
fn decode_plain_views_tiled(
    pages: &mut Pages,
    stream: &mut DecompressingPage,
    val_pos: &mut usize,
    mut rem: usize,
    utf8: bool,
    future_buf_idx: u32,
    views_vec: &mut Vec<u128>,
    any_long: &mut bool,
    tile_step: usize,
) -> Result<()> {
    let total_size = stream.uncompressed_size();
    while rem > 0 {
        if stream.avail_len().saturating_sub(*val_pos) < 4 && !stream.is_done() {
            let target = (*val_pos).saturating_add(tile_step).min(total_size);
            pages.fill_decompressing_to(stream, target)?;
        }
        let avail = stream.avail();
        let decoded = decode_views_available(
            &avail[*val_pos..],
            rem,
            utf8,
            future_buf_idx,
            *val_pos,
            views_vec,
        )?;
        *val_pos += decoded.bytes;
        *any_long |= decoded.any_long;
        rem -= decoded.values;
        if rem == 0 {
            break;
        }
        let Some(abs_need) = val_pos.checked_add(decoded.next_needed) else {
            return Err(ParquetError::EOF(
                "PLAIN byte array value extends past end of page".to_string(),
            ));
        };
        if abs_need > total_size || stream.is_done() {
            return Err(ParquetError::EOF(format!(
                "PLAIN byte array page ended before {rem} values"
            )));
        }
        let target = abs_need
            .max(stream.avail_len().saturating_add(tile_step))
            .min(total_size);
        pages.fill_decompressing_to(stream, target)?;
        if abs_need > stream.avail_len() {
            return Err(ParquetError::EOF(format!(
                "PLAIN byte array page ended before {rem} values"
            )));
        }
    }
    Ok(())
}

impl<F: ValueDecoder> FlatLeaf<F> {
    /// Finishes decompressing a tiled zero-copy `stream`, seals it into an
    /// immutable [`PageBuffer`](super::super::page::PageBuffer), registers it
    /// via `pending`, and installs any unread tail of the page into
    /// [`PageStage::Materialized`](super::page_decoder::PageStage::Materialized).
    #[expect(
        clippy::too_many_arguments,
        reason = "shared tiled zero-copy page sealing helper"
    )]
    pub(super) fn finish_tiled_zero_copy_page(
        &mut self,
        header: &DataHeader,
        mut stream: DecompressingPage,
        pending: PendingViewBuffer,
        values_start: usize,
        end_pos: usize,
        consumed: usize,
        keep: bool,
        share_remainder: bool,
    ) -> Result<()> {
        // Complete decompression before sealing into immutable `Bytes` so the
        // `Vec<u8>` is never aliased while writing.
        if !stream.is_done() {
            self.pages.finish_decompressing(&mut stream)?;
        }
        let buffer = stream.into_page_buffer()?;
        let id = self.next_id;
        self.next_id += 1;
        let views = self.values.as_views().expect("checked by caller");
        views.finish_pending_page_buffer(pending, id, &buffer, keep)?;
        if consumed < header.rows {
            self.load_buffer_with_id(header, buffer, header.rows, consumed, id)?;
            let data = self
                .page
                .as_mut()
                .and_then(PageDecoder::as_materialized_mut)
                .expect("load_buffer_with_id sets Materialized");
            if share_remainder {
                data.shared_zero_copy = true;
            }
            if self.nullable {
                data.levels_mut().skip(consumed)?;
            }
            if let Values::Plain { pos, .. } = data.values_mut() {
                *pos = end_pos - values_start;
            }
        }
        Ok(())
    }

    /// Decodes `want` rows of a newly opened large compressed `PLAIN`
    /// `BYTE_ARRAY` page directly in L2-hot 64-128 KiB tiles, then finishes
    /// any remaining tail and seals the backing `Vec<u8>` once into an
    /// immutable zero-copy page buffer so no buffer aliasing ever occurs.
    pub(super) fn read_plain_views_tiled_zero_copy(
        &mut self,
        header: &DataHeader,
        want: usize,
        keep: bool,
    ) -> Result<bool> {
        let Some(mut stream) = self.pages.begin_decompress(&header.body)? else {
            return Ok(false);
        };
        let tile_step = (stream.preferred_tile_bytes() * 2).clamp(64 << 10, 128 << 10);
        let (mut levels, values_start) = prepare_stream_levels(
            &mut self.pages,
            &mut stream,
            header,
            self.nullable,
            &mut self.scratch_levels,
        )?;
        let mut val_pos = values_start;
        let mut pending = {
            let views = self.values.as_views().expect("checked by caller");
            views.reserve_views(want)?;
            views.begin_pending_page_buffer()?
        };
        let future_buf_idx = pending.index();
        let mut any_long = false;

        {
            let Self {
                pages,
                values: decoder,
                scratch,
                batch,
                nullable,
                ..
            } = self;
            let views = decoder.as_views().expect("checked by caller");
            let utf8 = views.is_utf8();
            let views_vec = views.views_mut();

            if !*nullable {
                decode_plain_views_tiled(
                    pages,
                    &mut stream,
                    &mut val_pos,
                    want,
                    utf8,
                    future_buf_idx,
                    views_vec,
                    &mut any_long,
                    tile_step,
                )?;
                batch.valid(want);
            } else {
                let mut rows_done = 0usize;
                while rows_done < want {
                    let rem = want - rows_done;
                    let all_valid = levels.skip_max_runs(rem)?;
                    if all_valid > 0 {
                        decode_plain_views_tiled(
                            pages,
                            &mut stream,
                            &mut val_pos,
                            all_valid,
                            utf8,
                            future_buf_idx,
                            views_vec,
                            &mut any_long,
                            tile_step,
                        )?;
                        batch.valid(all_valid);
                        rows_done += all_valid;
                        continue;
                    }
                    let chunk_rows = rem.min(1024);
                    scratch.truncate(0);
                    let nulls = levels.decode_validity(chunk_rows, scratch)?;
                    let valid_count = chunk_rows - nulls;
                    if valid_count == 0 {
                        views_vec.resize(views_vec.len() + chunk_rows, 0);
                        batch.null(chunk_rows);
                    } else if nulls == 0 {
                        decode_plain_views_tiled(
                            pages,
                            &mut stream,
                            &mut val_pos,
                            chunk_rows,
                            utf8,
                            future_buf_idx,
                            views_vec,
                            &mut any_long,
                            tile_step,
                        )?;
                        batch.valid(chunk_rows);
                    } else {
                        let start_len = views_vec.len();
                        decode_plain_views_tiled(
                            pages,
                            &mut stream,
                            &mut val_pos,
                            valid_count,
                            utf8,
                            future_buf_idx,
                            views_vec,
                            &mut any_long,
                            tile_step,
                        )?;
                        let mask = Mask::new(scratch.as_slice(), 0, chunk_rows)?;
                        spread_in_place(views_vec, start_len, &mask)?;
                        batch.bits(scratch.as_slice(), chunk_rows, valid_count);
                    }
                    rows_done += chunk_rows;
                }
            }
        }

        pending.record_long(any_long);
        self.finish_tiled_zero_copy_page(
            header,
            stream,
            pending,
            values_start,
            val_pos,
            want,
            keep,
            true,
        )?;
        Ok(true)
    }
}
