#!/usr/bin/env python3
"""Verify internal top-level module dependency ordering inside `par1-reader`.

Every non-test `crate::<module>` reference across `crates/par1-reader/src/`
must stay at the same rank or point strictly downward (`rank[src] >= rank[dst]`).
The allowlist of reverse edges is empty, so any upward dependency is rejected
immediately.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

READER_SRC = Path(__file__).resolve().parent.parent / "crates" / "par1-reader" / "src"

# Modules ordered from foundational helpers (lowest rank) to the public
# reader driver facade (highest rank). Edges must satisfy
# `MODULE_RANK[src] >= MODULE_RANK[dst]`.
MODULE_RANK: dict[str, int] = {
    # foundation: storage I/O helpers, row selections, raw stat bound validation
    "io": 0,
    "selection": 0,
    "stat_bounds": 0,
    # configuration: read configuration value types
    "settings": 1,
    # metadata: footer decoding, leaf mappings, and page-index/bloom loaders
    "metadata": 2,
    # page and column primitives: page buffers/streaming, filter AST/eval, column transforms
    "page": 3,
    "filter": 3,
    "col_ops": 3,
    # encoding and pruning: value decoders and metadata pruning
    "value": 4,
    "pruning": 4,
    # leaf cursors: row-aligned and repeated leaf decoders
    "leaf": 5,
    "nested": 5,
    # raw-page predicate offload
    "scan_filter": 6,
    # file and row-group decoding state machine
    "decoder": 7,
    # sync and async reader wrappers
    "reader": 8,
}

# Crate-root helper items referenced via `crate::<item>` rather than submodules.
ROOT_ITEMS: frozenset[str] = frozenset({"nyi"})

# Expected to remain empty (no reverse dependencies allowed).
ALLOWED_REVERSE_EDGES: dict[tuple[str, str], str] = {}

CFG_TEST_RE = re.compile(r"^#\[cfg\((?:test|all\(test\b)")
CRATE_REF_RE = re.compile(r"\bcrate::\s*(?:(\{)|([a-z_][a-z0-9_]*)\b)")
IDENT_HEAD_RE = re.compile(r"\s*([a-z_][a-z0-9_]*)\b")
IGNORED_PATH_HEADS: frozenset[str] = frozenset({"self", "super", "crate"})


def iter_crate_refs(cleaned: str) -> list[str]:
    """Return top-level identifiers referenced via `crate::foo` or `crate::{a, b}`."""
    refs: list[str] = []
    n = len(cleaned)
    for match in CRATE_REF_RE.finditer(cleaned):
        if match.group(2) is not None:
            ident = match.group(2)
            if ident not in IGNORED_PATH_HEADS:
                refs.append(ident)
            continue
        # Braced multi-import: collect the leading identifier of each depth-1 entry.
        i = match.end()
        depth = 1
        entry_start = i
        while i < n and depth > 0:
            ch = cleaned[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    head = IDENT_HEAD_RE.match(cleaned[entry_start:i])
                    if head and head.group(1) not in IGNORED_PATH_HEADS:
                        refs.append(head.group(1))
            elif ch == "," and depth == 1:
                head = IDENT_HEAD_RE.match(cleaned[entry_start:i])
                if head and head.group(1) not in IGNORED_PATH_HEADS:
                    refs.append(head.group(1))
                entry_start = i + 1
            i += 1
    return refs


def strip_comments_and_cfg_test(text: str) -> str:
    """Drop comments and `#[cfg(test)]` / `#[cfg(all(test, ...))]` items."""
    out: list[str] = []
    lines = text.splitlines(keepends=True)
    in_block_comment = 0
    i = 0

    def strip_line_comments(line: str) -> str:
        nonlocal in_block_comment
        res: list[str] = []
        j = 0
        n = len(line)
        in_str = False
        while j < n:
            ch = line[j]
            nxt = line[j + 1] if j + 1 < n else ""
            if in_block_comment > 0:
                if ch == "/" and nxt == "*":
                    in_block_comment += 1
                    j += 2
                elif ch == "*" and nxt == "/":
                    in_block_comment -= 1
                    j += 2
                else:
                    j += 1
                continue
            if in_str:
                if ch == "\\" and j + 1 < n:
                    j += 2
                    continue
                if ch == '"':
                    in_str = False
                j += 1
                continue
            if ch == '"':
                in_str = True
                j += 1
                continue
            if ch == "/" and nxt == "/":
                break
            if ch == "/" and nxt == "*":
                in_block_comment += 1
                j += 2
                continue
            res.append(ch)
            j += 1
        return "".join(res)

    while i < len(lines):
        code = strip_line_comments(lines[i])
        stripped = code.lstrip()
        if CFG_TEST_RE.match(stripped):
            i += 1
            while i < len(lines):
                attr_code = strip_line_comments(lines[i])
                if attr_code.lstrip().startswith("#[") or not attr_code.strip():
                    i += 1
                else:
                    break
            depth = 0
            seen_brace = False
            while i < len(lines):
                item_code = strip_line_comments(lines[i])
                depth += item_code.count("{") - item_code.count("}")
                if "{" in item_code:
                    seen_brace = True
                i += 1
                if seen_brace and depth <= 0:
                    break
                if not seen_brace and ";" in item_code:
                    break
            continue
        out.append(code)
        i += 1
    return "\n".join(out)


def is_test_path(rel: Path) -> bool:
    return (
        "tests" in rel.parts
        or rel.name == "tests.rs"
        or rel.name.endswith("_tests.rs")
    )


def collect_edges() -> tuple[set[str], dict[tuple[str, str], list[str]]]:
    unknown_modules: set[str] = set()
    edges: dict[tuple[str, str], set[str]] = {}
    for rs_path in sorted(READER_SRC.rglob("*.rs")):
        rel = rs_path.relative_to(READER_SRC)
        if rel == Path("lib.rs") or is_test_path(rel):
            continue
        src_mod = rel.stem if len(rel.parts) == 1 else rel.parts[0]
        if src_mod not in MODULE_RANK:
            unknown_modules.add(src_mod)
            continue
        cleaned = strip_comments_and_cfg_test(rs_path.read_text(encoding="utf-8"))
        for dst_mod in iter_crate_refs(cleaned):
            if dst_mod == src_mod or dst_mod in ROOT_ITEMS:
                continue
            if dst_mod not in MODULE_RANK:
                unknown_modules.add(dst_mod)
                continue
            edges.setdefault((src_mod, dst_mod), set()).add(rel.as_posix())
    return unknown_modules, {edge: sorted(files) for edge, files in sorted(edges.items())}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strict-allowlist",
        action="store_true",
        help="Fail when an allowlisted reverse edge has already been removed.",
    )
    args = parser.parse_args()

    if not READER_SRC.is_dir():
        print(f"error: reader source directory not found: {READER_SRC}", file=sys.stderr)
        return 1

    unknown_modules, edges = collect_edges()
    failed = False

    if unknown_modules:
        failed = True
        print("error: unclassified top-level module(s) in par1-reader:", file=sys.stderr)
        for mod in sorted(unknown_modules):
            print(f"  - {mod}", file=sys.stderr)

    reverse_edges = {
        edge: files
        for edge, files in edges.items()
        if MODULE_RANK[edge[0]] < MODULE_RANK[edge[1]]
    }

    unexpected = {edge: files for edge, files in reverse_edges.items() if edge not in ALLOWED_REVERSE_EDGES}
    if unexpected:
        failed = True
        print("error: disallowed upward module import(s) in par1-reader:", file=sys.stderr)
        for (src, dst), files in sorted(unexpected.items()):
            print(
                f"  - {src} (rank {MODULE_RANK[src]}) -> {dst} (rank {MODULE_RANK[dst]}): "
                + ", ".join(files),
                file=sys.stderr,
            )

    stale = sorted(set(ALLOWED_REVERSE_EDGES) - set(reverse_edges))
    if stale:
        prefix = "error" if args.strict_allowlist else "note"
        if args.strict_allowlist:
            failed = True
        stream = sys.stderr if args.strict_allowlist else sys.stdout
        print(f"{prefix}: allowlisted reverse edge(s) cleared and ready to drop:", file=stream)
        for src, dst in stale:
            print(f"  - {src} -> {dst} ({ALLOWED_REVERSE_EDGES[(src, dst)]})", file=stream)

    if failed:
        return 1
    print(
        f"ok: {len(edges)} module edges checked in par1-reader "
        f"({len(reverse_edges)} allowlisted reverse edges, 0 unexpected)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
