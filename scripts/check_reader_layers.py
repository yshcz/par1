#!/usr/bin/env python3
"""Verify `par1-reader` module layering and workspace-wide module acyclicity.

Checks two properties across production Rust source files (excluding tests and
`#[cfg(test)]` / `#[cfg(all(test, ...))]` items):

1. Every cross-module reference inside `crates/par1-reader/src/` points
   strictly downward in `MODULE_RANK` (`rank[src] > rank[dst]`, so there are
   no upward dependencies and no horizontal edges between modules sharing a
   rank).
2. Every workspace crate under `crates/*/src/` has zero strongly connected
   components (SCCs) of size > 1 at the top-level module granularity and across
   non-containment file-level dependencies (checking both the graph without
   parent-to-descendant edges and the graph without descendant-to-parent edges,
   so sibling cycles and indirect cycles leaving a parent subtree are both
   rejected while idiomatic `mod.rs` <-> child-module coordination is allowed).
   `pub(in ...)` visibility qualifiers are stripped because they restrict
   access rather than importing items.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
CRATES_DIR = REPO_ROOT / "crates"
READER_SRC = CRATES_DIR / "par1-reader" / "src"

# Modules in `par1-reader` ordered from foundational helpers (lowest rank) to
# the public reader driver facade (highest rank). Edges between distinct
# top-level modules must satisfy `MODULE_RANK[src] > MODULE_RANK[dst]`.
MODULE_RANK: dict[str, int] = {
    # foundation: storage I/O helpers, row selections, raw stat bound validation
    "io": 0,
    "selection": 0,
    "stat_bounds": 0,
    # configuration: read configuration value types
    "settings": 1,
    # metadata: footer decoding, leaf mappings, and page-index/bloom loaders
    "metadata": 2,
    # page and column primitives: page buffers/streaming, filter AST/matching, column transforms
    "page": 3,
    "filter": 3,
    "transform": 3,
    # encoding and pruning: value decoders and metadata pruning
    "value": 4,
    "pruning": 4,
    # row-aligned leaf cursor
    "leaf": 5,
    # repeated/nested leaf cursors (strictly above `leaf`)
    "nested": 6,
    # raw-page predicate offload
    "page_filter": 7,
    # in-memory row-group decoding engine
    "decode": 8,
    # pull-driven file scan state machine
    "scan": 9,
    # sync and async storage I/O drivers and dispatchers
    "driver": 10,
}

# Crate-root helper items in `par1-reader` referenced via `crate::<item>`.
ROOT_ITEMS: frozenset[str] = frozenset({"nyi"})

# Expected to remain empty (no reverse dependencies allowed).
ALLOWED_REVERSE_EDGES: dict[tuple[str, str], str] = {}

IDENT_CHARS_START = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_")
IDENT_CHARS = IDENT_CHARS_START | set("0123456789")

CFG_TEST_RE = re.compile(r"^#\[\s*cfg\s*\(\s*(?:test\s*\)|all\s*\(\s*test\b)")
PUB_IN_VIS_RE = re.compile(r"\bpub\s*\(\s*in\s+[^)]+\)")
USE_STMT_RE = re.compile(
    r"\b(?:(pub(?:\s*\([^)]*\))?)\s+)?use\s+(?!<)([^;]+);",
    re.DOTALL,
)
BARE_CHILD_PATH_RE = re.compile(r"(?<!::)(?<!\.)\b([a-z_][a-z0-9_]*)\s*::")
INLINE_PATH_RE = re.compile(
    r"(?:\$crate|\bcrate|\bsuper|\bself)(?:\s*::\s*[A-Za-z_][A-Za-z0-9_]*)+"
)


def is_ident_start(ch: str) -> bool:
    return ch in IDENT_CHARS_START


def is_ident_char(ch: str) -> bool:
    return ch in IDENT_CHARS


def strip_comments_and_literals(text: str) -> str:
    """Replace Rust comments and string/byte/char literal bodies with spaces.

    Newlines are preserved so line structure remains intact. Handles nested
    block comments, raw strings (`r#"..."#`, `br#"..."#`, `cr#"..."#`),
    escaped quotes, and distinguishes char literals (`'"'`, `'\\''`) from
    lifetimes (`'a`, `'static`).
    """
    out: list[str] = []
    n = len(text)
    i = 0
    block_depth = 0
    prev_sig = ""

    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""

        if block_depth > 0:
            if ch == "/" and nxt == "*":
                block_depth += 1
                out.append("  ")
                i += 2
            elif ch == "*" and nxt == "/":
                block_depth -= 1
                out.append("  ")
                i += 2
            elif ch == "\n":
                out.append("\n")
                i += 1
            else:
                out.append(" ")
                i += 1
            continue

        # Line comment.
        if ch == "/" and nxt == "/":
            while i < n and text[i] != "\n":
                out.append(" ")
                i += 1
            continue

        # Block comment.
        if ch == "/" and nxt == "*":
            block_depth = 1
            out.append("  ")
            i += 2
            continue

        # Raw strings: r"...", r#"..."#, br#"..."#, cr#"..."#.
        if ch in ("r", "b", "c") and not is_ident_char(prev_sig):
            k = i
            if ch in ("b", "c") and nxt == "r":
                k += 2
            elif ch == "r":
                k += 1
            else:
                k = -1
            if k != -1:
                hashes = 0
                while k < n and text[k] == "#":
                    hashes += 1
                    k += 1
                if k < n and text[k] == '"':
                    out.append(" " * (k - i + 1))
                    i = k + 1
                    closing = '"' + "#" * hashes
                    while i < n:
                        if text.startswith(closing, i):
                            out.append(" " * len(closing))
                            i += len(closing)
                            break
                        out.append("\n" if text[i] == "\n" else " ")
                        i += 1
                    prev_sig = '"'
                    continue

        # Normal, byte, or C string literals.
        if ch == '"' or (ch in ("b", "c") and nxt == '"' and not is_ident_char(prev_sig)):
            start = i
            i += 2 if ch != '"' else 1
            out.append(" " * (i - start))
            while i < n:
                c = text[i]
                if c == "\\" and i + 1 < n:
                    out.append("\n" if c == "\n" else " ")
                    out.append("\n" if text[i + 1] == "\n" else " ")
                    i += 2
                    continue
                out.append("\n" if c == "\n" else " ")
                i += 1
                if c == '"':
                    break
            prev_sig = '"'
            continue

        # Byte char literal: b'...'
        if ch == "b" and nxt == "'" and not is_ident_char(prev_sig):
            j = i + 2
            if j < n and text[j] == "\\":
                j += 2
                while j < n and text[j] != "'" and text[j] != "\n":
                    j += 1
            elif j < n and text[j] != "\n":
                j += 1
            if j < n and text[j] == "'":
                out.append(" " * (j - i + 1))
                i = j + 1
                prev_sig = "'"
                continue

        # Char literal vs lifetime.
        if ch == "'" and prev_sig not in (")", "]", "}") and not is_ident_char(prev_sig):
            j = i + 1
            if j < n and text[j] == "\\":
                j += 2
                while j < n and text[j] != "'" and text[j] != "\n":
                    j += 1
                if j < n and text[j] == "'":
                    out.append(" " * (j - i + 1))
                    i = j + 1
                    prev_sig = "'"
                    continue
            elif j + 1 < n and text[j] != "'" and text[j] != "\n" and text[j + 1] == "'":
                out.append("   ")
                i = j + 2
                prev_sig = "'"
                continue

        out.append(ch)
        if not ch.isspace():
            prev_sig = ch
        i += 1

    return "".join(out)


def strip_cfg_test_items(code: str) -> str:
    """Drop items gated by `#[cfg(test)]` or `#[cfg(all(test, ...))]`."""
    out: list[str] = []
    n = len(code)
    i = 0

    def consume_attr(pos: int) -> int:
        # Advance from `#` of `#[...]` past its matching `]`.
        depth = 0
        while pos < n:
            c = code[pos]
            if c == "[":
                depth += 1
            elif c == "]":
                depth -= 1
                if depth == 0:
                    return pos + 1
            pos += 1
        return pos

    while i < n:
        if code[i] == "#" and i + 1 < n and code[i + 1] == "[":
            end_attr = consume_attr(i)
            attr_text = code[i:end_attr]
            if CFG_TEST_RE.match(attr_text):
                # Skip any stacked attributes following `#[cfg(test)]`.
                j = end_attr
                while j < n:
                    while j < n and code[j].isspace():
                        j += 1
                    if j + 1 < n and code[j] == "#" and code[j + 1] == "[":
                        j = consume_attr(j)
                    else:
                        break
                # Skip the gated item body up to its matching `}` or terminating `;`.
                brace_depth = 0
                paren_depth = 0
                bracket_depth = 0
                seen_brace = False
                while j < n:
                    c = code[j]
                    if c == "{":
                        brace_depth += 1
                        seen_brace = True
                    elif c == "}":
                        brace_depth -= 1
                        if seen_brace and brace_depth <= 0:
                            j += 1
                            break
                    elif c == "(":
                        paren_depth += 1
                    elif c == ")":
                        paren_depth -= 1
                    elif c == "[":
                        bracket_depth += 1
                    elif c == "]":
                        bracket_depth -= 1
                    elif c == ";" and not seen_brace and paren_depth == 0 and bracket_depth == 0:
                        j += 1
                        break
                    j += 1
                out.append(" ")
                i = j
                continue
        out.append(code[i])
        i += 1

    return "".join(out)


def clean_source(text: str) -> str:
    stripped = strip_cfg_test_items(strip_comments_and_literals(text))
    return PUB_IN_VIS_RE.sub("pub", stripped)


def expand_use_tree(tree: str, prefix: tuple[str, ...] = ()) -> list[tuple[str, ...]]:
    """Expand a Rust `use` tree into concrete path tuples."""
    s = tree.strip()
    if not s:
        return []
    # Find a top-level `{` for grouped imports.
    brace = s.find("{")
    if brace == -1:
        # Strip optional ` as alias`.
        s = re.split(r"\bas\b", s, maxsplit=1)[0].strip()
        parts = tuple(p.strip() for p in s.split("::") if p.strip())
        if not parts:
            return []
        if parts == ("self",):
            return [prefix] if prefix else []
        return [prefix + parts]

    head = s[:brace].strip()
    if head.endswith("::"):
        head = head[:-2].strip()
    head_parts = tuple(p.strip() for p in head.split("::") if p.strip())
    base = prefix + head_parts

    # Extract content inside matching `{ ... }`.
    depth = 0
    end = brace
    for idx in range(brace, len(s)):
        if s[idx] == "{":
            depth += 1
        elif s[idx] == "}":
            depth -= 1
            if depth == 0:
                end = idx
                break
    inner = s[brace + 1 : end]

    items: list[tuple[str, ...]] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(inner):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        elif ch == "," and depth == 0:
            items.extend(expand_use_tree(inner[start:idx], base))
            start = idx + 1
    items.extend(expand_use_tree(inner[start:], base))
    return items


def is_test_path(rel: Path) -> bool:
    return (
        "tests" in rel.parts
        or rel.name == "tests.rs"
        or rel.name.endswith("_tests.rs")
    )


def path_to_module(rel: Path) -> tuple[str, ...]:
    if rel.name in ("lib.rs", "main.rs") and len(rel.parts) == 1:
        return ()
    if rel.name == "mod.rs":
        return rel.parts[:-1]
    return rel.parts[:-1] + (rel.stem,)


def resolve_module_path(
    src: tuple[str, ...],
    parts: tuple[str, ...],
    is_dir_mod: bool,
    known_modules: set[tuple[str, ...]],
) -> tuple[str, ...] | None:
    """Resolve a raw Rust import/path tuple to the deepest known module tuple."""
    if not parts:
        return None
    head = parts[0]
    rest = parts[1:]

    if head in ("crate", "$crate"):
        base: tuple[str, ...] = ()
    elif head == "self":
        base = src
    elif head == "super":
        up = 1
        while rest and rest[0] == "super":
            up += 1
            rest = rest[1:]
        if up > len(src):
            return None
        base = src[:-up]
    elif is_dir_mod and (src + (head,)) in known_modules:
        base = src
        rest = parts
    else:
        return None

    candidate = base + rest
    for length in range(len(candidate), 0, -1):
        prefix = candidate[:length]
        if prefix in known_modules:
            return prefix
    return None


def tarjan_sccs(
    nodes: set[tuple[str, ...]],
    adj: dict[tuple[str, ...], set[tuple[str, ...]]],
) -> list[list[tuple[str, ...]]]:
    """Return all strongly connected components with more than one node."""
    index = 0
    indices: dict[tuple[str, ...], int] = {}
    lowlink: dict[tuple[str, ...], int] = {}
    on_stack: set[tuple[str, ...]] = set()
    stack: list[tuple[str, ...]] = []
    sccs: list[list[tuple[str, ...]]] = []

    for start in sorted(nodes):
        if start in indices:
            continue
        call_stack: list[tuple[tuple[str, ...], list[tuple[str, ...]], int]] = []
        indices[start] = lowlink[start] = index
        index += 1
        stack.append(start)
        on_stack.add(start)
        call_stack.append((start, sorted(adj.get(start, ())), 0))

        while call_stack:
            v, neighbors, pos = call_stack[-1]
            if pos < len(neighbors):
                call_stack[-1] = (v, neighbors, pos + 1)
                w = neighbors[pos]
                if w not in indices:
                    indices[w] = lowlink[w] = index
                    index += 1
                    stack.append(w)
                    on_stack.add(w)
                    call_stack.append((w, sorted(adj.get(w, ())), 0))
                elif w in on_stack:
                    if indices[w] < lowlink[v]:
                        lowlink[v] = indices[w]
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[v] < lowlink[parent]:
                        lowlink[parent] = lowlink[v]
                if lowlink[v] == indices[v]:
                    comp: list[tuple[str, ...]] = []
                    while True:
                        w = stack.pop()
                        on_stack.remove(w)
                        comp.append(w)
                        if w == v:
                            break
                    if len(comp) > 1:
                        sccs.append(sorted(comp))

    return sorted(sccs)


def analyze_crate(
    src_dir: Path,
) -> tuple[
    set[tuple[str, ...]],
    dict[tuple[str, ...], set[tuple[str, ...]]],
    dict[tuple[str, str], set[str]],
    set[str],
]:
    """Collect file-level and top-level production module edges for one crate."""
    files: list[tuple[Path, Path, tuple[str, ...], bool]] = []
    known_modules: set[tuple[str, ...]] = set()
    for rs_path in sorted(src_dir.rglob("*.rs")):
        rel = rs_path.relative_to(src_dir)
        if is_test_path(rel):
            continue
        mod = path_to_module(rel)
        if not mod:
            continue
        known_modules.add(mod)
        files.append((rs_path, rel, mod, False))

    child_names_by_mod: dict[tuple[str, ...], set[str]] = {m: set() for m in known_modules}
    for mod in known_modules:
        if len(mod) > 1 and mod[:-1] in child_names_by_mod:
            child_names_by_mod[mod[:-1]].add(mod[-1])

    file_adj: dict[tuple[str, ...], set[tuple[str, ...]]] = {m: set() for m in known_modules}
    top_edges: dict[tuple[str, str], set[str]] = {}
    raw_crate_heads: set[str] = set()

    for rs_path, rel, src_mod, _ in files:
        direct_children = child_names_by_mod[src_mod]
        is_dir_mod = bool(direct_children)
        cleaned = clean_source(rs_path.read_text(encoding="utf-8"))
        use_spans: list[tuple[int, int]] = []

        for match in USE_STMT_RE.finditer(cleaned):
            use_spans.append(match.span())
            is_pub = match.group(1) is not None
            for parts in expand_use_tree(match.group(2)):
                if parts and parts[0] in ("crate", "$crate") and len(parts) >= 2:
                    raw_crate_heads.add(parts[1])
                dst_mod = resolve_module_path(src_mod, parts, is_dir_mod, known_modules)
                if dst_mod is None or dst_mod == src_mod:
                    continue
                # Ignore `pub[(...)] use` facade re-exports pointing downward
                # from a parent module to its own child subtree.
                if is_pub and len(dst_mod) > len(src_mod) and dst_mod[: len(src_mod)] == src_mod:
                    continue
                file_adj[src_mod].add(dst_mod)
                if src_mod[0] != dst_mod[0]:
                    top_edges.setdefault((src_mod[0], dst_mod[0]), set()).add(rel.as_posix())

        # Remove `use ...;` spans before scanning inline paths so skipped
        # `pub use` facade re-exports are not re-added.
        if use_spans:
            chunks: list[str] = []
            cursor = 0
            for start, end in use_spans:
                chunks.append(cleaned[cursor:start])
                chunks.append(" ")
                cursor = end
            chunks.append(cleaned[cursor:])
            body = "".join(chunks)
        else:
            body = cleaned

        for match in INLINE_PATH_RE.finditer(body):
            parts = tuple(p.strip() for p in match.group(0).split("::"))
            if parts[0] in ("crate", "$crate") and len(parts) >= 2:
                raw_crate_heads.add(parts[1])
            dst_mod = resolve_module_path(src_mod, parts, is_dir_mod, known_modules)
            if dst_mod is None or dst_mod == src_mod:
                continue
            file_adj[src_mod].add(dst_mod)
            if src_mod[0] != dst_mod[0]:
                top_edges.setdefault((src_mod[0], dst_mod[0]), set()).add(rel.as_posix())

        if direct_children:
            for match in BARE_CHILD_PATH_RE.finditer(body):
                child = match.group(1)
                if child in direct_children:
                    file_adj[src_mod].add(src_mod + (child,))

    return known_modules, file_adj, top_edges, raw_crate_heads


def check_reader_ranks(
    known_modules: set[tuple[str, ...]],
    top_edges: dict[tuple[str, str], set[str]],
    raw_crate_heads: set[str],
    strict_allowlist: bool,
) -> tuple[bool, int]:
    failed = False
    top_mods = {m[0] for m in known_modules}
    unknown = sorted(top_mods - set(MODULE_RANK))
    if unknown:
        failed = True
        print("error: unclassified top-level module(s) in par1-reader:", file=sys.stderr)
        for mod in unknown:
            print(f"  - {mod}", file=sys.stderr)

    unknown_refs = sorted(
        head
        for head in raw_crate_heads
        if head not in MODULE_RANK
        and head not in ROOT_ITEMS
        and head not in ("self", "super", "crate")
        and head[0].islower()
    )
    if unknown_refs:
        failed = True
        print("error: unclassified `crate::` head(s) in par1-reader:", file=sys.stderr)
        for head in unknown_refs:
            print(f"  - {head}", file=sys.stderr)

    reverse_edges = {
        edge: sorted(files)
        for edge, files in sorted(top_edges.items())
        if edge[0] in MODULE_RANK
        and edge[1] in MODULE_RANK
        and MODULE_RANK[edge[0]] <= MODULE_RANK[edge[1]]
    }

    unexpected = {
        edge: files for edge, files in reverse_edges.items() if edge not in ALLOWED_REVERSE_EDGES
    }
    if unexpected:
        failed = True
        print("error: disallowed upward or same-rank module import(s) in par1-reader:", file=sys.stderr)
        for (src, dst), files in sorted(unexpected.items()):
            print(
                f"  - {src} (rank {MODULE_RANK[src]}) -> {dst} (rank {MODULE_RANK[dst]}): "
                + ", ".join(files),
                file=sys.stderr,
            )

    stale = sorted(set(ALLOWED_REVERSE_EDGES) - set(reverse_edges))
    if stale:
        prefix = "error" if strict_allowlist else "note"
        if strict_allowlist:
            failed = True
        stream = sys.stderr if strict_allowlist else sys.stdout
        print(f"{prefix}: allowlisted reverse edge(s) cleared and ready to drop:", file=stream)
        for src, dst in stale:
            print(f"  - {src} -> {dst} ({ALLOWED_REVERSE_EDGES[(src, dst)]})", file=stream)

    return failed, len(reverse_edges)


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

    crate_dirs = sorted(
        p for p in CRATES_DIR.iterdir() if p.is_dir() and (p / "src").is_dir()
    )
    failed = False
    reader_edge_count = 0
    reader_reverse_count = 0
    total_modules = 0

    for crate_dir in crate_dirs:
        crate_name = crate_dir.name
        src_dir = crate_dir / "src"
        known_modules, file_adj, top_edges, raw_crate_heads = analyze_crate(src_dir)
        total_modules += len(known_modules)

        if crate_name == "par1-reader":
            reader_edge_count = len(top_edges)
            rank_failed, reader_reverse_count = check_reader_ranks(
                known_modules, top_edges, raw_crate_heads, args.strict_allowlist
            )
            failed = failed or rank_failed

        top_nodes = {(m[0],) for m in known_modules}
        top_adj: dict[tuple[str, ...], set[tuple[str, ...]]] = {n: set() for n in top_nodes}
        for src, dst in top_edges:
            top_adj[(src,)].add((dst,))

        top_sccs = tarjan_sccs(top_nodes, top_adj)
        if top_sccs:
            failed = True
            print(f"error: top-level module SCC(s) in {crate_name}:", file=sys.stderr)
            for comp in top_sccs:
                print("  - " + ", ".join(m[0] for m in comp), file=sys.stderr)

        def is_ancestor(ancestor: tuple[str, ...], desc: tuple[str, ...]) -> bool:
            return len(desc) > len(ancestor) and desc[: len(ancestor)] == ancestor

        adj_no_down = {
            u: {v for v in vs if not is_ancestor(u, v)} for u, vs in file_adj.items()
        }
        adj_no_up = {
            u: {v for v in vs if not is_ancestor(v, u)} for u, vs in file_adj.items()
        }
        seen_sccs: set[tuple[tuple[str, ...], ...]] = set()
        file_sccs: list[list[tuple[str, ...]]] = []
        for comp in tarjan_sccs(known_modules, adj_no_down) + tarjan_sccs(
            known_modules, adj_no_up
        ):
            key = tuple(comp)
            if key not in seen_sccs:
                seen_sccs.add(key)
                file_sccs.append(comp)
        if file_sccs:
            failed = True
            print(f"error: file-level module SCC(s) in {crate_name}:", file=sys.stderr)
            for comp in sorted(file_sccs):
                print("  - " + ", ".join("::".join(m) for m in comp), file=sys.stderr)

    if failed:
        return 1

    print(
        f"ok: {reader_edge_count} strictly downward top-level edges checked in par1-reader "
        f"({reader_reverse_count} allowlisted reverse edges, 0 unexpected); "
        f"0 top-level and 0 cross-module file-level SCCs across {len(crate_dirs)} crates "
        f"({total_modules} modules)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
