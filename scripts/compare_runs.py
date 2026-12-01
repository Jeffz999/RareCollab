"""Compare two RareCollab work trees: ``compare_runs.py A B``.

Exit 1 if any non-LLM-derived file differs or exists in only one tree.
LLM-derived paths (under ``AgentEvaluation/``, ``Agents/`` or the integrated
output dir) print ``LLM_DIFF`` and never fail.
"""

import argparse
import gzip
import io
import json
import sys
from pathlib import Path

import pandas as pd

SKIP_NAMES = {"timings.json", "profile.svg"}
SKIP_DIRS = {"llm-recordings"}
SKIP_SUFFIXES = (".tbi", ".csi", ".log", ".sif")
LLM_DIRS = {"AgentEvaluation", "Agents"}
VCF_IGNORED_HEADERS = ("##fileDate", "##bcftools_", "##GATKCommandLine", "##source")
# Run-time stamps in text outputs (VEP tab output header).
TEXT_IGNORED_LINES = ("## Output produced at",)
TEXT_SUFFIXES = {".csv", ".tsv", ".txt", ""}


def collect(root):
    files = set()
    for p in root.rglob("*"):
        rel = p.relative_to(root)
        if not p.is_file() or SKIP_DIRS & set(rel.parts[:-1]):
            continue
        if p.name in SKIP_NAMES or p.name.endswith(SKIP_SUFFIXES):
            continue
        files.add(rel)
    return files


def is_llm_derived(rel, integrated_dir):
    return bool(LLM_DIRS & set(rel.parts[:-1])) or rel.parts[0] == integrated_dir


def _vcf_lines(path):
    with gzip.open(path, "rt") as fh:
        return [ln for ln in fh if not ln.startswith(VCF_IGNORED_HEADERS)]


def _read_text(path):
    """Text with run-stamp lines dropped; gzip is decompressed (its header holds an mtime)."""
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", errors="replace") as fh:
        return "".join(ln for ln in fh if not ln.startswith(TEXT_IGNORED_LINES))


def _read_table(text):
    try:
        return pd.read_csv(io.StringIO(text), sep=None, engine="python", comment=None)
    except Exception:
        return None


def _roots(root):
    return sorted({str(root), str(root.resolve())}, key=len, reverse=True)


def _unroot_text(text, root):
    """Swap a tree's own absolute path for a placeholder: two runs always differ there."""
    for r in _roots(root):
        text = text.replace(r, "<ROOT>")
    return text


def _unroot_frame(df, root):
    obj = df.select_dtypes(include="object").columns
    df[obj] = df[obj].map(lambda v: _unroot_text(v, root) if isinstance(v, str) else v)
    return df


def _frame_diff(x, y):
    try:
        pd.testing.assert_frame_equal(x, y, check_exact=False, rtol=1e-9)
    except AssertionError as e:
        return str(e).strip().splitlines()[0]
    return None


def first_difference(a, b, root_a, root_b):
    """Return None when files match, else a short description."""
    name = a.name
    if name.endswith((".feather", ".parquet")):
        reader = pd.read_feather if name.endswith(".feather") else pd.read_parquet
        return _frame_diff(_unroot_frame(reader(a), root_a), _unroot_frame(reader(b), root_b))
    if name.endswith(".json"):
        ja = json.loads(_unroot_text(a.read_text(), root_a))
        jb = json.loads(_unroot_text(b.read_text(), root_b))
        return None if ja == jb else "JSON differs"
    if name.endswith(".vcf.gz"):
        la, lb = _vcf_lines(a), _vcf_lines(b)
        for i, (x, y) in enumerate(zip(la, lb)):
            if x != y:
                return f"line {i + 1}: {x.rstrip()!r} != {y.rstrip()!r}"
        return None if len(la) == len(lb) else f"line count {len(la)} != {len(lb)}"
    inner = Path(name[: -len(".gz")]) if name.endswith(".gz") else a
    if inner.suffix in TEXT_SUFFIXES:
        ta = _unroot_text(_read_text(a), root_a)
        tb = _unroot_text(_read_text(b), root_b)
        da, db = _read_table(ta), _read_table(tb)
        if da is not None and db is not None:
            return _frame_diff(da, db)
        return None if ta == tb else "text differs"
    if name.endswith(".gz"):
        with gzip.open(a, "rb") as fa, gzip.open(b, "rb") as fb:
            return None if fa.read() == fb.read() else "decompressed bytes differ"
    return None if a.read_bytes() == b.read_bytes() else "bytes differ"


def print_timings(a, b):
    ta, tb = (json.loads(p.read_text()) if p.exists() else {} for p in (a, b))
    keys = list(dict.fromkeys([*ta, *tb]))
    if not keys:
        return
    print(f"\n{'step':<40} {'A (s)':>10} {'B (s)':>10} {'B/A':>8}")
    for k in keys:
        va, vb = ta.get(k), tb.get(k)
        ratio = f"{vb / va:8.2f}" if va and vb is not None else f"{'-':>8}"
        fa = f"{va:10.2f}" if va is not None else f"{'-':>10}"
        fb = f"{vb:10.2f}" if vb is not None else f"{'-':>10}"
        print(f"{k:<40} {fa} {fb} {ratio}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path)
    p.add_argument("--integrated-dir", default="integrated", help="LLM-derived output dir")
    args = p.parse_args(argv)

    fa, fb = collect(args.a), collect(args.b)
    failed = False
    for rel in sorted(fa | fb):
        llm = is_llm_derived(rel, args.integrated_dir)
        if rel not in fb or rel not in fa:
            print(f"{'ONLY_IN_A' if rel in fa else 'ONLY_IN_B'} {rel}")
            failed |= not llm
            continue
        diff = first_difference(args.a / rel, args.b / rel, args.a, args.b)
        if diff is None:
            continue
        if llm:
            print(f"LLM_DIFF {rel}")
        else:
            print(f"DIFF {rel}: {diff}")
            failed = True

    print_timings(args.a / "timings.json", args.b / "timings.json")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
