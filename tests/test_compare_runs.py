import gzip
import importlib.util
import json
from pathlib import Path

import pandas as pd

_spec = importlib.util.spec_from_file_location(
    "compare_runs", Path(__file__).parents[1] / "scripts" / "compare_runs.py"
)
compare_runs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(compare_runs)


def _tree(root, value=1.0):
    (root / "features").mkdir(parents=True)
    pd.DataFrame({"gene": ["A", "B"], "score": [0.5, value]}).to_feather(
        root / "features" / "s1.feather"
    )
    (root / "Agents").mkdir()
    (root / "Agents" / "x.json").write_text(json.dumps({"answer": "yes"}))
    return root


def _vcf(path, date):
    with gzip.open(path, "wt") as fh:
        fh.write(f"##fileformat=VCFv4.2\n##fileDate={date}\n#CHROM\tPOS\n1\t100\n")


def test_feather_diff_fails(tmp_path, capsys):
    a, b = _tree(tmp_path / "a"), _tree(tmp_path / "b", value=2.0)
    assert compare_runs.main([str(a), str(b)]) == 1
    assert "features/s1.feather" in capsys.readouterr().out


def test_identical_trees(tmp_path):
    a, b = _tree(tmp_path / "a"), _tree(tmp_path / "b")
    assert compare_runs.main([str(a), str(b)]) == 0


def test_vcf_filedate_ignored(tmp_path):
    a, b = _tree(tmp_path / "a"), _tree(tmp_path / "b")
    _vcf(a / "s1.vcf.gz", "20260101")
    _vcf(b / "s1.vcf.gz", "20261201")
    assert compare_runs.main([str(a), str(b)]) == 0


def test_llm_diff_passes(tmp_path, capsys):
    a, b = _tree(tmp_path / "a"), _tree(tmp_path / "b")
    (b / "Agents" / "x.json").write_text(json.dumps({"answer": "no"}))
    assert compare_runs.main([str(a), str(b)]) == 0
    assert "LLM_DIFF" in capsys.readouterr().out


def test_extra_non_llm_file_fails(tmp_path):
    a, b = _tree(tmp_path / "a"), _tree(tmp_path / "b")
    (b / "features" / "extra.csv").write_text("x\n1\n")
    assert compare_runs.main([str(a), str(b)]) == 1
