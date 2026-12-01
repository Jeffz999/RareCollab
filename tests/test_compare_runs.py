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


def _gz_scores(path, mtime, value):
    # Same content, different gzip header mtime: what two real runs produce.
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=mtime) as gz:
        gz.write(f"gene\tscore\nA\t{value}\n".encode())


def test_gz_tables_compare_by_content(tmp_path, capsys):
    a, b = _tree(tmp_path / "a"), _tree(tmp_path / "b")
    _gz_scores(a / "s1.scores.txt.gz", 1, 0.5)
    _gz_scores(b / "s1.scores.txt.gz", 2, 0.5)
    assert compare_runs.main([str(a), str(b)]) == 0
    _gz_scores(b / "s1.scores.txt.gz", 2, 0.7)
    assert compare_runs.main([str(a), str(b)]) == 1
    assert "DIFF s1.scores.txt.gz" in capsys.readouterr().out


def _vep(path, stamp, consequence):
    path.write_text(
        "## ENSEMBL VARIANT EFFECT PREDICTOR v104.3\n"
        f"## Output produced at {stamp}\n"
        "#Uploaded_variation\tConsequence\n"
        f"1_100_A/G\t{consequence}\n"
    )


def test_vep_run_stamp_ignored_but_content_not(tmp_path):
    a, b = _tree(tmp_path / "a"), _tree(tmp_path / "b")
    _vep(a / "chr1.vep.txt", "2026-12-01 10:00:00", "missense_variant")
    _vep(b / "chr1.vep.txt", "2026-12-02 11:00:00", "missense_variant")
    assert compare_runs.main([str(a), str(b)]) == 0
    _vep(b / "chr1.vep.txt", "2026-12-02 11:00:00", "synonymous_variant")
    assert compare_runs.main([str(a), str(b)]) == 1
