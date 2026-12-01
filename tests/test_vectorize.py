"""The vectorized varId/hgmd_rs sweeps match the per-row lambdas they replaced."""

import importlib.util
from pathlib import Path

import pandas as pd
from hypothesis import given
from hypothesis import strategies as st

LIB = Path(__file__).resolve().parents[1] / "src/RareCollab/_lib"


def _load(name):
    # By file path: importing RareCollab._lib would run the package __init__,
    # which pulls in every heavy pipeline module.
    spec = importlib.util.spec_from_file_location(name, LIB / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_strip_varid = _load("_join_phrank_worker")._strip_varid
_first_hgmd_rs = _load("_merge_worker")._first_hgmd_rs


def _old_strip_varid(s):
    s = s.apply(lambda x: x.split("_E")[0])
    return s.apply(lambda x: x.split("_-")[0])


def _old_first_hgmd_rs(s):
    return s.apply(lambda x: x.split(",")[0] if type(x) == str else str(x))  # noqa: E721


@given(st.lists(st.text(alphabet="ACGT_E-:0123456789", max_size=30)))
def test_strip_varid_matches_lambda(values):
    s = pd.Series(values, dtype=object)
    pd.testing.assert_series_equal(_strip_varid(s), _old_strip_varid(s))


@given(
    st.lists(
        st.one_of(st.text(alphabet="rs0123456789,-"), st.floats(allow_nan=True), st.integers())
    )
)
def test_first_hgmd_rs_matches_lambda(values):
    s = pd.Series(values, dtype=object)
    pd.testing.assert_series_equal(_first_hgmd_rs(s), _old_first_hgmd_rs(s))


@given(st.lists(st.floats(allow_nan=True), min_size=1))
def test_first_hgmd_rs_float_column_matches_lambda(values):
    # read_csv yields float64, not object, when the column has no strings.
    s = pd.Series(values, dtype="float64")
    pd.testing.assert_series_equal(_first_hgmd_rs(s), _old_first_hgmd_rs(s))
