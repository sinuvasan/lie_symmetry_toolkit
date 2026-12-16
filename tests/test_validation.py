"""
Module 16: the package interface and the validation library.

Every case in liesym.validation recomputes a known result; all must pass.
"""
import pathlib
import tomllib

import pytest

import liesym
from liesym import validation

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("case", validation.CASES, ids=lambda c: c.name)
def test_validation_case(case):
    (r,) = validation.run([case])
    assert r["error"] is None, r["error"]
    assert r["got"] == case.expected


def test_report_counts_failures():
    bad = validation.Case("deliberately wrong", 0, lambda: 1, 2, "none")
    text = validation.report(validation.run([bad]))
    assert "FAIL" in text and "0/1 cases passed" in text


def test_package_metadata_and_exports():
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert meta["project"]["version"] == liesym.__version__
    for name in liesym.__all__:
        assert hasattr(liesym, name)
