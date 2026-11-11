"""Shared test markers for the data pipeline.

Font- and network-dependent checks are skipped rather than faked when their
prerequisites are missing, so the suite is honest about what it verified.
"""

from __future__ import annotations

import importlib.util

import pytest

from qalam_ocr.data.fonts import available_fonts

HAS_PYARROW = importlib.util.find_spec("pyarrow") is not None
HAS_FSSPEC = importlib.util.find_spec("fsspec") is not None
FONTS = available_fonts()

requires_fonts = pytest.mark.skipif(
    not FONTS, reason="no Urdu fonts installed; run `qalam-data fonts --install`")
requires_parquet = pytest.mark.skipif(
    not (HAS_PYARROW and HAS_FSSPEC), reason="pyarrow + fsspec required")


def pytest_report_header(config):
    return (f"qalam: fonts={len(FONTS)} pyarrow={HAS_PYARROW} "
            f"fsspec={HAS_FSSPEC}")
