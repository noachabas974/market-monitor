"""Unit tests for Parquet cache and graceful fallback."""

from datetime import date
from pathlib import Path

import pandas as pd

from src.data.source import CachedPriceSource, ParquetCache, SourceError


class _FailingSource:
    def history(self, ticker: str, start: date, end: date) -> pd.DataFrame:
        raise SourceError("Simulated outage")


def test_cache_roundtrip_and_fallback(tmp_path: Path) -> None:
    cache = ParquetCache(cache_dir=tmp_path)
    idx = pd.bdate_range("2026-01-01", periods=3)
    cache.save("AAPL", pd.DataFrame({"close": [100.0, 101.0, 102.0]}, index=idx))

    wrapped = CachedPriceSource(source=_FailingSource(), cache=cache)
    loaded = wrapped.history("AAPL", date(2026, 1, 1), date(2026, 1, 10))
    assert list(loaded["close"]) == [100.0, 101.0, 102.0]
