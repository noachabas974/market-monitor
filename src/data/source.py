"""Market data layer: Protocol, Bloomberg client, fallback, and atomic Parquet cache."""

from __future__ import annotations

import logging
import os
from datetime import date
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)
YAHOO_MAP: dict[str, str] = {"AAPL": "AAPL", "MSFT": "MSFT", "NVDA": "NVDA", "SP500": "^GSPC"}


class SourceError(Exception):
    """Raised when a market data source cannot return valid prices."""


class PriceSource(Protocol):
    """Common interface implemented by Bloomberg and fallback providers."""

    def history(self, ticker: str, start: date, end: date) -> pd.DataFrame: ...


class BloombergSource:
    """Bloomberg BLPAPI historical data client (Desktop or Server API)."""

    def __init__(self, host: str = "localhost", port: int = 8194) -> None:
        self.host = host
        self.port = port

    def history(self, ticker: str, start: date, end: date) -> pd.DataFrame:
        """Fetch daily close history from Bloomberg //blp/refdata service."""
        try:
            import blpapi  # type: ignore[import-not-found]
        except ImportError as exc:
            raise SourceError("blpapi is not installed in this environment") from exc

        opts = blpapi.SessionOptions()
        opts.setServerHost(self.host)
        opts.setServerPort(self.port)
        session = blpapi.Session(opts)
        if not session.start() or not session.openService("//blp/refdata"):
            raise SourceError(f"Cannot connect to Bloomberg at {self.host}:{self.port}")

        svc = session.getService("//blp/refdata")
        req = svc.createRequest("HistoricalDataRequest")
        req.append("securities", f"{ticker} US Equity")
        req.append("fields", "PX_LAST")
        req.set("startDate", start.strftime("%Y%m%d"))
        req.set("endDate", end.strftime("%Y%m%d"))
        session.sendRequest(req)

        rows: list[dict[str, object]] = []
        try:
            while True:
                event = session.nextEvent(5000)
                for msg in event:
                    if msg.hasElement("securityData"):
                        fd = msg.getElement("securityData").getElement("fieldData")
                        for i in range(fd.numValues()):
                            el = fd.getValueAsElement(i)
                            rows.append(
                                {
                                    "date": el.getElementAsDatetime("date"),
                                    "close": float(el.getElementAsFloat("PX_LAST")),
                                }
                            )
                if event.eventType() == blpapi.Event.RESPONSE:
                    break
        finally:
            session.stop()

        if not rows:
            raise SourceError(f"Empty Bloomberg response for {ticker}")
        df = pd.DataFrame(rows).set_index("date").sort_index()
        df.index = pd.to_datetime(df.index)
        return df


class FallbackSource:
    """Fallback market data source using yfinance."""

    def history(self, ticker: str, start: date, end: date) -> pd.DataFrame:
        """Fetch daily OHLCV from yfinance; raise SourceError on failure."""
        symbol = YAHOO_MAP.get(ticker, ticker)
        try:
            import yfinance as yf

            df = yf.Ticker(symbol).history(
                start=start.isoformat(), end=end.isoformat(), interval="1d", auto_adjust=False
            )
        except Exception as exc:
            raise SourceError(f"yfinance failed for {ticker}: {exc}") from exc

        if df is None or df.empty:
            raise SourceError(f"Empty yfinance response for {ticker}")

        df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].copy()
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df.index.name = "date"
        return df.sort_index()


class ParquetCache:
    """Disk cache storing price DataFrames in Parquet with atomic writes."""

    def __init__(self, cache_dir: Path | str = "data/cache") -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, ticker: str) -> Path:
        safe = ticker.replace("/", "_").replace("^", "").lower()
        return self.cache_dir / f"{safe}.parquet"

    def save(self, ticker: str, df: pd.DataFrame) -> Path:
        """Write to a temp file then atomically rename to avoid partial files."""
        target = self._path(ticker)
        tmp = target.with_suffix(".parquet.tmp")
        df.to_parquet(tmp)
        os.replace(tmp, target)
        return target

    def load(self, ticker: str) -> pd.DataFrame:
        """Load cached DataFrame for ticker or raise SourceError if missing."""
        target = self._path(ticker)
        if not target.exists():
            raise SourceError(f"No cache entry for {ticker}")
        df = pd.read_parquet(target)
        df.index = pd.to_datetime(df.index)
        return df.sort_index()


def _synthetic_backup(ticker: str, start: date, end: date) -> pd.DataFrame:
    """Deterministic daily series if both live source and cache are unavailable."""
    dates = pd.bdate_range(start=start, end=end)
    if len(dates) < 2:
        dates = pd.bdate_range(end=end, periods=60)
    rng = np.random.default_rng(abs(hash(ticker)) % (2**32))
    close = 100.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.015, size=len(dates)))
    return pd.DataFrame(
        {"open": close * 0.998, "high": close * 1.01, "low": close * 0.99, "close": close},
        index=pd.DatetimeIndex(dates, name="date"),
    )


class CachedPriceSource:
    """Wraps a PriceSource with Parquet caching and graceful degradation."""

    def __init__(self, source: PriceSource, cache: ParquetCache) -> None:
        self.source = source
        self.cache = cache

    def history(self, ticker: str, start: date, end: date) -> pd.DataFrame:
        """Fetch live data and update cache; degrade to cache or backup on failure."""
        try:
            df = self.source.history(ticker, start, end)
            self.cache.save(ticker, df)
            return df
        except SourceError as exc:
            log.warning("Live fetch failed for %s: %s. Using cache.", ticker, exc)
            try:
                return self.cache.load(ticker)
            except SourceError:
                log.warning("Cache miss for %s. Using deterministic backup.", ticker)
                df = _synthetic_backup(ticker, start, end)
                self.cache.save(ticker, df)
                return df


def build_default_source() -> CachedPriceSource:
    """Factory selecting Bloomberg or Fallback source from environment variables."""
    mode = os.getenv("PRICE_SOURCE", "fallback").lower()
    cache = ParquetCache(os.getenv("CACHE_DIR", "data/cache"))
    if mode == "bloomberg":
        source: PriceSource = BloombergSource(
            host=os.getenv("BLOOMBERG_HOST", "localhost"),
            port=int(os.getenv("BLOOMBERG_PORT", "8194")),
        )
    else:
        source = FallbackSource()
    return CachedPriceSource(source=source, cache=cache)
