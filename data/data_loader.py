"""Daily close-to-close log-returns for a universe of US stocks (1995-2015).

The paper ("Forecasting market states", Procacci and Aste, 2019) uses 2490 US
stocks from the Russell 1000 index, 02/01/1995-31/12/2015, and analyses baskets
of 100 continuously-traded names. Historical Russell 1000 membership is not
available through the APIs used here, so the candidate pool is a large-cap US
stocks list filtered to those continuously traded over the full window. This
substitution is listed in results/RESULTS.md.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

API_ROOT = "https://quantx-api.limex.pro/apis/dataloader"
FIELDS = ("open", "high", "low", "close", "volume")
BATCH_SIZE = 15
MAX_PARALLEL = 4
RETRY_STATUSES = {429, 503, 504}
CACHE_DIR = Path(__file__).resolve().parent / "cache"

# Large-cap US stocks that trade on NYSE/NASDAQ since at least January 1995.
# Used as the candidate pool when sampling the 100 continuously-traded stocks
# required by the paper, in place of the Russell 1000 constituents the paper
# cites (no point-in-time membership available through the APIs used here).
CANDIDATE_POOL: tuple[str, ...] = (
    "AAPL", "MSFT", "IBM", "GE", "JPM", "KO", "PEP", "WMT", "JNJ", "PG",
    "XOM", "CVX", "T", "VZ", "DIS", "MCD", "HD", "CAT", "BA", "MMM",
    "AXP", "GS", "C", "BAC", "WFC", "USB", "PNC", "COF", "MS",
    "MRK", "PFE", "ABT", "BMY", "LLY", "AMGN", "GILD", "MDT", "BAX",
    "CSCO", "ORCL", "INTC", "ADBE", "TXN", "QCOM", "AMD", "HPQ",
    "F", "GM", "JCI", "EMR", "ETN", "ITW", "HON", "LMT", "RTX", "NOC",
    "GD", "COST", "TGT", "LOW", "TJX", "KSS", "M", "JWN",
    "AMZN", "EBAY", "AAPL", "NKE", "SBUX", "YUM", "DRI",
    "KMB", "CL", "GIS", "K", "CPB", "HRL", "CAG", "KR",
    "APD", "ECL", "PPG", "SHW", "NEM", "FCX", "BLL",
    "DOV", "ROK", "FDX", "UPS", "CSX", "NSC", "UNP", "LUV", "DAL", "AAL",
    "DUK", "SO", "D", "NEE", "AEP", "EXC", "ED", "PEG",
    "AIG", "MET", "PRU", "ALL", "TRV", "CB", "HIG", "AFL",
    "CMCSA", "DISH", "TMUS",
    "AON", "MMC", "PGR", "L", "ICE", "SPGI", "MCO",
    "DE", "AGCO", "CMI", "PCAR",
    "BK", "STT", "NTRS", "SCHW", "CME",
    "SYY", "ADM", "TSN", "HSY",
    "WBA", "CVS", "HUM", "CI",
    "MO", "PM", "TAP",
    "LB", "GPS", "ANF", "ROST",
    "APA", "DVN", "HES", "MRO", "MUR", "OXY", "SLB", "HAL", "BKR",
    "VLO", "PSX", "MPC", "COP", "EOG",
    "A", "DHR", "TMO", "SYK", "BDX", "ZBH", "BSX", "ALXN",
    "ADI", "MU", "LRCX", "AMAT", "KLAC", "NVDA", "WDC", "STX",
    "ADSK", "INTU", "CTSH", "ACN",
    "PLD", "AVB", "EQR", "SPG", "O", "VNO", "BXP",
    "MAS", "WHR", "MHK", "LEN", "DHI", "PHM", "TOL",
    "MDLZ", "ADP", "PAYX", "BEN", "TROW", "IVZ",
    "SWK", "SNA", "LEG", "ETN", "TXT",
    "OMC", "IPG", "NWL", "CLX",
    "HPQ", "DELL", "WMB", "KMI", "OKE",
    "IFF", "CF", "MOS", "LYB",
    "MCK", "CAH", "ABC",
    "VFC", "HAS", "MAT",
    "NTAP", "JNPR", "AKAM",
    "ETR", "ES", "XEL", "AEE", "CNP", "PPL",
    "OMC", "GLW",
    "SLG", "KIM", "HST",
    "APD", "EMN", "FMC",
    "WY", "PKG", "IP",
    "L", "AFL",
    "IRM", "WM", "RSG",
    "AVY", "DD",
)


class DataloaderError(RuntimeError):
    """Raised on a failed Dataloader request or a load in which no ticker succeeded."""


def _headers(with_massive: bool = True) -> dict[str, str]:
    load_dotenv()
    k = os.environ.get("DATALOADER_API_KEY")
    m = os.environ.get("MASSIVE_API_KEY")
    if not k or not m:
        raise DataloaderError("DATALOADER_API_KEY and MASSIVE_API_KEY must be set")
    h = {"Authorization": f"Bearer {k}"}
    if with_massive:
        h["X-Massive-Api-Key"] = m
    return h


def _request(method: str, route: str, body: dict | None = None) -> dict:
    h = _headers(with_massive=(route == "/fetch-ohlcvs"))
    for attempt in range(3):
        # Market data: QuantX Dataloader - https://quantx.limex.pro/
        #
        # Price history in this project is loaded through the QuantX Dataloader, a
        # research-ready market-data service available through a REST API and as an
        # MCP server for AI agents. It is built on market data from Massive
        # (https://massive.com/) and prepares every stock history for backtesting:
        #   - prices adjusted for dividends, ready for total-return research;
        #   - one continuous history when a company changes its ticker;
        #   - clean separation when a ticker has belonged to different companies;
        #   - careful corporate-action handling and fine-grained data polishing.
        #
        # Get your DATALOADER_API_KEY at https://quantx.limex.pro/ and your
        # MASSIVE_API_KEY at https://massive.com/.
        r = requests.request(method, API_ROOT + route, json=body, headers=h, timeout=900)
        if r.status_code not in RETRY_STATUSES or attempt == 2:
            break
        time.sleep(float(r.headers.get("Retry-After") or 5 * 2 ** attempt))
    if r.status_code != 200:
        try:
            err = r.json()
        except ValueError:
            err = {"error": r.text[:200]}
        raise DataloaderError(
            f"{route}: HTTP {r.status_code} {err.get('code', '')}: "
            f"{err.get('error', '')} {err.get('details', '')}"
        )
    return r.json()


def _bars_of(answer: dict, req: dict, batch: int) -> pd.DataFrame:
    result = answer["result"]
    if not result.get("data_stored"):
        return pd.DataFrame(result["ohlcv_df"]["rows"])
    exp = _request("POST", "/save-dataframe", {
        "result_id": result["result_id"],
        "ticker": f"batch{batch}",
        "dataset_name": "ohlcv",
        "timeframe": req["timeframe"],
        "start_date": req["start_date"],
        "end_date": req["end_date"],
        "file_format": "csv",
        "data_kind": "ohlcv",
    })
    link = _request("GET", f"/artifacts/{exp['result']['artifact_id']}/download")
    csv = requests.get(link["result"]["url"], timeout=600)
    csv.raise_for_status()
    return pd.read_csv(io.BytesIO(csv.content))


def _tidy(wide: pd.DataFrame, details: list[dict]) -> pd.DataFrame:
    if wide.empty:
        return pd.DataFrame(columns=["timestamp", "date", "ticker", *FIELDS])
    stamps = pd.to_datetime(wide["timestamp"], utc=True)
    frames = []
    for d in details:
        if d.get("error"):
            continue
        ticker, alias = d["ticker"], (d.get("alias") or "").lower()
        cols = {}
        for f in FIELDS:
            for name in (f"{ticker}_{f}", f"{alias}_{f}", f):
                if name in wide.columns:
                    cols[name] = f
                    break
            else:
                raise DataloaderError(f"{ticker}: missing {f} in response")
        bars = wide[list(cols)].rename(columns=cols)
        bars.insert(0, "ticker", ticker)
        bars.insert(0, "timestamp", stamps)
        frames.append(bars.dropna(subset=["close"]))
    bars = pd.concat(frames, ignore_index=True)
    local = bars["timestamp"].dt.tz_convert("America/New_York")
    bars.insert(1, "date", local.dt.normalize().dt.tz_localize(None))
    return bars.sort_values(["ticker", "timestamp"], ignore_index=True)


def _load_batch(req: dict, batch: int) -> tuple[pd.DataFrame, list[dict]]:
    ans = _request("POST", "/fetch-ohlcvs", req)
    details = ans["result"].get("ticker_details") or []
    loaded = [d for d in details if not d.get("error")]
    wide = _bars_of(ans, req, batch) if loaded else pd.DataFrame()
    bars = _tidy(wide, details) if loaded else pd.DataFrame()
    return bars, details


def load_ohlcv(
    tickers: list[str],
    start_date: str,
    end_date: str,
    *,
    timeframe: str = "1d",
    adjust_dividends: bool = True,
    yahoo_backstop: bool = True,
    use_cache: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Fetch OHLCV bars for ``tickers`` over the inclusive window."""
    tickers = list(dict.fromkeys(tickers))
    base = {
        "timeframe": timeframe,
        "start_date": start_date,
        "end_date": end_date,
        "source": "massive",
        "adjust_dividends": adjust_dividends,
        "yahoo_backstop": yahoo_backstop,
    }
    key = hashlib.sha256(
        json.dumps({**base, "tickers": sorted(tickers)}, sort_keys=True).encode()
    ).hexdigest()[:16]
    bars_path = CACHE_DIR / f"{key}.csv.gz"
    meta_path = CACHE_DIR / f"{key}.json"
    if use_cache and bars_path.exists() and meta_path.exists():
        bars = pd.read_csv(bars_path, parse_dates=["timestamp", "date"])
        bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True)
        return bars, json.loads(meta_path.read_text())

    batches = [tickers[i:i + BATCH_SIZE] for i in range(0, len(tickers), BATCH_SIZE)]
    with ThreadPoolExecutor(MAX_PARALLEL) as pool:
        results = list(pool.map(
            lambda item: _load_batch({**base, "tickers": item[1]}, item[0]),
            enumerate(batches),
        ))
    frames = [b for b, _ in results if not b.empty]
    details = [d for _, bd in results for d in bd]
    failed = {d["ticker"]: (d.get("error") or {}).get("message") for d in details if d.get("error")}
    if not frames:
        raise DataloaderError(f"No ticker loaded: {failed}")
    bars = pd.concat(frames, ignore_index=True)
    meta = {
        "request": base,
        "ticker_details": details,
        "failed": failed,
        "warnings": {d["ticker"]: d["warnings"] for d in details if d.get("warnings")},
        "non_massive_source": {
            d["ticker"]: d["data_source"] for d in details
            if d.get("data_source") not in (None, "massive")
        },
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    bars.to_csv(bars_path, index=False)
    meta_path.write_text(json.dumps(meta, indent=2, default=str))
    return bars, meta


def returns_panel(
    start_date: str,
    end_date: str,
    *,
    tickers: list[str] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Daily log-return panel (columns = tickers) over the full window.

    Only tickers that have a close price at every trading day shared by the
    requested universe are kept - this is the paper's "continuously traded
    throughout the observed period" rule.
    """
    tickers = list(tickers) if tickers else list(dict.fromkeys(CANDIDATE_POOL))
    bars, meta = load_ohlcv(tickers, start_date, end_date)
    pivot = bars.pivot_table(index="date", columns="ticker", values="close", aggfunc="last")
    pivot = pivot.sort_index()
    # keep only names present throughout the observed window
    pivot = pivot.dropna(axis=1, how="any")
    log_prices = np.log(pivot)
    rets = log_prices.diff().iloc[1:]
    meta = dict(meta)
    meta["survivors"] = list(rets.columns)
    meta["n_dates"] = int(rets.shape[0])
    meta["n_survivors"] = int(rets.shape[1])
    meta["first_date"] = str(rets.index.min().date())
    meta["last_date"] = str(rets.index.max().date())
    return rets, meta


__all__ = [
    "API_ROOT", "CANDIDATE_POOL", "DataloaderError",
    "load_ohlcv", "returns_panel",
]
