import logging
import threading
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from analysis import analyze_ticker
from config import ALLOWED_ORIGINS, CACHE_TTL_SECONDS, META_PATH, MODEL_PATH, SERVE_PERIOD, TICKERS
from detect import load_artifacts

log = logging.getLogger("stock-risk-api")
logging.basicConfig(level=logging.INFO)

state = {"model": None, "meta": None}
_cache: dict[str, tuple[float, dict | None]] = {}
_cache_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not (MODEL_PATH.exists() and META_PATH.exists()):
        log.warning("No trained model found, training now (first deploy only)...")
        from train import train
        train()
    state["model"], state["meta"] = load_artifacts()  # load once, not on every request
    log.info("Model loaded (trained %s)", state["meta"].get("trained_at"))
    yield


app = FastAPI(title="Stock Risk AI API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,   # set ALLOWED_ORIGINS env var to your frontend URL
    allow_credentials=False,         # no cookies/auth used, so never needed
    allow_methods=["GET"],
    allow_headers=["*"],
)


def _get_analysis(ticker: str):
    """Cached per ticker, so repeated page loads don't re-download from Yahoo."""
    now = time.time()
    with _cache_lock:
        hit = _cache.get(ticker)
        if hit and now - hit[0] < CACHE_TTL_SECONDS:
            return hit[1]
    result = analyze_ticker(ticker, state["model"], state["meta"], SERVE_PERIOD)
    with _cache_lock:
        _cache[ticker] = (now, result)
    return result


@app.get("/api/health")
def health():
    return {"status": "ok", "model_trained_at": state["meta"]["trained_at"] if state["meta"] else None}


# Plain `def` (not async): yfinance and torch are blocking, so FastAPI runs these in a thread pool.
@app.get("/api/stocks")
def get_all_stocks():
    results = []
    for ticker in TICKERS:
        try:
            r = _get_analysis(ticker)
        except Exception:
            log.exception("Failed to analyze %s", ticker)
            continue
        if r is None:
            continue
        results.append({
            "ticker": r["ticker"],
            "risk_score": r["current_risk"],
            "is_anomaly": r["is_anomaly"],
            "label": r["label"],
            "price": r["price"],
        })
    if not results:
        raise HTTPException(status_code=503, detail="Market data is unavailable right now. Try again shortly.")
    return sorted(results, key=lambda x: x["risk_score"])


@app.get("/api/stocks/{ticker}")
def get_stock_details(ticker: str):
    ticker = ticker.upper()
    if ticker not in TICKERS:  # allowlist: no arbitrary downloads triggered by users
        raise HTTPException(status_code=404, detail="Stock not found")

    try:
        r = _get_analysis(ticker)
    except Exception:
        log.exception("Failed to analyze %s", ticker)
        raise HTTPException(status_code=500, detail="Could not analyze this stock right now.")

    if r is None:
        raise HTTPException(status_code=503, detail="Not enough market data for this stock right now.")
    return r


if __name__ == "__main__":
    import os
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("PORT", "8000")))
