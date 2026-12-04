# Stock Risk AI — LSTM Autoencoder Anomaly Detection

Flags unusual behaviour in 12 NSE stocks and gives each a 0–100 risk score.
It does **not** predict price direction and is **not** financial advice.

```
backend/    FastAPI + PyTorch API      (deployed as a Docker web service)
frontend/   React + Vite dashboard     (deployed as a static site)
render.yaml One-click Render deployment for both
```

## How it works

1. Download daily Close/Volume from Yahoo Finance (`yfinance`).
2. Build **scale-free** features: log return, 5-day volatility, volume vs 20-day average, price vs 20-day average.
   These look the same for a ₹100 stock and a ₹12,000 stock, so one model works for all.
3. Standardize with mean/std learned from the training data (stored in `artifacts/meta.json`).
4. Slide 20-day windows over the data.
5. LSTM autoencoder (encoder → 8-number bottleneck → decoder) tries to rebuild each window.
6. Reconstruction error high → the window doesn't look like "normal" market behaviour → **anomaly**.
   Threshold = 95th percentile of errors on held-out (later) data.
7. **Risk score** = 60% anomaly level + 40% volatility, both on a fixed scale from training, so scores are comparable across stocks.

## Run locally

```bash
# Backend
cd backend
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python train.py           # ~1–3 min, writes artifacts/model.pth + artifacts/meta.json
python multi_stock.py     # optional: ranking in the terminal
python main.py            # API on http://127.0.0.1:8000  (docs at /docs)

# Frontend (new terminal)
cd frontend
npm install
npm run dev               # http://localhost:5173
```

## Deploy on Render (backend + frontend)

1. Run `python train.py` locally once and **commit `backend/artifacts/`** (model.pth + meta.json, a few KB).
   If you skip this, the Docker build trains the model itself, which is slower and needs Yahoo to be reachable from Render.
2. Push this folder to a GitHub repo.
3. Go to render.com → sign in with GitHub → **New → Blueprint** → choose the repo. Render reads `render.yaml` and creates:
   - `stock-risk-api`, the backend at `https://stock-risk-api.onrender.com`
   - `stock-risk-ui`, the dashboard at `https://stock-risk-ui.onrender.com`
4. If Render gives a different URL (for example, the name was taken and it adds a suffix), update the two env vars in the Render dashboard and redeploy:
   - backend `ALLOWED_ORIGINS` = the exact dashboard URL
   - frontend `VITE_API_URL` = the exact backend URL
5. Check `https://<backend>/api/health`, which should return `{"status":"ok", ...}`.

**Free tier note:** the backend sleeps after ~15 min idle, so the first request after that takes ~1 minute. The dashboard shows a "waking up" message; press refresh.

### API

| Endpoint | Returns |
|---|---|
| `GET /api/health` | status + when the model was trained |
| `GET /api/stocks` | all 12 stocks, sorted by risk (low → high) |
| `GET /api/stocks/{ticker}` | 1-year history with per-day error, anomaly flag, label, risk |

Results are cached for 30 min (`CACHE_TTL_SECONDS`).

## What changed from the original version

**Bugs fixed**
- `main.py` unpacked 2 values from `detect_anomaly()`, which returns 3, so every API call failed and the dashboard was always empty.
- Model and scaler were trained on AAPL (USD) but used on NSE stocks (INR), so the scores were meaningless. Now trained on the same NSE stocks with scale-free features.
- The autoencoder had no bottleneck (hidden 8 > input 4), so it could copy its input. Now it has a real encoder → latent → decoder.
- The threshold was `mean + 1·std` of each stock's own errors, so ~16% of days were always flagged. Now a fixed threshold comes from held-out data.
- Risk was min-max scaled per stock, so cross-stock ranking was meaningless. Now it uses a fixed scale.
- `create_sequences` dropped the latest window, so "today" was really yesterday. The date offset was also off by one.
- 404 was turned into 500; `normalize` could divide by zero; the frontend never showed its error message and crashed on empty history.
- `test.py` / `multi_stock.py` / `main.py` each had their own copy of the pipeline. Now everything uses `analysis.py`.

**Security**
- `torch.load(..., weights_only=True)`, and the scaler is stored as JSON instead of a pickle, so a swapped model file can't run code.
- CORS is limited to the dashboard URL (was `*` with credentials).
- Ticker allowlist on `/api/stocks/{ticker}`, plus caching, so users can't trigger unlimited downloads.
- Internal error messages are no longer sent to the client.
- Docker runs as a non-root user; local runs bind to 127.0.0.1.
- Dependencies have version ranges (`torch>=2.6`).

**Deployment**
- The backend URL comes from `VITE_API_URL` instead of hardcoded `localhost`.
- Added backend Dockerfile and `render.yaml`; removed committed `__pycache__`, duplicate `model.pth`, and unused template files.
