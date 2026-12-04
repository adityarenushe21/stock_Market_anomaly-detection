"""End-to-end smoke test: loads the trained model and calls every API endpoint.

Run from backend/:  python tests/smoke_test.py   (needs: pip install httpx)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient  # noqa: E402

from config import TICKERS  # noqa: E402
from main import app  # noqa: E402

failures = []


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")
    if not cond:
        failures.append(name)


with TestClient(app) as client:  # runs startup: loads the model
    r = client.get("/api/health")
    check("health 200", r.status_code == 200, r.text)

    r = client.get("/api/stocks")
    check("stocks 200", r.status_code == 200, f"status={r.status_code}")
    stocks = r.json() if r.status_code == 200 else []
    check("stocks not empty", len(stocks) > 0, f"count={len(stocks)}/{len(TICKERS)}")
    check("sorted by risk", [s["risk_score"] for s in stocks] == sorted(s["risk_score"] for s in stocks))
    check("risk in 0-100", all(0 <= s["risk_score"] <= 100 for s in stocks))
    for s in stocks:
        print(f"    {s['ticker']:<15} risk {s['risk_score']:5.1f}  {s['label']}  ₹{s['price']:.2f}")

    if stocks:
        t = stocks[0]["ticker"]
        r = client.get(f"/api/stocks/{t}")
        check(f"detail {t} 200", r.status_code == 200, f"status={r.status_code}")
        if r.status_code == 200:
            d = r.json()
            h = d["history"]
            check("history not empty", len(h) > 100, f"days={len(h)}")
            rate = sum(p["anomaly"] for p in h) / len(h)
            check("anomaly rate reasonable (<30%)", rate < 0.30, f"rate={rate:.1%}")
            check("latest risk matches history", abs(h[-1]["risk"] - d["current_risk"]) < 1e-6)

    r = client.get("/api/stocks/tcs.ns")
    check("lowercase ticker works", r.status_code == 200, f"status={r.status_code}")

    r = client.get("/api/stocks/NOTREAL.NS")
    check("unknown ticker 404", r.status_code == 404, f"status={r.status_code}")

    r = client.get("/api/stocks", headers={"Origin": "https://evil.example.com"})
    check("CORS blocks other sites", "access-control-allow-origin" not in r.headers)

if failures:
    print(f"\n{len(failures)} check(s) failed: {failures}")
    sys.exit(1)
print("\nAll checks passed.")
