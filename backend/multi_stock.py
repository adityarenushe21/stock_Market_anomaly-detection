"""CLI: rank all stocks by risk. Run: python multi_stock.py  (after python train.py)"""
from analysis import analyze_ticker
from config import SERVE_PERIOD, TICKERS
from detect import load_artifacts


def main():
    model, meta = load_artifacts()
    results = []
    for t in TICKERS:
        try:
            r = analyze_ticker(t, model, meta, SERVE_PERIOD)
        except Exception as e:
            print(f"Error in {t}: {e}")
            continue
        if r:
            results.append(r)

    if not results:
        print("No results. Check your internet connection.")
        return

    results.sort(key=lambda r: r["current_risk"])
    print("\nRanking (low -> high risk):")
    for r in results:
        flag = "  <-- anomaly" if r["is_anomaly"] else ""
        print(f"{r['ticker']:<15} {r['current_risk']:6.1f}  {r['label']}{flag}")
    print(f"\nLowest current risk: {results[0]['ticker']}  (risk = instability, not a buy signal)")


if __name__ == "__main__":
    main()
