"""Download the same data the app/notebook use and save a CSV snapshot in data/.

The app always tries the live APIs first (Yahoo Finance + ECB). The snapshot is only a
fallback so the deployed app keeps working if Yahoo Finance rate-limits the server.
Run:  python scripts/update_snapshot.py   (also run automatically by GitHub Actions)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import backtest as bt  # noqa: E402

bt.SNAPSHOT_DIR.mkdir(exist_ok=True)
prices = bt.download_prices()
rate = bt.download_rate()
prices.to_csv(bt.SNAPSHOT_DIR / "prices.csv")
rate.rename("rate").to_csv(bt.SNAPSHOT_DIR / "rate.csv")
print("prices", prices.shape, prices.index.min().date(), "->", prices.index.max().date())
print("rate", rate.shape)
