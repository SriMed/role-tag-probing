"""Log Runpod pod GPU stock over time, to see which GPUs tend to be free and when.

Every --interval seconds it appends rows to <out>/stock.csv (long format, UTC timestamps):
- one row per GPU type and cloud (SECURE, COMMUNITY) with overall availability and price, data_center empty;
- for the --detail GPUs (default: the Hopper cards this project rents), one row per listed data center.
Availability is Runpod's catalog label (NONE, LOW, MEDIUM, HIGH). Stdlib only; reads RUNPOD_API_KEY from .env.

Usage:  nohup python3 scripts/gpu_stock_log.py > outputs/gpu_stock/log.txt 2>&1 & echo $! > outputs/gpu_stock/logger.pid
Stop:   kill $(cat outputs/gpu_stock/logger.pid)
"""

import argparse
import csv
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API = "https://api.runpod.io/v2/catalog/gpus"
DETAIL = ["NVIDIA H100 PCIe", "NVIDIA H100 NVL", "NVIDIA H100 80GB HBM3", "NVIDIA H200", "NVIDIA H200 NVL"]
FIELDS = ["time_utc", "gpu_id", "cloud", "availability", "price", "data_center", "dc_availability"]


def api_key() -> str:
    if os.environ.get("RUNPOD_API_KEY"):
        return os.environ["RUNPOD_API_KEY"]
    for line in (ROOT / ".env").read_text().splitlines():
        if line.startswith("RUNPOD_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    sys.exit("RUNPOD_API_KEY not found in the environment or .env")


def get(url: str, key: str):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def rows_at(now: str, key: str, detail: list) -> list:
    rows = []
    for cloud in ("SECURE", "COMMUNITY"):
        q = urllib.parse.urlencode({"include": "AVAILABILITY", "product": "POD", "cloud": cloud})
        for g in get(f"{API}?{q}", key)["gpus"]:
            rows.append([now, g["id"], cloud, g.get("availability"), g.get("price", {}).get(cloud.lower()), "", ""])
        for gid in detail:
            g = get(f"{API}/{urllib.parse.quote(gid)}?{q}", key)
            for dc in g.get("dataCenters", []):
                rows.append([now, gid, cloud, g.get("availability"), g.get("price", {}).get(cloud.lower()), dc["id"],
                             dc["availability"]])
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=ROOT / "outputs" / "gpu_stock")
    p.add_argument("--interval", type=int, default=300)
    p.add_argument("--detail", default=",".join(DETAIL), help="GPU ids to log per data center")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    path, key, detail = a.out / "stock.csv", api_key(), [d for d in a.detail.split(",") if d]
    while True:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        try:
            rows = rows_at(now, key, detail)
            new = not path.exists()
            with path.open("a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(FIELDS)
                w.writerows(rows)
            print(f"{now} logged {len(rows)} rows", flush=True)
        except Exception as e:  # keep logging through transient API or network errors
            print(f"{now} error: {e!r}", flush=True)
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
