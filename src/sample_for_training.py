"""Stratified sample of DATTALION clips for caption training."""
from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from pathlib import Path

from rich.console import Console
from rich.table import Table

console = Console()
random.seed(42)

LISTING = Path("/root/drone-ai/data/drive_listing.json")
ALREADY = Path("/root/drone-ai/data/dattalion_paths.txt")
OUT = Path("/root/drone-ai/data/dattalion_train_paths.txt")

MIN_MB, MAX_MB = 1.5, 30.0  # narrow band — fast to download, decent length
TARGET_PER_YEAR = 170
YEAR_RX = re.compile(r"^(20\d\d)/")

items = json.loads(LISTING.read_text())
videos = [it for it in items if (it.get("MimeType") or "").startswith("video/")]

already = set()
if ALREADY.exists():
    already = set(line.strip() for line in ALREADY.read_text().splitlines() if line.strip())

by_year: dict[str, list[dict]] = defaultdict(list)
for it in videos:
    p = it.get("Path", "")
    if p in already:
        continue
    size_mb = int(it.get("Size", 0)) / 1_048_576
    if size_mb < MIN_MB or size_mb > MAX_MB:
        continue
    m = YEAR_RX.match(p)
    if not m:
        continue
    by_year[m.group(1)].append({"path": p, "size_bytes": int(it.get("Size", 0))})

picked: list[dict] = []
total_bytes = 0
budget = 50_000_000_000
table = Table(title="stratified sample plan")
table.add_column("year")
table.add_column("pool", justify="right")
table.add_column("picked", justify="right")
table.add_column("MB", justify="right")
for year in sorted(by_year):
    pool = by_year[year]
    random.shuffle(pool)
    take = pool[:TARGET_PER_YEAR]
    yr_bytes = sum(t["size_bytes"] for t in take)
    table.add_row(year, str(len(pool)), str(len(take)), f"{yr_bytes/1e6:.0f}")
    picked.extend(take)
    total_bytes += yr_bytes
console.print(table)
print(f"\ntotal: {len(picked)} clips, {total_bytes/1e9:.2f} GB (budget {budget/1e9:.0f} GB)")

if total_bytes > budget:
    print(f"WARN: over budget by {(total_bytes-budget)/1e9:.2f} GB — trimming")
    picked.sort(key=lambda x: x["size_bytes"])
    keep = []
    used = 0
    for c in picked:
        if used + c["size_bytes"] > budget:
            continue
        keep.append(c)
        used += c["size_bytes"]
    picked = keep
    total_bytes = used
    print(f"trimmed to: {len(picked)} clips, {total_bytes/1e9:.2f} GB")

with OUT.open("w") as fh:
    for c in picked:
        fh.write(c["path"] + "\n")
print(f"wrote {OUT}")
