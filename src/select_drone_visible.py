"""Pick clips most likely to contain a drone in-frame.

Strategy: keep the kamikaze + named-platform clips, but de-prioritize obvious
aftermath language ("damage", "destroyed", "consequences", "rescue").
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from rich.console import Console
from rich.table import Table

console = Console()

PRIORITY = re.compile(
    r"(?i)\b(kamikaze|shahed|orlan|lancet|geran|bayraktar|tb2|"
    r"шахед|орлан|герань)\b"
)
AFTERMATH = re.compile(
    r"(?i)\b(consequences?|damage[ds]?|destroy(s|ed|ing)?|destruction|"
    r"rescue|injured|killed|elimination|hospital|debris|fire|smoke|"
    r"buildings? damaged|hit residential|hit apartment|fell on|"
    r"warhead|disposal|neutralize|first minutes after)\b"
)

items = json.loads(Path("/root/drone-ai/data/drive_listing.json").read_text())
videos = [it for it in items if (it.get("MimeType") or "").startswith("video/")]

cands = []
for it in videos:
    p = it.get("Path", "")
    if not PRIORITY.search(p):
        continue
    cands.append({
        "path": p,
        "size_bytes": int(it.get("Size", 0)),
        "id": it.get("ID"),
        "aftermath_score": len(AFTERMATH.findall(p)),
    })

cands.sort(key=lambda x: (x["aftermath_score"], x["size_bytes"]))

picked = []
total = 0
budget = 1_500_000_000
for c in cands:
    if total + c["size_bytes"] > budget:
        continue
    picked.append(c)
    total += c["size_bytes"]
    if len(picked) >= 22:
        break

table = Table(title="picked Dattalion sample (lower aftermath score = better)")
table.add_column("af")
table.add_column("MB", justify="right")
table.add_column("path")
for c in picked:
    table.add_row(str(c["aftermath_score"]), f"{c['size_bytes']/1e6:.1f}", c["path"][:110])
console.print(table)
print(f"\ntotal: {len(picked)} clips, {total/1e6:.1f} MB")

out = Path("/root/drone-ai/data/dattalion_sample.jsonl")
with out.open("w") as fh:
    for c in picked:
        fh.write(json.dumps(c, ensure_ascii=False) + "\n")
print(f"wrote {out}")
