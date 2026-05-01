import json, re
from pathlib import Path
from rich.console import Console
from rich.table import Table

console = Console()
items = json.loads(Path("/root/drone-ai/data/drive_listing.json").read_text())
videos = [it for it in items if (it.get("MimeType") or "").startswith("video/")]

categories = {
    "fpv":          re.compile(r"(?i)\bfpv\b"),
    "kamikaze":     re.compile(r"(?i)kamikaze"),
    "shahed/orlan/lancet": re.compile(r"(?i)shahed|orlan|lancet|geran|герань|шахед"),
    "bayraktar/tb2/uav": re.compile(r"(?i)bayraktar|tb2|\buav\b"),
    "mavic/dji":    re.compile(r"(?i)mavic|dji|phantom|matrice"),
    "drone strikes / first-person": re.compile(r"(?i)drone\s+(strikes?|hits?|attack(s|ing|ed)?|destroys?|targets?)"),
    "russian/enemy drone (likely aftermath)": re.compile(r"(?i)(russian|enemy|hostile)\s+drone"),
    "ukrainian drone (likely strike POV)": re.compile(r"(?i)ukrainian.*drone|drone.*ukrainian|ukr drone"),
    "any 'drone' word":  re.compile(r"(?i)\bdrone\b"),
}

table = Table(title="DATTALION video filename keyword breakdown")
table.add_column("category")
table.add_column("count", justify="right")
table.add_column("total GB", justify="right")
table.add_column("median MB", justify="right")
for name, rx in categories.items():
    hits = [it for it in videos if rx.search(it.get("Path", ""))]
    if not hits:
        table.add_row(name, "0", "-", "-")
        continue
    sizes = sorted(int(it.get("Size", 0)) for it in hits)
    total = sum(sizes)
    median = sizes[len(sizes) // 2]
    table.add_row(name, str(len(hits)), f"{total/1e9:.2f}", f"{median/1e6:.1f}")
console.print(table)

print("\n=== FPV-tagged paths (up to 20) ===")
fpv = [it for it in videos if re.search(r"(?i)\bfpv\b", it.get("Path", ""))]
for it in fpv[:20]:
    print(f"{int(it['Size'])/1e6:7.1f} MB  {it['Path']}")

print("\n=== 'drone strikes' paths (up to 20) ===")
strike = [it for it in videos if re.search(r"(?i)drone\s+(strikes?|hits?|destroys?)", it.get("Path", ""))]
for it in strike[:20]:
    print(f"{int(it['Size'])/1e6:7.1f} MB  {it['Path']}")

print("\n=== Shahed/Lancet/Orlan/Bayraktar paths (up to 20) ===")
loit = [it for it in videos if re.search(r"(?i)shahed|orlan|lancet|geran|bayraktar|tb2", it.get("Path", ""))]
for it in loit[:20]:
    print(f"{int(it['Size'])/1e6:7.1f} MB  {it['Path']}")
