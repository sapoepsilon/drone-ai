"""Filter DATTALION via rclone lsjson output for drone-likely files."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(add_completion=False, help="Drive filter")
console = Console()

DRONE_PATTERNS = re.compile(
    r"(?i)(?:^|[^a-z0-9])("
    r"drone|fpv|uav|kamikaze|"
    r"mavic|dji|phantom|matrice|"
    r"shahed|lancet|orlan|geran|switchblade|herald|"
    r"copter|quadcopter|octocopter|"
    r"bayraktar|tb2|reaper|"
    r"коптер|дрон|шахед|орлан|fpv-?дрон|безпілотник|бпла|БпЛА"
    r")(?:[^a-z0-9]|$)"
)


def load_listing(path: Path) -> list[dict]:
    txt = path.read_text()
    txt_strip = txt.lstrip()
    if txt_strip.startswith("["):
        return json.loads(txt)
    return [json.loads(line) for line in txt.splitlines() if line.strip()]


@app.command()
def stats(
    listing: Path = typer.Option(Path("data/drive_listing.json"), "--listing", exists=True),
):
    items = load_listing(listing)
    n_video = sum(1 for it in items if (it.get("MimeType") or "").startswith("video/"))
    n_image = sum(1 for it in items if (it.get("MimeType") or "").startswith("image/"))
    total_video_bytes = sum(int(it.get("Size", 0)) for it in items if (it.get("MimeType") or "").startswith("video/"))
    table = Table(title="Drive listing summary")
    table.add_column("metric")
    table.add_column("count", justify="right")
    table.add_row("total entries", f"{len(items):,}")
    table.add_row("videos", f"{n_video:,}")
    table.add_row("images", f"{n_image:,}")
    table.add_row("video total size", f"{total_video_bytes / 1e9:.1f} GB")
    console.print(table)


@app.command()
def filter_drone(
    listing: Path = typer.Option(Path("data/drive_listing.json"), "--listing", exists=True),
    out: Path = typer.Option(Path("data/drone_candidates.jsonl"), "--out"),
    max_size_mb: float = typer.Option(2000, "--max-size-mb"),
    min_size_mb: float = typer.Option(0.3, "--min-size-mb"),
):
    items = load_listing(listing)
    keep: list[dict] = []
    total_bytes = 0
    for it in items:
        mime = (it.get("MimeType") or "")
        path = it.get("Path", "")
        size = int(it.get("Size", 0))
        if not mime.startswith("video/"):
            continue
        mb = size / 1_048_576
        if mb < min_size_mb or mb > max_size_mb:
            continue
        if not DRONE_PATTERNS.search(path):
            continue
        keep.append({"path": path, "size_bytes": size, "mime": mime, "id": it.get("ID")})
        total_bytes += size
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        for it in keep:
            fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    table = Table(title="drone candidates")
    table.add_column("count", justify="right")
    table.add_column("total GB", justify="right")
    table.add_column("median MB", justify="right")
    table.add_column("max MB", justify="right")
    if keep:
        sizes = sorted(k["size_bytes"] / 1_048_576 for k in keep)
        median = sizes[len(sizes) // 2]
        table.add_row(str(len(keep)), f"{total_bytes / 1e9:.2f}",
                      f"{median:.1f}", f"{sizes[-1]:.1f}")
    else:
        table.add_row("0", "0", "-", "-")
    console.print(table)
    console.log(f"[green]wrote[/] {out}")


@app.command()
def sample_paths(
    candidates: Path = typer.Option(Path("data/drone_candidates.jsonl"), "--candidates", exists=True),
    n: int = typer.Option(15, "--n"),
):
    items = [json.loads(l) for l in candidates.open()]
    items.sort(key=lambda it: it["size_bytes"])
    for it in items[:n]:
        console.print(f"{it['size_bytes']/1e6:8.1f} MB  {it['path']}")


@app.command()
def download_sample(
    candidates: Path = typer.Option(Path("data/drone_candidates.jsonl"), "--candidates", exists=True),
    remote: str = typer.Option("gDrive:DATTALION", "--remote"),
    target_dir: Path = typer.Option(Path("data/raw/dattalion"), "--target"),
    n: int = typer.Option(15, "--n"),
    budget_gb: float = typer.Option(15.0, "--budget-gb"),
):
    target_dir.mkdir(parents=True, exist_ok=True)
    items = [json.loads(l) for l in candidates.open()]
    items.sort(key=lambda it: it["size_bytes"])
    picks: list[dict] = []
    used = 0
    for it in items:
        if len(picks) >= n:
            break
        if (used + it["size_bytes"]) / 1e9 > budget_gb:
            continue
        picks.append(it)
        used += it["size_bytes"]
    console.log(f"[cyan]downloading[/] {len(picks)} files  ~{used/1e9:.2f} GB")
    for it in picks:
        src = f"{remote}/{it['path']}"
        console.log(f"  pull {it['path']}  ({it['size_bytes']/1e6:.1f} MB)")
        subprocess.run([
            "rclone", "copy", src, str(target_dir),
            "--transfers", "4", "--progress",
        ], check=False)
    console.log(f"[green]done[/] downloaded to {target_dir}")


if __name__ == "__main__":
    app()
