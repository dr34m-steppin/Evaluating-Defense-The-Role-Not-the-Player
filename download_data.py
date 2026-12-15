"""Download the SkillCorner A-League 2024/25 open data used by this project.

Files are fetched over HTTPS from a pinned commit of github.com/SkillCorner/opendata,
so no git or git-lfs install is needed and results are reproducible.

    python download_data.py                  # events + match sheets (~100 MB)
    python download_data.py --with-tracking  # also 10 fps tracking (~1.7 GB, optional)
"""
import argparse
import json
import sys
import urllib.request
from pathlib import Path

COMMIT = "4340d274572876239c154c90bc507a9b3250a656"
RAW = f"https://raw.githubusercontent.com/SkillCorner/opendata/{COMMIT}/data"
LFS = f"https://media.githubusercontent.com/media/SkillCorner/opendata/{COMMIT}/data"


def fetch(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.replace(dest)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data/skillcorner", help="where to store the data")
    ap.add_argument("--with-tracking", action="store_true", help="also download tracking files")
    args = ap.parse_args()
    out = Path(args.data_dir)

    fetch(f"{RAW}/matches.json", out / "matches.json")
    matches = json.loads((out / "matches.json").read_text(encoding="utf-8"))
    for i, m in enumerate(matches, 1):
        mid = m["id"]
        files = [f"{mid}_match.json", f"{mid}_dynamic_events.csv", f"{mid}_phases_of_play.csv"]
        for name in files:
            fetch(f"{RAW}/matches/{mid}/{name}", out / "matches" / str(mid) / name)
        if args.with_tracking:
            name = f"{mid}_tracking_extrapolated.jsonl"
            fetch(f"{LFS}/matches/{mid}/{name}", out / "matches" / str(mid) / name)
        print(f"[{i:2d}/{len(matches)}] {mid} {m['home_team']['short_name']} v {m['away_team']['short_name']}")
    print(f"Done -> {out.resolve()}")


if __name__ == "__main__":
    sys.exit(main())
