from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

TILE_PATTERN = re.compile(r"^meps_(?P<run>\d{2})_(?:grid_\d{2}h\.json\.gz|profiles_\d{2}h\.json)$")


def normalize_run(run_str: str) -> str:
    digits = "".join(ch for ch in run_str.strip() if ch.isdigit())
    return digits.zfill(2) if digits else ""


def prune_tiles_dir(tiles_dir: Path, keep_runs: set[str], dry_run: bool = False) -> int:
    if not tiles_dir.exists() or not tiles_dir.is_dir():
        print(f"Virhe: kansiota '{tiles_dir}' ei ole olemassa.", file=sys.stderr)
        return 1

    removed_count = 0
    kept_count = 0

    for entry in sorted(tiles_dir.iterdir()):
        if entry.is_dir():
            continue
        if entry.name in {".gitkeep", "latest.json"}:
            kept_count += 1
            continue

        match = TILE_PATTERN.match(entry.name)
        should_remove = False

        if not match:
            should_remove = True
        else:
            file_run = normalize_run(match.group("run"))
            if keep_runs and file_run not in keep_runs:
                should_remove = True

        if should_remove:
            removed_count += 1
            if dry_run:
                print(f"[DRY-RUN] Poistetaan: {entry.name}")
            else:
                entry.unlink()
                print(f"Poistettu: {entry.name}")
        else:
            kept_count += 1

    print(f"Siivous valmis ({tiles_dir}): säilytettiin {kept_count} tiedostoa, poistettiin {removed_count} tiedostoa.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Poistaa vanhat malliajot ja ylimääräiset tiedostot tiles-kansiosta.")
    parser.add_argument("--tiles-dir", type=Path, default=Path("tiles"))
    parser.add_argument("--keep-runs", nargs="*", default=[])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    keep_runs = {r for r in (normalize_run(x) for x in args.keep_runs) if r}
    return prune_tiles_dir(tiles_dir=args.tiles_dir, keep_runs=keep_runs, dry_run=args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
