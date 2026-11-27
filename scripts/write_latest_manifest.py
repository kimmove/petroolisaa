from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys

GRID_RE = re.compile(r"^meps_(?P<run>\d{2})_grid_(?P<hour>\d{2})h\.json\.gz$")
PROFILE_RE = re.compile(r"^meps_(?P<run>\d{2})_profiles_(?P<hour>\d{2})h\.json$")


def build_latest_manifest(tiles_dir: Path) -> dict[str, object]:
    runs_map: dict[str, dict[str, set[int]]] = {}

    for entry in sorted(tiles_dir.iterdir()):
        if not entry.is_file():
            continue

        m_grid = GRID_RE.match(entry.name)
        if m_grid:
            run = m_grid.group("run")
            hour = int(m_grid.group("hour"))
            runs_map.setdefault(run, {"grid_hours": set(), "profile_hours": set()})["grid_hours"].add(hour)
            continue

        m_prof = PROFILE_RE.match(entry.name)
        if m_prof:
            run = m_prof.group("run")
            hour = int(m_prof.group("hour"))
            runs_map.setdefault(run, {"grid_hours": set(), "profile_hours": set()})["profile_hours"].add(hour)

    active_runs = sorted(runs_map.keys())
    latest_run = active_runs[-1] if active_runs else None

    runs_summary: dict[str, dict[str, object]] = {}
    for run in active_runs:
        g_hours = sorted(runs_map[run]["grid_hours"])
        p_hours = sorted(runs_map[run]["profile_hours"])
        runs_summary[run] = {
            "hours": g_hours,
            "profile_hours": p_hours,
            "grid_pattern": f"meps_{run}_grid_{{hh}}h.json.gz",
            "profiles_pattern": f"meps_{run}_profiles_{{hh}}h.json",
        }

    now_utc = datetime.now(timezone.utc).replace(microsecond=0).isoformat()

    return {
        "model": "MEPS",
        "generated_at_utc": now_utc,
        "latest_run": latest_run,
        "runs": active_runs,
        "runs_detail": runs_summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Kirjoittaa tiles/latest.json-metatiedoston.")
    parser.add_argument("--tiles-dir", type=Path, default=Path("tiles"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if not args.tiles_dir.exists() or not args.tiles_dir.is_dir():
        print(f"Virhe: kansiota '{args.tiles_dir}' ei ole olemassa.", file=sys.stderr)
        return 1

    manifest = build_latest_manifest(args.tiles_dir)
    out_path = args.output or (args.tiles_dir / "latest.json")
    out_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Kirjoitettu {out_path} (aktiiviset ajot: {manifest['runs']}, latest_run: {manifest['latest_run']}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
