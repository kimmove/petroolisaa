from __future__ import annotations

import gzip
import json
from pathlib import Path
import sys

MAX_FILE_BYTES = 50 * 1024 * 1024


def validate_grid_payload(path: Path, data: object) -> list[str]:
    errors: list[str] = []
    if not isinstance(data, dict):
        return [f"{path.name}: juurirakenne ei ole JSON-objekti"]

    for req_key in ("rows", "cols", "mucape", "shear06", "scp"):
        if req_key not in data:
            errors.append(f"{path.name}: puuttuva kenttä '{req_key}'")

    if errors:
        return errors

    rows = data["rows"]
    cols = data["cols"]
    if not (isinstance(rows, int) and isinstance(cols, int) and rows > 0 and cols > 0):
        errors.append(f"{path.name}: virheelliset rows/cols-arvot ({rows} x {cols})")
        return errors

    expected_len = rows * cols
    for field in ("mucape", "shear06", "scp"):
        arr = data[field]
        if not isinstance(arr, list):
            errors.append(f"{path.name}: kenttä '{field}' ei ole lista")
            continue
        if len(arr) != expected_len:
            errors.append(f"{path.name}: '{field}' pituus {len(arr)} != {expected_len}")
            continue
        if any(not isinstance(v, (int, float)) or isinstance(v, bool) for v in arr[:500]):
            errors.append(f"{path.name}: '{field}' sisältää epäkelpoja lukuarvoja")

    return errors


def validate_profiles_payload(path: Path, data: object) -> list[str]:
    errors: list[str] = []
    if not isinstance(data, dict):
        return [f"{path.name}: juurirakenne ei ole JSON-objekti"]

    stations = data.get("stations")
    if not isinstance(stations, list) or len(stations) == 0:
        return [f"{path.name}: 'stations'-lista puuttuu tai on tyhjä"]

    for idx, st in enumerate(stations):
        if not isinstance(st, dict):
            errors.append(f"{path.name}: stations[{idx}] ei ole objekti")
            continue
        for key in ("levels", "t_c", "u_ms", "v_ms"):
            val = st.get(key)
            if not isinstance(val, list) or len(val) < 2:
                errors.append(f"{path.name}: aseman {st.get('id', idx)} kenttä '{key}' on liian lyhyt tai puuttuu")

    return errors


def validate_tiles_dir(tiles_dir: Path) -> int:
    if not tiles_dir.exists() or not tiles_dir.is_dir():
        print(f"Virhe: kansiota '{tiles_dir}' ei ole olemassa.", file=sys.stderr)
        return 1

    gz_files = sorted(tiles_dir.glob("*.json.gz"))
    json_files = [p for p in sorted(tiles_dir.glob("*.json")) if p.name != "latest.json"]

    if not gz_files and not json_files:
        print(f"Virhe: kansiosta '{tiles_dir}' ei löytynyt .json.gz- tai .json-tiedostoja.", file=sys.stderr)
        return 1

    all_errors: list[str] = []
    checked_count = 0

    for gz_path in gz_files:
        checked_count += 1
        size = gz_path.stat().st_size
        if size == 0:
            all_errors.append(f"{gz_path.name}: tiedosto on tyhjä (0 tavua)")
            continue
        if size > MAX_FILE_BYTES:
            all_errors.append(f"{gz_path.name}: tiedostokoko {size} tavua ylittää rajan ({MAX_FILE_BYTES})")

        try:
            with gzip.open(gz_path, "rb") as f:
                raw = f.read()
            payload = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            all_errors.append(f"{gz_path.name}: gzip- tai JSON-purku epäonnistui ({exc})")
            continue

        if "_grid_" in gz_path.name:
            all_errors.extend(validate_grid_payload(gz_path, payload))

    for json_path in json_files:
        checked_count += 1
        size = json_path.stat().st_size
        if size == 0:
            all_errors.append(f"{json_path.name}: tiedosto on tyhjä (0 tavua)")
            continue
        if size > MAX_FILE_BYTES:
            all_errors.append(f"{json_path.name}: tiedostokoko {size} tavua ylittää rajan ({MAX_FILE_BYTES})")

        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception as exc:
            all_errors.append(f"{json_path.name}: JSON-jäsennys epäonnistui ({exc})")
            continue

        if "_profiles_" in json_path.name:
            all_errors.extend(validate_profiles_payload(json_path, payload))

    if all_errors:
        print("Tiles-validointi epäonnistui:", file=sys.stderr)
        for err in all_errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(f"Validointi OK: {checked_count} tiedostoa tarkistettu kansiossa '{tiles_dir}'.")
    return 0


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("tiles")
    sys.exit(validate_tiles_dir(target))
