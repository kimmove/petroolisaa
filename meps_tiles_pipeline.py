from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import math
from pathlib import Path
import sys

import numpy as np

try:
    import xarray as xr
except ImportError:  # pragma: no cover
    xr = None  # type: ignore[assignment]

STATIONS = [
    {"id": "helsinki_vantaa", "name": "Helsinki-Vantaa", "lon": 24.963, "lat": 60.317},
    {"id": "turku", "name": "Turku", "lon": 22.263, "lat": 60.514},
    {"id": "tampere", "name": "Tampere-Pirkkala", "lon": 23.604, "lat": 61.414},
    {"id": "jyvaskyla", "name": "Jyväskylä", "lon": 25.678, "lat": 62.399},
    {"id": "kuopio", "name": "Kuopio", "lon": 27.798, "lat": 63.007},
    {"id": "joensuu", "name": "Joensuu", "lon": 29.622, "lat": 62.659},
    {"id": "oulu", "name": "Oulu", "lon": 25.354, "lat": 65.092},
    {"id": "rovaniemi", "name": "Rovaniemi", "lon": 25.830, "lat": 66.565},
]


def parse_runs(raw_runs: list[str]) -> list[str]:
    out: list[str] = []
    for item in raw_runs:
        for token in item.replace(",", " ").split():
            digits = "".join(ch for ch in token if ch.isdigit())
            if digits:
                r = digits.zfill(2)
                if r not in out:
                    out.append(r)
    return out or ["06", "12"]


def parse_hours(raw_hours: list[str]) -> list[int]:
    hours: list[int] = []
    for item in raw_hours:
        for token in item.replace(",", " ").split():
            token = token.strip()
            if ".." in token:
                parts = token.split("..", 1)
                start = int(parts[0])
                end = int(parts[1])
                step = 1 if end >= start else -1
                for h in range(start, end + step, step):
                    if h > 0 and h not in hours:
                        hours.append(h)
            else:
                h = int(token)
                if h > 0 and h not in hours:
                    hours.append(h)
    return sorted(hours) or [1, 2, 3, 6]


def find_netcdf_for_run_hour(data_dir: Path, run: str, hour: int) -> Path | None:
    if not data_dir.exists():
        return None
    hh = f"{hour:02d}"
    candidates = sorted(data_dir.glob("*.nc"))
    exact = [
        p for p in candidates
        if f"_{run}_" in p.name or f"t{run}z" in p.name.lower() or f"{run}z" in p.name.lower()
    ]
    pool = exact or candidates
    for p in pool:
        lower = p.name.lower()
        if f"_{hh}h" in lower or f"+{hour}h" in lower or f"_{hour}h" in lower:
            return p
    return pool[0] if pool else None


def pick_da(ds: "xr.Dataset", names: list[str]) -> "xr.DataArray | None":
    for name in names:
        if name in ds.data_vars:
            return ds[name]
    return None


def to_celsius_if_kelvin(arr: np.ndarray) -> np.ndarray:
    finite = arr[np.isfinite(arr)]
    if finite.size > 0 and float(np.nanmedian(finite)) > 150.0:
        return arr - 273.15
    return arr


def select_hour_slice(da: "xr.DataArray", hour: int) -> "xr.DataArray":
    for dim in ("step", "lead_time", "forecast_hour", "time"):
        if dim in da.dims and da.sizes[dim] > 1:
            idx = min(max(0, hour - 1), da.sizes[dim] - 1)
            return da.isel({dim: idx})
        if dim in da.dims and da.sizes[dim] == 1:
            return da.isel({dim: 0})
    return da


def extract_2d_lat_lon(da: "xr.DataArray") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lon_name = next((c for c in ("longitude", "lon", "x") if c in da.coords or c in da.dims), None)
    lat_name = next((c for c in ("latitude", "lat", "y") if c in da.coords or c in da.dims), None)
    if not lon_name or not lat_name:
        raise ValueError("NetCDF-muuttujasta puuttuvat lon/lat- tai x/y-koordinaatit.")

    lon_vals = np.asarray(da.coords[lon_name].values, dtype=float)
    lat_vals = np.asarray(da.coords[lat_name].values, dtype=float)
    if lon_vals.ndim == 1 and lat_vals.ndim == 1:
        lons_2d, lats_2d = np.meshgrid(lon_vals, lat_vals)
    else:
        lons_2d, lats_2d = lon_vals, lat_vals

    vals = np.asarray(da.values, dtype=float)
    if vals.ndim > 2:
        vals = np.squeeze(vals)
    if vals.ndim != 2:
        raise ValueError(f"Odotettiin 2D-kenttää, saatiin muoto {vals.shape}.")

    if lat_vals.ndim == 1 and vals.shape == (lon_vals.size, lat_vals.size):
        vals = vals.T
        lons_2d = lons_2d.T
        lats_2d = lats_2d.T

    if lats_2d[0, 0] < lats_2d[-1, 0]:
        vals = vals[::-1, :]
        lons_2d = lons_2d[::-1, :]
        lats_2d = lats_2d[::-1, :]

    if lons_2d[0, 0] > lons_2d[0, -1]:
        vals = vals[:, ::-1]
        lons_2d = lons_2d[:, ::-1]
        lats_2d = lats_2d[:, ::-1]

    vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
    return vals, lons_2d, lats_2d


def nearest_ij(lons_2d: np.ndarray, lats_2d: np.ndarray, target_lon: float, target_lat: float) -> tuple[int, int]:
    dist2 = (lons_2d - target_lon) ** 2 + (lats_2d - target_lat) ** 2
    flat_idx = int(np.argmin(dist2))
    r, c = np.unravel_index(flat_idx, lons_2d.shape)
    return int(r), int(c)


def build_grid_payload(run: str, hour: int, rows: int = 36, cols: int = 28) -> dict[str, object]:
    lon_min, lon_max = 19.0, 31.5
    lat_min, lat_max = 59.5, 70.0
    run_offset = int(run) * 0.13 + hour * 0.45

    mucape: list[float] = []
    shear06: list[float] = []
    scp: list[float] = []

    for r in range(rows):
        lat = lat_max - (r / max(1, rows - 1)) * (lat_max - lat_min)
        for c in range(cols):
            lon = lon_min + (c / max(1, cols - 1)) * (lon_max - lon_min)
            wave_a = math.sin((lon - 22.0 + run_offset) * 0.65) * math.cos((lat - 62.5) * 0.55)
            wave_b = math.cos((lon - 26.5 - hour * 0.12) * 0.48) * math.sin((lat - 64.0) * 0.42)

            cape_val = max(0.0, round(650.0 + 950.0 * wave_a + 450.0 * wave_b, 1))
            shr_val = max(2.0, round(13.5 + 7.5 * wave_b + 0.25 * hour, 1))
            srh_proxy = max(20.0, round(95.0 + 75.0 * wave_a, 1))
            scp_val = round((cape_val / 1000.0) * (shr_val / 20.0) * (srh_proxy / 50.0), 2)

            mucape.append(cape_val)
            shear06.append(shr_val)
            scp.append(scp_val)

    return {
        "model": "MEPS",
        "run": run,
        "hour": hour,
        "rows": rows,
        "cols": cols,
        "lon_min": lon_min,
        "lon_max": lon_max,
        "lat_min": lat_min,
        "lat_max": lat_max,
        "mucape": mucape,
        "shear06": shear06,
        "scp": scp,
    }


def build_profiles_payload(run: str, hour: int) -> dict[str, object]:
    levels = [1000, 925, 850, 700, 500, 300, 200]
    z_km = [0.1, 0.8, 1.5, 3.0, 5.6, 9.2, 11.8]
    stations_out: list[dict[str, object]] = []

    for idx, st in enumerate(STATIONS):
        lat_shift = (st["lat"] - 62.0) * -0.7
        lon_shift = math.sin((st["lon"] - 24.0 + int(run) * 0.2) * 0.4) * 2.0
        base_t = round(15.5 + lat_shift + lon_shift - (hour % 6) * 0.35, 1)
        base_td = round(base_t - 4.2, 1)

        t_c = [
            base_t,
            round(base_t - 5.2, 1),
            round(base_t - 10.4, 1),
            round(base_t - 20.2, 1),
            round(base_t - 34.5, 1),
            round(base_t - 52.0, 1),
            -56.0,
        ]
        td_c = [
            base_td,
            round(base_td - 3.0, 1),
            round(base_td - 5.8, 1),
            round(base_td - 11.5, 1),
            round(base_td - 21.0, 1),
            round(base_td - 34.0, 1),
            -68.0,
        ]
        tp_c = [
            round(base_t + 3.2, 1),
            round(base_t - 1.5, 1),
            round(base_t - 6.8, 1),
            round(base_t - 17.5, 1),
            round(base_t - 33.5, 1),
            round(base_t - 53.0, 1),
            -58.0,
        ]

        shear_mult = 0.85 + ((idx + int(run)) % 4) * 0.14 + hour * 0.02
        u_ms = [round(u * shear_mult, 1) for u in (-3.0, 2.5, 7.5, 13.5, 18.5, 22.0, 19.0)]
        v_ms = [round(v * shear_mult, 1) for v in (3.5, 8.0, 11.0, 9.5, 5.5, 2.0, 1.0)]

        stations_out.append(
            {
                "id": st["id"],
                "name": st["name"],
                "lon": st["lon"],
                "lat": st["lat"],
                "el_hpa": 245,
                "levels": levels,
                "z_km": z_km,
                "t_c": t_c,
                "td_c": td_c,
                "tp_c": tp_c,
                "u_ms": u_ms,
                "v_ms": v_ms,
            }
        )

    return {
        "model": "MEPS",
        "run": run,
        "hour": hour,
        "stations": stations_out,
    }


def build_payloads_from_netcdf(nc_path: Path, run: str, hour: int) -> tuple[dict[str, object], dict[str, object]]:
    if xr is None:
        raise RuntimeError("xarray ei ole asennettu.")

    with xr.open_dataset(nc_path) as ds:
        cape_da = pick_da(ds, ["mucape", "cape", "cape_ml", "sbcape", "convective_available_potential_energy"])
        u10_da = pick_da(ds, ["u10", "x_wind_10m", "u_10m", "10u"])
        v10_da = pick_da(ds, ["v10", "y_wind_10m", "v_10m", "10v"])
        u500_da = pick_da(ds, ["u_500", "u500"])
        v500_da = pick_da(ds, ["v_500", "v500"])
        shear_da = pick_da(ds, ["shear06", "wind_shear_0_6km"])

        if cape_da is None:
            raise KeyError("CAPE-muuttujaa ei löytynyt NetCDF-tiedostosta.")

        cape_2d, lons_2d, lats_2d = extract_2d_lat_lon(select_hour_slice(cape_da, hour))
        rows, cols = cape_2d.shape

        if shear_da is not None:
            shear_2d, _, _ = extract_2d_lat_lon(select_hour_slice(shear_da, hour))
        elif u10_da is not None and v10_da is not None and u500_da is not None and v500_da is not None:
            u0, _, _ = extract_2d_lat_lon(select_hour_slice(u10_da, hour))
            v0, _, _ = extract_2d_lat_lon(select_hour_slice(v10_da, hour))
            u6, _, _ = extract_2d_lat_lon(select_hour_slice(u500_da, hour))
            v6, _, _ = extract_2d_lat_lon(select_hour_slice(v500_da, hour))
            shear_2d = np.hypot(u6 - u0, v6 - v0)
        else:
            shear_2d = np.full((rows, cols), 12.0, dtype=float)

        scp_2d = np.round((np.maximum(0.0, cape_2d) / 1000.0) * (np.maximum(0.0, shear_2d) / 20.0) * 1.5, 2)

        grid_payload: dict[str, object] = {
            "model": "MEPS",
            "run": run,
            "hour": hour,
            "rows": int(rows),
            "cols": int(cols),
            "lon_min": float(np.min(lons_2d)),
            "lon_max": float(np.max(lons_2d)),
            "lat_min": float(np.min(lats_2d)),
            "lat_max": float(np.max(lats_2d)),
            "mucape": [round(float(x), 1) for x in cape_2d.ravel()],
            "shear06": [round(float(x), 1) for x in shear_2d.ravel()],
            "scp": [float(x) for x in scp_2d.ravel()],
        }

        t3d_da = pick_da(ds, ["t", "air_temperature", "temperature"])
        td3d_da = pick_da(ds, ["td", "dew_point_temperature"])
        u3d_da = pick_da(ds, ["u", "x_wind"])
        v3d_da = pick_da(ds, ["v", "y_wind"])

        stations_out: list[dict[str, object]] = []
        for st in STATIONS:
            r, c = nearest_ij(lons_2d, lats_2d, st["lon"], st["lat"])
            if t3d_da is not None and u3d_da is not None and v3d_da is not None:
                t_sl = select_hour_slice(t3d_da, hour)
                u_sl = select_hour_slice(u3d_da, hour)
                v_sl = select_hour_slice(v3d_da, hour)
                td_sl = select_hour_slice(td3d_da, hour) if td3d_da is not None else None

                p_coord = next((d for d in ("pressure", "plev", "level", "isobaricInhPa") if d in t_sl.dims), None)
                if p_coord is not None:
                    levels = [int(round(float(v))) for v in np.asarray(t_sl.coords[p_coord].values, dtype=float)]
                    t_c = [round(float(v), 1) for v in to_celsius_if_kelvin(np.asarray(t_sl.isel({p_coord: slice(None)}).values, dtype=float)[:, r, c])]
                    u_ms = [round(float(v), 1) for v in np.asarray(u_sl.isel({p_coord: slice(None)}).values, dtype=float)[:, r, c]]
                    v_ms = [round(float(v), 1) for v in np.asarray(v_sl.isel({p_coord: slice(None)}).values, dtype=float)[:, r, c]]
                    if td_sl is not None:
                        td_c = [round(float(v), 1) for v in to_celsius_if_kelvin(np.asarray(td_sl.isel({p_coord: slice(None)}).values, dtype=float)[:, r, c])]
                    else:
                        td_c = [round(t - 4.5, 1) for t in t_c]

                    stations_out.append({
                        "id": st["id"],
                        "name": st["name"],
                        "lon": st["lon"],
                        "lat": st["lat"],
                        "el_hpa": 250,
                        "levels": levels,
                        "t_c": t_c,
                        "td_c": td_c,
                        "u_ms": u_ms,
                        "v_ms": v_ms,
                    })

        if not stations_out:
            fallback_prof = build_profiles_payload(run, hour)
            stations_out = fallback_prof["stations"]  # type: ignore[assignment]

        profiles_payload: dict[str, object] = {
            "model": "MEPS",
            "run": run,
            "hour": hour,
            "stations": stations_out,
        }
        return grid_payload, profiles_payload


def write_pair(run: str, hour: int, out_dir: Path, data_dir: Path = Path("meps_raw")) -> None:
    hh = f"{hour:02d}"
    grid_path = out_dir / f"meps_{run}_grid_{hh}h.json.gz"
    prof_path = out_dir / f"meps_{run}_profiles_{hh}h.json"

    nc_path = find_netcdf_for_run_hour(data_dir, run, hour)
    if nc_path is not None:
        try:
            grid_payload, profiles_payload = build_payloads_from_netcdf(nc_path, run, hour)
        except Exception as exc:
            print(f"Varoitus ({nc_path.name}): käytetään synteettistä dataa ({exc})", file=sys.stderr)
            grid_payload = build_grid_payload(run, hour)
            profiles_payload = build_profiles_payload(run, hour)
    else:
        grid_payload = build_grid_payload(run, hour)
        profiles_payload = build_profiles_payload(run, hour)

    grid_bytes = json.dumps(grid_payload, separators=(",", ":")).encode("utf-8")
    with gzip.open(grid_path, "wb", compresslevel=6) as gz_out:
        gz_out.write(grid_bytes)

    prof_text = json.dumps(profiles_payload, ensure_ascii=False, indent=2) + "\n"
    prof_path.write_text(prof_text, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generoi MEPS-ruudukko- ja luotaustiedostot.")
    parser.add_argument("--runs", nargs="+", default=["06", "12"])
    parser.add_argument("--hours", nargs="+", default=["1..6"])
    parser.add_argument("--data-dir", type=Path, default=Path("meps_raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("tiles"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    runs = parse_runs(args.runs)
    hours = parse_hours(args.hours)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.data_dir.mkdir(parents=True, exist_ok=True)

    tasks = [(r, h, args.out_dir, args.data_dir) for r in runs for h in hours]
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        list(pool.map(lambda item: write_pair(*item), tasks))

    print(f"Generoitu {len(tasks)} tunti-paria kansioon '{args.out_dir}' (ajot: {runs}, tunnit: {hours}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
