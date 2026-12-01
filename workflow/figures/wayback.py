"""Fetch dated very-high-resolution Esri World Imagery Wayback chips.

Self-contained module (imported by figures/example_imagery.py) to query the Esri Wayback configuration and
metadata services, identify distinct imagery captures over time for any coordinate, and crop square chips in Web
Mercator projection corrected for ground latitude.

Inputs: Esri Wayback configuration, metadata and tile services (internet access)
Outputs: workflow/figures/wayback_cache.json (cached capture lists) and, only when out_png is given, a PNG chip
Run: normally imported (`import wayback`); `pixi run python workflow/figures/wayback.py` runs a demo for one
     location and writes chip_<date>.png files into the current directory
"""

import datetime
from io import BytesIO
import json
import math
from pathlib import Path
import re
import site
import sys
import time

# Ensure user site-packages are available (e.g. if running in a bare venv)
_user_site = site.getusersitepackages()
if _user_site and _user_site not in sys.path:
    sys.path.append(_user_site)

import numpy as np
from PIL import Image
import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

# Earth radius and circumference in Web Mercator (EPSG:3857)
R_EARTH = 6378137.0
C_EARTH = 2.0 * math.pi * R_EARTH
WAYBACK_CONFIG_URL = "https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json"


def _get_session():
    """Create a requests session with retries, pooling, and a browser-like User-Agent."""
    session = requests.Session()
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    })
    retries = Retry(
        total=4,
        backoff_factor=0.5,
        status_forcelist=[429, 500, 502, 503, 504],
        raise_on_status=False
    )
    adapter = HTTPAdapter(max_retries=retries, pool_connections=16, pool_maxsize=16)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


_GLOBAL_SESSION = None


def get_default_session():
    """Return shared requests session."""
    global _GLOBAL_SESSION
    if _GLOBAL_SESSION is None:
        _GLOBAL_SESSION = _get_session()
    return _GLOBAL_SESSION


def releases():
    """
    Download Wayback configuration and return list of release dicts:
    {release_num, title, release_date, tile_url, metadata_url}, sorted by release_date.
    """
    session = get_default_session()
    resp = session.get(WAYBACK_CONFIG_URL, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    date_re = re.compile(r"\d{4}-\d{2}-\d{2}")
    rel_list = []
    for key, val in data.items():
        title = val.get("itemTitle", "")
        m = date_re.search(title)
        rel_date = datetime.date.fromisoformat(m.group(0)) if m else datetime.date.min
        rel_list.append({
            "release_num": int(key),
            "title": title,
            "release_date": rel_date,
            "tile_url": val.get("itemURL", ""),
            "metadata_url": val.get("metadataLayerUrl", "")
        })

    rel_list.sort(key=lambda x: x["release_date"])
    return rel_list


def capture_meta(rel, lon, lat, zoom=17, session=None):
    """
    Query the release's metadata service at the point and return:
    {src_date, provider, resolution_m, accuracy}
    """
    meta_url = rel.get("metadata_url", "") if isinstance(rel, dict) else str(rel)
    sess = session or get_default_session()

    # The metadata map service layer id for zoom z is max(0, min(13, 23 - z))
    layer_id = max(0, min(13, 23 - zoom))
    query_params = {
        "geometry": f"{lon},{lat}",
        "geometryType": "esriGeometryPoint",
        "inSR": "4326",
        "spatialRel": "esriSpatialRelIntersects",
        "outFields": "*",
        "returnGeometry": "false",
        "f": "json"
    }

    def _query(lid):
        url = f"{meta_url.rstrip('/')}/{lid}/query"
        for _ in range(3):
            try:
                r = sess.get(url, params=query_params, timeout=12)
                if r.status_code == 200:
                    d = r.json()
                    if "error" not in d:
                        return d.get("features", [])
            except Exception:
                time.sleep(0.3)
        return []

    features = _query(layer_id)

    # Fallback if primary layer yields no features: inspect metadata service layer scale
    if not features:
        alt_layer = None
        target_scale = 559082264.0287178 / (2 ** zoom)
        try:
            info_resp = sess.get(f"{meta_url.rstrip('/')}?f=json", timeout=10)
            if info_resp.status_code == 200:
                layers_info = info_resp.json().get("layers", [])
                for lyr in layers_info:
                    min_s = lyr.get("minScale", 0)
                    max_s = lyr.get("maxScale", 0)
                    if (min_s == 0 or min_s >= target_scale) and (max_s == 0 or max_s <= target_scale):
                        alt_layer = lyr.get("id")
                        break
        except Exception:
            pass

        if alt_layer is not None and alt_layer != layer_id:
            features = _query(alt_layer)

        # Final fallback: try layer IDs 0..13
        if not features:
            for lid in range(14):
                if lid in (layer_id, alt_layer):
                    continue
                features = _query(lid)
                if features:
                    break

    if not features:
        return {"src_date": None, "provider": None, "resolution_m": None, "accuracy": None}

    attrs = features[0].get("attributes", {})

    # Extract src_date from SRC_DATE2 (epoch ms) or SRC_DATE (YYYYMMDD)
    src_date = None
    sd2 = attrs.get("SRC_DATE2")
    if sd2 is not None and sd2 > 0:
        try:
            src_date = datetime.datetime.fromtimestamp(sd2 / 1000.0, tz=datetime.timezone.utc).date()
        except Exception:
            pass

    if src_date is None:
        sd = attrs.get("SRC_DATE")
        if sd:
            sd_str = str(sd).strip()
            if len(sd_str) == 8 and sd_str.isdigit():
                try:
                    src_date = datetime.date(int(sd_str[:4]), int(sd_str[4:6]), int(sd_str[6:8]))
                except Exception:
                    pass

    # Provider from SRC_DESC / NICE_DESC
    provider = (attrs.get("SRC_DESC") or "").strip() or (attrs.get("NICE_DESC") or "").strip() or None

    # Resolution and accuracy
    res = attrs.get("SRC_RES")
    resolution_m = float(res) if res is not None else None

    acc = attrs.get("SRC_ACC")
    accuracy = float(acc) if acc is not None else None

    return {
        "src_date": src_date,
        "provider": provider,
        "resolution_m": resolution_m,
        "accuracy": accuracy
    }


def distinct_captures(lon, lat, zoom=17):
    """
    Walk all releases, call capture_meta, and keep one release per distinct src_date
    (the earliest release that carries it). Return the list sorted by src_date.
    Cached to a JSON file next to the script keyed by lon,lat,zoom.
    """
    cache_path = Path(__file__).resolve().parent / "wayback_cache.json"
    cache_key = f"{round(lon, 5)},{round(lat, 5)},{zoom}"

    cache_data = {}
    if cache_path.exists():
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                cache_data = json.load(f)
        except Exception:
            cache_data = {}

    if cache_key in cache_data:
        # Load and deserialize cached captures
        cached_items = cache_data[cache_key]
        results = []
        for item in cached_items:
            entry = dict(item)
            if entry.get("release_date"):
                entry["release_date"] = datetime.date.fromisoformat(entry["release_date"])
            if entry.get("src_date"):
                entry["src_date"] = datetime.date.fromisoformat(entry["src_date"])
            results.append(entry)
        results.sort(key=lambda x: x["src_date"])
        return results

    # Not cached: query releases
    all_releases = releases()
    earliest_by_src_date = {}
    session = get_default_session()

    for rel in all_releases:
        meta = capture_meta(rel, lon, lat, zoom=zoom, session=session)
        src_date = meta.get("src_date")
        if src_date is not None and src_date not in earliest_by_src_date:
            earliest_by_src_date[src_date] = {**rel, **meta}
        time.sleep(0.02)  # Polite pause between queries

    sorted_results = sorted(earliest_by_src_date.values(), key=lambda x: x["src_date"])

    # Write to cache
    serialized = []
    for item in sorted_results:
        entry = dict(item)
        if isinstance(entry.get("release_date"), datetime.date):
            entry["release_date"] = entry["release_date"].isoformat()
        if isinstance(entry.get("src_date"), datetime.date):
            entry["src_date"] = entry["src_date"].isoformat()
        serialized.append(entry)

    cache_data[cache_key] = serialized
    try:
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(cache_data, f, indent=2)
    except Exception as e:
        print(f"Warning: Failed to write cache: {e}", file=sys.stderr)

    return sorted_results


def chip(rel, lon, lat, half_size_m=300, zoom=17, out_png=None):
    """
    Fetch Web Mercator tiles covering the square of half-width half_size_m
    (metres on the ground, corrected for latitude) around (lon, lat) from rel tile_url,
    mosaic with Pillow, crop exactly to the square, return a numpy RGB array
    (and save PNG if out_png).
    """
    tile_url_tmpl = rel.get("tile_url", "") if isinstance(rel, dict) else str(rel)
    session = get_default_session()

    n = 2 ** zoom
    lat_rad = math.radians(lat)

    # Ground resolution in meters per pixel at latitude
    ground_res = (C_EARTH * math.cos(lat_rad)) / (256.0 * n)
    half_px = half_size_m / ground_res

    # Center coordinates in global Web Mercator pixel space
    center_px = (lon + 180.0) / 360.0 * n * 256.0
    center_py = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n * 256.0

    # Bounds in global pixel space
    x_min = center_px - half_px
    x_max = center_px + half_px
    y_min = center_py - half_px
    y_max = center_py + half_px

    # Tile column and row ranges
    col_min = int(math.floor(x_min / 256.0))
    col_max = int(math.floor(x_max / 256.0))
    row_min = int(math.floor(y_min / 256.0))
    row_max = int(math.floor(y_max / 256.0))

    canvas_w = (col_max - col_min + 1) * 256
    canvas_h = (row_max - row_min + 1) * 256
    canvas = Image.new("RGB", (canvas_w, canvas_h), (0, 0, 0))

    for col in range(col_min, col_max + 1):
        for row in range(row_min, row_max + 1):
            url = tile_url_tmpl.format(level=zoom, row=row, col=col)
            tile_img = None
            for _ in range(3):
                try:
                    resp = session.get(url, timeout=15)
                    if resp.status_code == 200:
                        tile_img = Image.open(BytesIO(resp.content)).convert("RGB")
                        break
                except Exception:
                    time.sleep(0.2)

            if tile_img is None:
                tile_img = Image.new("RGB", (256, 256), (0, 0, 0))

            paste_x = (col - col_min) * 256
            paste_y = (row - row_min) * 256
            canvas.paste(tile_img, (paste_x, paste_y))

    # Crop exactly to the square of size 2 * half_px
    dim = round(2.0 * half_px)
    crop_left = round(center_px - half_px) - col_min * 256
    crop_top = round(center_py - half_px) - row_min * 256
    crop_right = crop_left + dim
    crop_bottom = crop_top + dim

    cropped = canvas.crop((crop_left, crop_top, crop_right, crop_bottom))

    if out_png:
        out_path = Path(out_png)
        cropped.save(out_path, "PNG")

    return np.array(cropped)


if __name__ == "__main__":
    lon = 30.74812
    lat = -30.18757
    zoom = 17

    print(f"Fetching distinct captures for lon={lon}, lat={lat}, zoom={zoom}...")
    captures = distinct_captures(lon, lat, zoom=zoom)

    print(f"\nDistinct captures found ({len(captures)}):")
    for c in captures:
        print(f"  Capture: {c['src_date']} | Release: {c['release_date']} ({c['title']}) | Provider: {c['provider']} | Res: {c['resolution_m']}m | Acc: {c['accuracy']}m")

    # Pick earliest, middle, and latest captures
    if captures:
        sample_indices = [0, len(captures) // 2, len(captures) - 1]
        # Deduplicate while preserving order if few captures exist
        chosen = []
        seen = set()
        for idx in sample_indices:
            if idx not in seen:
                seen.add(idx)
                chosen.append(captures[idx])

        written_pngs = []
        print("\nFetching and saving chips:")
        for c in chosen:
            date_str = str(c["src_date"])
            png_name = f"chip_{date_str}.png"
            arr = chip(c, lon, lat, half_size_m=300, zoom=zoom, out_png=png_name)
            written_pngs.append(png_name)
            print(f"  Saved {png_name} (array shape: {arr.shape})")

        print("\n=== Summary ===")
        print("Distinct capture dates found:")
        for c in captures:
            print(f"  - {c['src_date']}")

        print("\nPNG files written:")
        for f in written_pngs:
            print(f"  - {f}")
