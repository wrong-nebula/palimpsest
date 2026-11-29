"""Build the Round-4 Multi-Class Voter Deck (`M501`+ -> `symbol_r4_candidates.json` + `/r4_crops/*.jpg`).

Includes:
  1. ~165 high-precision pre-WWII / early-Showa `⚒` (`mine_quarry`) coal & metal mine candidates across Japan.
  2. 26 abandoned Castle Grounds / Sengoku `山城` (`castle_ruin`, historical + 0.5m LiDAR `horikiri` ridge-cuts).
  3. 26 Burial Mounds / Kofun (`burial_mound`, historical + 0.5m LiDAR `mound_pit` tumuli).

Each candidate gets 5 synchronized inspection crops (`224x224` crisp JPEG/PNG in `viewer/{public,dist}/r4_crops/`):
  - `glyph`: 4x unobstructed zoom on `⚒` (or 2x historical site center for Castles/Mounds) with edge ticks
  - `ctx`  : Pre-war `kjmapw` context (~340 m) with reticle ring
  - `mod`  : Modern 2026 GSI `std` topographic map (vanished / ruin check)
  - `rel`  : DEM Slope + Hillshade Relief (`hillshademap` z16 + `slopemap` z15 Red-Slope Relief)
  - `ort`  : Modern GSI `seamlessphoto` aerial orthophoto
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import shutil
import urllib.request
import warnings

import numpy as np
from rasterio.io import MemoryFile
from scipy.ndimage import zoom

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
SHRINES_DIR = REPO_ROOT / "experiments" / "shrines"
COLAB_OUT = SHRINES_DIR / "colab_outputs"
PUBLIC_DIR = REPO_ROOT / "viewer" / "public"
DIST_DIR = REPO_ROOT / "viewer" / "dist"
TMP_DIR = Path("/private/var/folders/z5/6rm_mqdx6nz17tgp5kwpksb80000gn/T/opencode")


def decode_img_bytes(raw: bytes) -> np.ndarray | None:
    try:
        with MemoryFile(raw) as mf:
            with mf.open() as ds:
                arr = ds.read()
                if arr.shape[0] == 1:
                    cmap = ds.colormap(1)
                    if cmap:
                        lut = np.zeros((256, 3), dtype=np.uint8)
                        for k, rgba in cmap.items():
                            if 0 <= k < 256:
                                lut[k] = rgba[:3]
                        return lut[arr[0]]
                    arr = np.repeat(arr, 3, axis=0)
                elif arr.shape[0] == 2:
                    arr = np.repeat(arr[:1], 3, axis=0)
                return np.transpose(arr[:3], (1, 2, 0)).astype(np.uint8)
    except Exception:
        return None


def save_jpg(rgb: np.ndarray, path: Path, quality: int = 87) -> None:
    h, w, _ = rgb.shape
    chw = np.transpose(rgb, (2, 0, 1)).astype(np.uint8)
    with MemoryFile() as mf:
        with mf.open(driver="JPEG", height=h, width=w, count=3, dtype="uint8", quality=quality) as ds:
            ds.write(chw)
        path.write_bytes(mf.read())


def save_png(rgb: np.ndarray, path: Path) -> None:
    h, w, _ = rgb.shape
    chw = np.transpose(rgb, (2, 0, 1)).astype(np.uint8)
    with MemoryFile() as mf:
        with mf.open(driver="PNG", height=h, width=w, count=3, dtype="uint8") as ds:
            ds.write(chw)
        path.write_bytes(mf.read())


def draw_ticks(rgb: np.ndarray, color: tuple[int, int, int] = (235, 45, 45)) -> np.ndarray:
    out = rgb.copy()
    h, w, _ = out.shape
    cy, cx = h // 2, w // 2
    out[0:14, cx - 1 : cx + 2] = color
    out[h - 14 : h, cx - 1 : cx + 2] = color
    out[cy - 1 : cy + 2, 0:14] = color
    out[cy - 1 : cy + 2, w - 14 : w] = color
    return out


def draw_ring(rgb: np.ndarray, r: int = 24, color: tuple[int, int, int] = (235, 40, 40)) -> np.ndarray:
    out = rgb.copy()
    h, w, _ = out.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    mask = (dist >= r - 1.2) & (dist <= r + 1.2)
    out[mask] = color
    return out


_TILE_CACHE: dict[str, np.ndarray] = {}


def fetch_tile_cached(url: str, fallback_val: int = 242) -> np.ndarray:
    if url in _TILE_CACHE:
        return _TILE_CACHE[url]
    req = urllib.request.Request(url, headers={"User-Agent": "PalimpsestResearch/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=7) as r:
            if r.status == 200:
                arr = decode_img_bytes(r.read())
                if arr is not None and arr.shape[:2] == (256, 256):
                    _TILE_CACHE[url] = arr
                    return arr
    except Exception:
        pass
    blank = np.full((256, 256, 3), fallback_val, dtype=np.uint8)
    _TILE_CACHE[url] = blank
    return blank


def crop_xyz_centered(url_fn, lat: float, lon: float, z: int, size: int = 224) -> np.ndarray:
    n = 2.0**z
    fx = (lon + 180.0) / 360.0 * n
    lr = math.radians(lat)
    fy = (1.0 - math.log(math.tan(lr) + 1.0 / math.cos(lr)) / math.pi) / 2.0 * n
    gx = int(round(fx * 256.0))
    gy = int(round(fy * 256.0))
    half = size // 2
    x0, x1 = gx - half, gx + half
    y0, y1 = gy - half, gy + half
    tx0, tx1 = x0 // 256, (x1 - 1) // 256
    ty0, ty1 = y0 // 256, (y1 - 1) // 256

    mos = np.full(((ty1 - ty0 + 1) * 256, (tx1 - tx0 + 1) * 256, 3), 242, dtype=np.uint8)
    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            mos[(ty - ty0) * 256 : (ty - ty0 + 1) * 256, (tx - tx0) * 256 : (tx - tx0 + 1) * 256] = fetch_tile_cached(
                url_fn(z, tx, ty)
            )
    ly0, lx0 = y0 - ty0 * 256, x0 - tx0 * 256
    return mos[ly0 : ly0 + size, lx0 : lx0 + size].copy()


def build_red_slope_hillshade(lat: float, lon: float) -> np.ndarray:
    """Blend GSI z=16 hillshademap with 2x upsampled z=15 slopemap for crisp Red-Slope archaeological relief."""
    hs16 = crop_xyz_centered(
        lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/hillshademap/{z}/{x}/{y}.png",
        lat,
        lon,
        z=16,
        size=224,
    ).astype(np.float32) / 255.0
    sl15_raw = crop_xyz_centered(
        lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/slopemap/{z}/{x}/{y}.png",
        lat,
        lon,
        z=15,
        size=112,
    ).astype(np.float32) / 255.0
    sl16 = np.clip(zoom(sl15_raw, (2.0, 2.0, 1.0), order=1), 0.0, 1.0)
    # Steep slopes darkened in grayscale slopemap -> tint warm terracotta/red + multiply hillshade!
    steep = np.clip(1.0 - sl16.mean(axis=-1, keepdims=True), 0.0, 1.0)
    lum = hs16.mean(axis=-1, keepdims=True)
    base_r = np.clip(0.95 * (1.0 - 0.18 * steep) * (0.42 + 0.65 * lum), 0.0, 1.0)
    base_g = np.clip(0.93 * (1.0 - 0.62 * steep) * (0.40 + 0.65 * lum), 0.0, 1.0)
    base_b = np.clip(0.90 * (1.0 - 0.72 * steep) * (0.40 + 0.65 * lum), 0.0, 1.0)
    rgb = (np.concatenate([base_r, base_g, base_b], axis=-1) * 255.0).astype(np.uint8)
    return rgb


REGION_LABELS = {
    "fukuoka": ("Fukuoka / Chikuho", "Fukuoka"),
    "saga": ("Saga / Karatsu", "Saga"),
    "sasebo": ("Sasebo / Hokusho", "Sasebo"),
    "nagasaki": ("Nagasaki / Takashima", "Nagasaki"),
    "yamaguchi": ("Yamaguchi / Ube", "Yamaguchi"),
    "omuta": ("Omuta / Miike", "Omuta"),
    "kushiro": ("Kushiro (Hokkaido)", "Kushiro"),
    "sapporo": ("Sapporo (Hokkaido)", "Sapporo"),
    "muroran": ("Muroran (Hokkaido)", "Muroran"),
    "chukyo": ("Aichi / Gifu (Tono)", "Chukyo"),
    "sendai": ("Sendai / Miyagi", "Sendai"),
    "hamamatsu": ("Shizuoka / Totomi", "Shizuoka"),
    "kanto": ("Hitachi / Ashio (Kanto)", "Kanto"),
    "tohoku_pacific_coast": ("Joban / Kamaishi", "Tohoku"),
    "toyo": ("Besshi (Ehime)", "Ehime"),
    "omi": ("Omi (Shiga)", "Shiga"),
    "okayama": ("Kibi / Okayama", "Okayama"),
    "keihansin": ("Kinai (Osaka/Kyoto/Hyogo)", "Kinai"),
    "hiroshima": ("Hiroshima / Aki", "Hiroshima"),
    "matsuyama": ("Matsuyama (Ehime)", "Ehime"),
    "kanazawa": ("Kanazawa / Kaga", "Kanazawa"),
    "kumamoto": ("Kumamoto / Higo", "Kumamoto"),
}


def render_one_candidate(args: tuple[int, dict, Path, Path]) -> dict:
    idx, raw, pub_crops, dist_crops = args
    code = f"M{501 + idx:03d}"
    kind = raw["target_kind"]
    fn = raw["fn"]
    ep = raw["ep"]
    z_hist = int(raw.get("z", 16))
    lat = float(raw["lat"])
    lon = float(raw["lon"])
    yrs = raw.get("yrs", "Pre-War")

    def kj_url(z: int, x: int, y: int) -> str:
        return f"https://ktgis.net/kjmapw/kjtilemap/{fn}/{ep}/{z}/{x}/{(1 << z) - y - 1}.png"

    if kind == "mine":
        # 56x56 at native z_hist -> 4x nearest-neighbor upscale = 224x224 unobstructed glyph!
        patch56 = crop_xyz_centered(kj_url, lat, lon, z=z_hist, size=56)
        glyph_img = draw_ticks(np.repeat(np.repeat(patch56, 4, axis=0), 4, axis=1))
        ctx_raw = crop_xyz_centered(kj_url, lat, lon, z=z_hist, size=224 if z_hist == 16 else 140)
        if ctx_raw.shape[0] != 224:
            ctx_raw = zoom(ctx_raw, (224.0 / ctx_raw.shape[0], 224.0 / ctx_raw.shape[1], 1.0), order=1).astype(np.uint8)
        ctx_img = draw_ring(ctx_raw, r=24)
    else:
        # Castle or Burial Mound: 112x112 -> 2x upscale = 224x224 earthwork / mound zoom
        patch112 = crop_xyz_centered(kj_url, lat, lon, z=z_hist, size=112)
        glyph_img = draw_ticks(np.repeat(np.repeat(patch112, 2, axis=0), 2, axis=1))
        ctx_img = draw_ring(crop_xyz_centered(kj_url, lat, lon, z=z_hist, size=224), r=28)

    mod_img = draw_ring(
        crop_xyz_centered(lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/std/{z}/{x}/{y}.png", lat, lon, z=16, size=224),
        r=24,
    )
    rel_img = draw_ring(build_red_slope_hillshade(lat, lon), r=24, color=(30, 110, 245))
    ort_img = draw_ring(
        crop_xyz_centered(lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg", lat, lon, z=16, size=224),
        r=24,
    )

    # Save crisp PNG for unobstructed glyph, JPEG for context/modern/relief/ortho
    g_name = f"{code}_glyph.png"
    c_name = f"{code}_ctx.jpg"
    m_name = f"{code}_mod.jpg"
    r_name = f"{code}_rel.jpg"
    o_name = f"{code}_ort.jpg"

    save_png(glyph_img, pub_crops / g_name)
    save_jpg(ctx_img, pub_crops / c_name)
    save_jpg(mod_img, pub_crops / m_name)
    save_jpg(rel_img, pub_crops / r_name)
    save_jpg(ort_img, pub_crops / o_name)

    for nm in (g_name, c_name, m_name, r_name, o_name):
        shutil.copy2(pub_crops / nm, dist_crops / nm)

    reg_lbl, reg_short = REGION_LABELS.get(fn, (fn.title(), fn.title()))
    if raw.get("tag"):
        reg_lbl = raw["tag"].replace("-", " ")

    return {
        "code": code,
        "target_kind": kind,
        "site_name": raw.get("site_name", ""),
        "lat": round(lat, 6),
        "lon": round(lon, 6),
        "region_folder": fn,
        "region_short": reg_short,
        "region_label": reg_lbl,
        "epoch": ep,
        "epoch_label": f"Imperial/Showa ({yrs})",
        "score": round(float(raw.get("score", raw.get("combo", 0.85))), 3),
        "ncc": round(float(raw.get("ncc", 0.0)), 3),
        "bucket_note": raw.get("bucket_note", "Pre-War ⚒ Active Mine Symbol"),
        "relief_label": "4. Red-Slope DEM Hillshade (赤色傾斜陰影)",
        "glyph_url": f"/r4_crops/{g_name}",
        "ctx_url": f"/r4_crops/{c_name}",
        "mod_url": f"/r4_crops/{m_name}",
        "rel_url": f"/r4_crops/{r_name}",
        "ort_url": f"/r4_crops/{o_name}",
    }


def main() -> None:
    mines_raw = json.loads((TMP_DIR / "r4_mines_verified_clean.json").read_text())
    ck_raw = json.loads((TMP_DIR / "r4_castles_and_kofun.json").read_text())

    all_raw: list[dict] = []
    for m in mines_raw:
        all_raw.append({
            "target_kind": "mine",
            "site_name": "",
            "lat": m["lat"],
            "lon": m["lon"],
            "fn": m["fn"],
            "ep": m["ep"],
            "z": m["z"],
            "yrs": m.get("yrs", "1924-1956"),
            "tag": m.get("tag", ""),
            "score": m.get("combo", 0.8),
            "ncc": m.get("ncc", 0.75),
            "bucket_note": f"Pre-War ⚒ Mine ({m.get('tag', m['fn'])}, NCC={m.get('ncc', 0.0):.2f})",
        })
    all_raw.extend(ck_raw["castles"])
    all_raw.extend(ck_raw["mounds"])

    pub_crops = PUBLIC_DIR / "r4_crops"
    dist_crops = DIST_DIR / "r4_crops"
    pub_crops.mkdir(parents=True, exist_ok=True)
    dist_crops.mkdir(parents=True, exist_ok=True)

    print(f"Rendering 5-panel crops for {len(all_raw)} Round-4 candidates ({len(mines_raw)} ⚒ mines, {len(ck_raw['castles'])} ⛫ castles, {len(ck_raw['mounds'])} ∴ burial mounds)...", flush=True)
    tasks = [(i, r, pub_crops, dist_crops) for i, r in enumerate(all_raw)]
    with ThreadPoolExecutor(max_workers=24) as ex:
        candidates = list(ex.map(render_one_candidate, tasks))

    payload = {
        "schema": "palimpsest_symbol_r4_candidates_v1",
        "total_candidates": len(candidates),
        "counts_by_kind": {
            "mine": len(mines_raw),
            "castle": len(ck_raw["castles"]),
            "mound": len(ck_raw["mounds"]),
        },
        "candidates": candidates,
    }
    raw_json = json.dumps(payload, ensure_ascii=False, indent=2)
    for dst in (
        COLAB_OUT / "symbol_r4_candidates.json",
        PUBLIC_DIR / "data" / "symbol_r4_candidates.json",
        DIST_DIR / "data" / "symbol_r4_candidates.json",
    ):
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(raw_json)
    print(f"Done! Wrote {len(candidates)} Round-4 candidates (`M501`..`M{500+len(candidates):03d}`) and 5x crops.", flush=True)


if __name__ == "__main__":
    main()
