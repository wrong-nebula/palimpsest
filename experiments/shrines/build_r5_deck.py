"""Build the Round-5 Class-Balancing Voter Deck (`C701`+ -> `symbol_r5_candidates.json` + `/r5_crops/*`).

Covers ONLY the 3 under-represented classes (~115 cards total):
  1. ~41 Abandoned Castles / Sengoku `山城` (`castle`, `⛫` -> `castle_ruin`), strict `1 m` Bare-Earth LiDAR Red Relief (`赤色立体地図`).
  2. ~42 Burial Mounds / Kofun (`mound`, `∴` -> `burial_mound`), strict `1 m` Bare-Earth LiDAR Red Relief (`赤色立体地図`).
  3. ~32 Pre-War `文` Schools (`bun`, `文` -> `school_bun`), 4x unobstructed pre-war glyph zoom.

Every candidate gets 5 synchronized `224x224` inspection panels in `viewer/{public,dist}/r5_crops/`:
  - `glyph`: 4x unobstructed `文` glyph zoom (for Schools) or 2x pre-war earthwork/tumulus zoom (for Castles/Mounds)
  - `ctx`  : Pre-war `kjmapw` context (~340 m) with reticle ring
  - `mod`  : Modern 2026 GSI `std` topographic map (vanished / ruin check)
  - `rel`  : 1 m Bare-Earth Airborne LiDAR Red Relief (`赤色立体地図` / Chiba RRIM from `dem1a_png@z17`)
  - `ort`  : Modern GSI `seamlessphoto` aerial orthophoto
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import shutil
import urllib.error
import urllib.request
import warnings

import numpy as np
from rasterio.io import MemoryFile
from scipy.ndimage import distance_transform_edt, zoom

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
SHRINES_DIR = REPO_ROOT / "experiments" / "shrines"
COLAB_OUT = SHRINES_DIR / "colab_outputs"
PUBLIC_DIR = REPO_ROOT / "viewer" / "public"
DIST_DIR = REPO_ROOT / "viewer" / "dist"
TMP_DIR = Path("/private/var/folders/z5/6rm_mqdx6nz17tgp5kwpksb80000gn/T/opencode")


def decode_img_bytes(raw: bytes | None) -> np.ndarray | None:
    if not raw or len(raw) < 64:
        return None
    try:
        with MemoryFile(raw) as mf:
            with mf.open() as ds:
                arr = ds.read()
                if arr.shape[0] == 1:
                    try:
                        cmap = ds.colormap(1)
                        if cmap:
                            lut = np.zeros((256, 3), dtype=np.uint8)
                            for k, rgba in cmap.items():
                                if 0 <= k < 256:
                                    lut[k] = rgba[:3]
                            return lut[arr[0]]
                    except Exception:
                        pass
                    arr = np.repeat(arr, 3, axis=0)
                elif arr.shape[0] == 2:
                    arr = np.repeat(arr[:1], 3, axis=0)
                return np.transpose(arr[:3], (1, 2, 0)).astype(np.uint8)
    except Exception:
        return None


def save_jpg(rgb: np.ndarray, path: Path, quality: int = 89) -> None:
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


_RAW_CACHE: dict[str, bytes | None] = {}
_TILE_CACHE: dict[str, np.ndarray] = {}


def fetch_raw_cached(url: str, timeout: float = 6.0) -> bytes | None:
    if url in _RAW_CACHE:
        return _RAW_CACHE[url]
    for attempt in range(3):
        req = urllib.request.Request(url, headers={"User-Agent": "PalimpsestResearch/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                if r.status == 200:
                    b = r.read()
                    _RAW_CACHE[url] = b
                    return b
        except urllib.error.HTTPError as e:
            if e.code == 404:
                _RAW_CACHE[url] = None
                return None
        except Exception:
            pass
    _RAW_CACHE[url] = None
    return None


def fetch_tile_cached(url: str, fallback_val: int = 242) -> np.ndarray:
    if url in _TILE_CACHE:
        return _TILE_CACHE[url]
    arr = decode_img_bytes(fetch_raw_cached(url, timeout=6.0))
    if arr is not None and arr.shape[:2] == (256, 256):
        _TILE_CACHE[url] = arr
        return arr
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


def fetch_dem_elev_tile(lyr: str, z: int, tx: int, ty: int) -> np.ndarray | None:
    rgb_u8 = decode_img_bytes(fetch_raw_cached(f"https://cyberjapandata.gsi.go.jp/xyz/{lyr}/{z}/{tx}/{ty}.png", timeout=4.0))
    if rgb_u8 is None:
        return None
    rgb = rgb_u8.astype(np.int64)
    val = (rgb[:, :, 0] << 16) + (rgb[:, :, 1] << 8) + rgb[:, :, 2]
    return np.where(val == (1 << 23), np.nan, np.where(val < (1 << 23), val * 0.01, (val - (1 << 24)) * 0.01)).astype(np.float32)


def crop_dem_elev(lyr: str, z: int, lat: float, lon: float, span_m: float) -> np.ndarray | None:
    lr = math.radians(lat)
    n = 2.0**z
    mpp = 156543.03 * math.cos(lr) / n
    px = int(round(span_m / mpp))
    px += px % 2
    fx = (lon + 180.0) / 360.0 * n
    fy = (1.0 - math.log(math.tan(lr) + 1.0 / math.cos(lr)) / math.pi) / 2.0 * n
    gx, gy = int(round(fx * 256.0)), int(round(fy * 256.0))
    half = px // 2
    x0, x1 = gx - half, gx + half
    y0, y1 = gy - half, gy + half
    tx0, tx1 = x0 // 256, (x1 - 1) // 256
    ty0, ty1 = y0 // 256, (y1 - 1) // 256
    mos = np.full(((ty1 - ty0 + 1) * 256, (tx1 - tx0 + 1) * 256), np.nan, dtype=np.float32)
    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            t = fetch_dem_elev_tile(lyr, z, tx, ty)
            if t is None:
                return None
            mos[(ty - ty0) * 256 : (ty - ty0 + 1) * 256, (tx - tx0) * 256 : (tx - tx0 + 1) * 256] = t
    ly0, lx0 = y0 - ty0 * 256, x0 - tx0 * 256
    return mos[ly0 : ly0 + px, lx0 : lx0 + px].copy()


def build_lidar_rrim_224(lat: float, lon: float, span_m: float = 300.0) -> tuple[np.ndarray, str]:
    """Render true 224x224 Chiba Red Relief Image Map (`赤色立体地図`) from 1m Airborne LiDAR (`dem1a_png@z17`)."""
    raw = crop_dem_elev("dem1a_png", 17, lat, lon, span_m)
    src_lbl = "4. 1m Bare-Earth LiDAR Red Relief (赤色立体地図)"
    if raw is None or np.isfinite(raw).mean() < 0.65:
        raw = crop_dem_elev("dem5a_png", 15, lat, lon, span_m)
        src_lbl = "4. 5m Bare-Earth LiDAR Red Relief (赤色立体地図)"
    if raw is None or np.isfinite(raw).mean() < 0.50:
        raw = crop_dem_elev("dem_png", 14, lat, lon, span_m)
        src_lbl = "4. GSI DEM Red Relief (赤色立体地図)"
    if raw is None or not np.isfinite(raw).any():
        return np.full((224, 224, 3), 235, dtype=np.uint8), src_lbl

    nan_mask = ~np.isfinite(raw)
    if nan_mask.any():
        idx = distance_transform_edt(nan_mask, return_distances=False, return_indices=True)
        filled = raw[tuple(idx)] - nan_mask.astype(np.float32) * 0.45
    else:
        filled = raw

    out_size = 224
    pad = 16
    n_tot = out_size + 2 * pad
    elev = zoom(filled, n_tot / filled.shape[0], order=1).astype(np.float32)
    water = zoom(nan_mask.astype(np.float32), n_tot / filled.shape[0], order=0) > 0.5
    cell_m = span_m / out_size
    gy, gx = np.gradient(elev, cell_m, cell_m)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))

    dirs = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    pos_open = np.zeros((out_size, out_size), dtype=np.float32)
    neg_open = np.zeros((out_size, out_size), dtype=np.float32)
    c_elev = elev[pad : pad + out_size, pad : pad + out_size]
    for dy, dx in dirs:
        max_up = np.full((out_size, out_size), -1e9, dtype=np.float32)
        max_dn = np.full((out_size, out_size), -1e9, dtype=np.float32)
        step_d = math.hypot(dy, dx) * cell_m
        for r in (3, 7, 13):
            sh = elev[pad + dy * r : pad + dy * r + out_size, pad + dx * r : pad + dx * r + out_size]
            dz = sh - c_elev
            max_up = np.maximum(max_up, np.arctan2(dz, r * step_d))
            max_dn = np.maximum(max_dn, np.arctan2(-dz, r * step_d))
        pos_open += math.pi / 2.0 - max_up
        neg_open += math.pi / 2.0 - max_dn
    diff_open = (pos_open - neg_open) / 8.0

    gx_c = gx[pad : pad + out_size, pad : pad + out_size]
    gy_c = gy[pad : pad + out_size, pad : pad + out_size]
    sl_c = slope_deg[pad : pad + out_size, pad : pad + out_size]
    hs = np.clip(
        0.65 * ((-gx_c * 0.7 - gy_c * 0.7 + 1.0) / np.sqrt(gx_c * gx_c + gy_c * gy_c + 1.0))
        + 0.35 * ((gx_c * 0.7 - gy_c * 0.7 + 1.0) / np.sqrt(gx_c * gx_c + gy_c * gy_c + 1.0)),
        0.0,
        1.0,
    )
    val = 0.54 + 0.39 * np.tanh(1.85 * diff_open + 0.35 * (hs - 0.55))
    sat = np.clip((sl_c - 2.5) / 36.0, 0.0, 0.90) ** 0.82
    rgb = (np.stack([val, val * (1.0 - 0.78 * sat), val * (1.0 - 0.88 * sat)], axis=-1) * 255.0).clip(0, 255).astype(np.uint8)
    w_c = water[pad : pad + out_size, pad : pad + out_size]
    if w_c.any():
        rgb[w_c] = (176, 206, 224)
    return rgb, src_lbl


REGION_LABELS = {
    "fukuoka": ("Fukuoka / Hakata", "Fukuoka"),
    "saga": ("Saga / Hizen", "Saga"),
    "nagasaki": ("Nagasaki", "Nagasaki"),
    "yamaguchi": ("Yamaguchi / Suo", "Yamaguchi"),
    "kumamoto": ("Kumamoto / Higo", "Kumamoto"),
    "kagoshima": ("Kagoshima / Satsuma", "Kagoshima"),
    "miyazaki": ("Miyazaki / Hyuga", "Miyazaki"),
    "oita": ("Oita / Bungo", "Oita"),
    "matsuyama": ("Ehime / Iyo", "Ehime"),
    "takamatsu": ("Kagawa / Sanuki", "Kagawa"),
    "tokushima": ("Tokushima / Awa", "Tokushima"),
    "kochi": ("Kochi / Tosa", "Kochi"),
    "hiroshima": ("Hiroshima / Aki", "Hiroshima"),
    "okayama": ("Okayama / Kibi", "Okayama"),
    "keihansin": ("Kinai (Osaka/Kyoto/Nara/Hyogo)", "Kinai"),
    "omi": ("Omi (Shiga)", "Shiga"),
    "chukyo": ("Owari / Mino (Aichi/Gifu)", "Chukyo"),
    "hamamatsu": ("Shizuoka / Totomi", "Shizuoka"),
    "shizuoka": ("Shizuoka / Suruga", "Suruga"),
    "kanazawa": ("Kanazawa / Kaga", "Kanazawa"),
    "toyama": ("Toyama / Etchu", "Toyama"),
    "fukui": ("Fukui / Echizen", "Fukui"),
    "nagano": ("Nagano / Shinano", "Nagano"),
    "kofu": ("Kofu / Kai", "Yamanashi"),
    "kanto": ("Kanto Plain", "Kanto"),
    "tokyo50": ("Tokyo / Musashi", "Tokyo"),
    "sendai": ("Sendai / Miyagi", "Sendai"),
    "tohoku_pacific_coast": ("Tohoku Coast", "Tohoku"),
    "morioka": ("Iwate / Morioka", "Iwate"),
    "aomori": ("Aomori / Tsugaru", "Aomori"),
    "sapporo": ("Sapporo (Hokkaido)", "Sapporo"),
}


def render_one_candidate(args: tuple[int, dict, Path, Path]) -> dict:
    idx, raw, pub_crops, dist_crops = args
    code = f"C{701 + idx:03d}"
    kind = raw["target_kind"]
    fn = raw["fn"]
    ep = raw["ep"]
    z_hist = int(raw.get("z", 16))
    lat = float(raw["lat"])
    lon = float(raw["lon"])
    yrs = raw.get("yrs", "Pre-War")
    span_m = float(raw.get("span_m", 320.0 if kind == "castle" else (272.0 if kind == "mound" else 280.0)))

    def kj_url(z: int, x: int, y: int) -> str:
        return f"https://ktgis.net/kjmapw/kjtilemap/{fn}/{ep}/{z}/{x}/{(1 << z) - y - 1}.png"

    if kind == "bun":
        patch56 = crop_xyz_centered(kj_url, lat, lon, z=z_hist, size=56)
        glyph_img = draw_ticks(np.repeat(np.repeat(patch56, 4, axis=0), 4, axis=1))
        ctx_raw = crop_xyz_centered(kj_url, lat, lon, z=z_hist, size=224 if z_hist == 16 else 140)
        if ctx_raw.shape[0] != 224:
            ctx_raw = zoom(ctx_raw, (224.0 / ctx_raw.shape[0], 224.0 / ctx_raw.shape[1], 1.0), order=1).astype(np.uint8)
        ctx_img = draw_ring(ctx_raw, r=24)
    else:
        patch112 = crop_xyz_centered(kj_url, lat, lon, z=z_hist, size=112)
        glyph_img = draw_ticks(np.repeat(np.repeat(patch112, 2, axis=0), 2, axis=1))
        ctx_raw = crop_xyz_centered(kj_url, lat, lon, z=z_hist, size=224 if z_hist == 16 else 140)
        if ctx_raw.shape[0] != 224:
            ctx_raw = zoom(ctx_raw, (224.0 / ctx_raw.shape[0], 224.0 / ctx_raw.shape[1], 1.0), order=1).astype(np.uint8)
        ctx_img = draw_ring(ctx_raw, r=28)

    mod_img = draw_ring(
        crop_xyz_centered(lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/std/{z}/{x}/{y}.png", lat, lon, z=16, size=224),
        r=24,
    )
    rrim_raw, rel_lbl = build_lidar_rrim_224(lat, lon, span_m=span_m)
    rel_img = draw_ring(rrim_raw, r=30 if kind in ("castle", "mound") else 24, color=(30, 115, 250))
    ort_img = draw_ring(
        crop_xyz_centered(lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg", lat, lon, z=16, size=224),
        r=24,
    )

    g_name = f"{code}_glyph.png"
    c_name = f"{code}_ctx.jpg"
    m_name = f"{code}_mod.jpg"
    r_name = f"{code}_rel.jpg"
    o_name = f"{code}_ort.jpg"

    save_png(glyph_img, pub_crops / g_name)
    save_jpg(ctx_img, pub_crops / c_name)
    save_jpg(mod_img, pub_crops / m_name)
    save_jpg(rel_img, pub_crops / r_name, quality=92)
    save_jpg(ort_img, pub_crops / o_name)

    for nm in (g_name, c_name, m_name, r_name, o_name):
        shutil.copy2(pub_crops / nm, dist_crops / nm)

    reg_lbl, reg_short = REGION_LABELS.get(fn, (fn.replace("_", " ").title(), fn.split("_")[0].title()))
    if raw.get("tag"):
        reg_lbl = raw["tag"].replace("-", " ")

    sc_raw = float(raw.get("score") if raw.get("score") is not None else 0.85)
    ncc_raw = float(raw.get("ncc") if raw.get("ncc") is not None else 0.0)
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
        "score": round(sc_raw if math.isfinite(sc_raw) else 0.85, 3),
        "ncc": round(ncc_raw if math.isfinite(ncc_raw) else 0.0, 3),
        "bucket_note": raw.get("bucket_note", ""),
        "relief_label": rel_lbl,
        "glyph_url": f"/r5_crops/{g_name}",
        "ctx_url": f"/r5_crops/{c_name}",
        "mod_url": f"/r5_crops/{m_name}",
        "rel_url": f"/r5_crops/{r_name}",
        "ort_url": f"/r5_crops/{o_name}",
    }


def main() -> None:
    ds = json.loads((SHRINES_DIR / "confirmed_human_dataset.json").read_text())
    r4_cands = json.loads((DIST_DIR / "data" / "symbol_r4_candidates.json").read_text())["candidates"]
    ck_pool = json.loads((TMP_DIR / "r5_ck_candidates_pool.json").read_text())
    ex_pool = json.loads((TMP_DIR / "r5_extra_pool.json").read_text())
    top_1m = json.loads((TMP_DIR / "r5_topup_1m_pool.json").read_text())
    top_k_1m = json.loads((TMP_DIR / "r5_topup_kofun_1m.json").read_text())
    sch_pool = json.loads((TMP_DIR / "r5_schools_pool.json").read_text())

    used_coords = [
        (float(r["lat"]), float(r["lon"]))
        for r in ds["confirmed_sites"] + ds["rejected_sites"] + ds["unsure_sites"]
    ] + [(float(c["lat"]), float(c["lon"])) for c in r4_cands]

    def dedup_add(dest: list[dict], items: list[dict], max_n: int, min_dist_m: float = 230.0) -> None:
        for it in items:
            if len(dest) >= max_n:
                break
            la, lo = float(it["lat"]), float(it["lon"])
            if any(math.hypot((la - ula) * 111000.0, (lo - ulo) * 91000.0) < min_dist_m for ula, ulo in used_coords):
                continue
            dest.append(it)
            used_coords.append((la, lo))

    # 1. Visually audited PASS 1m-LiDAR Abandoned Castles (~42)
    c_pass_0 = [
        ck_pool["castles"][i]
        for i in [0, 1, 2, 5, 7, 9, 13, 14, 15, 16, 17, 18, 19, 21, 23, 25, 27, 28, 29, 30, 31, 34, 35, 37, 38, 39, 45, 46, 47, 48, 49, 50, 53]
        if ck_pool["castles"][i].get("lidar_src") == "1m LiDAR"
    ]
    c_pass_1 = [top_1m["castles"][i] for i in [2, 3, 4, 7, 13, 17, 21, 22, 23]]
    castles_sel: list[dict] = []
    dedup_add(castles_sel, c_pass_0 + c_pass_1, max_n=45)

    # 2. Visually audited UNANIMOUS PASS 1m-LiDAR Burial Mounds / Kofun (~40)
    k_pass_top = [
        top_k_1m[i]
        for i in [1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 13, 16, 17, 20, 21, 22, 25, 26, 28, 30, 32, 33, 35, 38, 41, 43]
    ]
    k_pass_ex = [
        ex_pool["extra_mounds"][i]
        for i in [1, 3, 5, 10, 12, 13, 16, 17, 18, 22, 26, 29, 37, 2, 6, 8, 23, 27]
        if ex_pool["extra_mounds"][i].get("lidar_src") == "1m LiDAR"
    ]
    k_pass_0 = [ck_pool["mounds"][i] for i in [4, 5] if ck_pool["mounds"][i].get("lidar_src") == "1m LiDAR"]
    mounds_sel: list[dict] = []
    dedup_add(mounds_sel, k_pass_top + k_pass_ex + k_pass_0, max_n=41)

    # 3. Visually audited PASS Pre-War `文` Schools (~32, balanced across regions)
    s_pass_0 = [sch_pool[i] for i in range(len(sch_pool))]
    s_pass_ex = [
        ex_pool["extra_schools"][i]
        for i in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 26, 27, 28, 33, 34, 35, 38, 39, 40, 42, 46]
    ]
    schools_raw: list[dict] = []
    reg_cnt: Counter[str] = Counter()
    for s in s_pass_0 + s_pass_ex:
        if len(schools_raw) >= 32:
            break
        if reg_cnt[s["fn"]] >= 7:
            continue
        la, lo = float(s["lat"]), float(s["lon"])
        if any(math.hypot((la - ula) * 111000.0, (lo - ulo) * 91000.0) < 230.0 for ula, ulo in used_coords):
            continue
        s_copy = dict(s)
        s_copy["target_kind"] = "bun"
        schools_raw.append(s_copy)
        used_coords.append((la, lo))
        reg_cnt[s["fn"]] += 1

    all_raw = castles_sel + mounds_sel + schools_raw

    pub_crops = PUBLIC_DIR / "r5_crops"
    dist_crops = DIST_DIR / "r5_crops"
    pub_crops.mkdir(parents=True, exist_ok=True)
    dist_crops.mkdir(parents=True, exist_ok=True)

    print(
        f"Rendering 5-panel crops for {len(all_raw)} Round-5 Class-Balancing candidates "
        f"({len(castles_sel)} ⛫ castles, {len(mounds_sel)} ∴ burial mounds, {len(schools_raw)} 文 schools)...",
        flush=True,
    )
    tasks = [(i, r, pub_crops, dist_crops) for i, r in enumerate(all_raw)]
    with ThreadPoolExecutor(max_workers=24) as ex:
        candidates = list(ex.map(render_one_candidate, tasks))

    payload = {
        "schema": "palimpsest_symbol_r5_candidates_v1",
        "total_candidates": len(candidates),
        "counts_by_kind": {
            "castle": len(castles_sel),
            "mound": len(mounds_sel),
            "bun": len(schools_raw),
        },
        "candidates": candidates,
    }
    raw_json = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    for dst in (
        COLAB_OUT / "symbol_r5_candidates.json",
        PUBLIC_DIR / "data" / "symbol_r5_candidates.json",
        DIST_DIR / "data" / "symbol_r5_candidates.json",
    ):
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(raw_json)
    print(
        f"Done! Wrote {len(candidates)} Round-5 candidates (`C701`..`C{700 + len(candidates):03d}`) and 5x crops.",
        flush=True,
    )


if __name__ == "__main__":
    main()
