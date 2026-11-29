"""Curate R6 Augmented Training Bank (`r6_augmented_training_bank.json`) locally at zero GPU cost.

Keeps `confirmed_human_dataset.json` 100% pure human votes while building an auxiliary bank of:
  1. All 40 `visual-inspector`-diagnosed wide-area hard negatives from the `100 km²` R5 sweep
     (`夂`-radical kanji `久/努/各` & road X-crossings vs `⚒`, Makinohara upland tea plateaus vs `⛫`,
     attached natural ridge noses & highway/golf cut hillocks vs `∴`, tea-stipple/contour clutter vs `⛩/文`).
  2. Candidate Sengoku `山城` (`castle_ruin`, `⛫`) exemplars from `wikidata_jp_heritage.json` inside `z=16`
     `kjmapw` regions with strict `1 m` `dem1a_png@z17` Bare-Earth LiDAR (`>= 95%` completeness), snapped
     within `+-75 m` to the exact fortified `本丸`/`主郭` bailey terrace, excluding all extant concrete tourist
     tenshu and all sites within `250 m` of existing `confirmed_human_dataset.json` entries.

Renders 4-panel Chiba Red-Relief contact sheets to `/tmp/opencode/r6_castle_qa/` so `visual-inspector`
can enforce a strict binary PASS/FAIL gate BEFORE any `山城` exemplar enters `r6_augmented_training_bank.json`.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import urllib.error
import urllib.request
import warnings

import numpy as np
from rasterio.io import MemoryFile
from scipy.ndimage import distance_transform_edt, gaussian_filter, maximum_filter, uniform_filter, zoom

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
SHRINES_DIR = REPO_ROOT / "experiments" / "shrines"
TMP_DIR = Path("/private/var/folders/z5/6rm_mqdx6nz17tgp5kwpksb80000gn/T/opencode")
CACHE_DIR = TMP_DIR / "r6_local_tile_cache"
QA_DIR = TMP_DIR / "r6_castle_qa"

# Exclude modern concrete/reconstructed tourist tenshu & urban palace parks
TOURIST_TENSHU_KEYWORDS = (
    "大阪城", "大坂城", "名古屋城", "姫路城", "浜松城", "掛川城", "小田原城", "岐阜城", "犬山城", "岡崎城",
    "彦根城", "松本城", "熊本城", "福岡城", "広島城", "岡山城", "和歌山城", "松山城", "高知城", "丸亀城",
    "高松城", "徳島城", "福山城", "小倉城", "島原城", "佐賀城", "鹿児島城", "鶴ヶ城", "会津若松城", "仙台城",
    "山形城", "久保田城", "盛岡城", "弘前城", "金沢城", "富山城", "福井城", "丸岡城", "大垣城", "清洲城",
    "墨俣城", "熱海城", "千葉城", "忍城", "川越城", "江戸城", "皇居", "二条城", "伏見城", "岸和田城",
    "尼崎城", "洲本城", "明石城", "赤穂城", "津山城", "備中松山城", "松江城", "鳥取城", "今治城", "大洲城",
    "宇和島城", "中津城", "大分城", "府内城", "唐津城", "平戸城", "首里城", "五稜郭", "松前城", "駿府城",
    "吉田城", "長浜城", "大和郡山城", "伊賀上野城", "津城", "松阪城", "亀山城", "白石城", "上山城",
    "御殿", "陣屋", "台場", "奉行所",
)


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def fetch_cached(url: str, timeout: float = 5.5) -> bytes | None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha1(url.encode("utf-8")).hexdigest()
    p = CACHE_DIR / f"{h}.bin"
    m = CACHE_DIR / f"{h}.404"
    if p.exists():
        return p.read_bytes()
    if m.exists():
        return None
    req = urllib.request.Request(url, headers={"User-Agent": "PalimpsestR6/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            if r.status == 200:
                b = r.read()
                if len(b) >= 64:
                    p.write_bytes(b)
                    return b
    except urllib.error.HTTPError as e:
        if e.code == 404:
            m.write_bytes(b"")
    except Exception:
        pass
    return None


def decode_rgb(raw: bytes | None, fallback: int = 242) -> tuple[np.ndarray, bool]:
    if raw and len(raw) >= 64:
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
                                return lut[arr[0]], True
                        except Exception:
                            pass
                        arr = np.repeat(arr, 3, axis=0)
                    elif arr.shape[0] == 2:
                        arr = np.repeat(arr[:1], 3, axis=0)
                    rgb = np.transpose(arr[:3], (1, 2, 0)).astype(np.uint8)
                    if rgb.shape == (256, 256, 3):
                        return rgb, True
        except Exception:
            pass
    return np.full((256, 256, 3), fallback, dtype=np.uint8), False


def fetch_dem1a_tile(tx: int, ty: int, z: int = 17) -> np.ndarray | None:
    raw = fetch_cached(f"https://cyberjapandata.gsi.go.jp/xyz/dem1a_png/{z}/{tx}/{ty}.png")
    rgb, ok = decode_rgb(raw)
    if not ok:
        return None
    r, g, b = rgb[:, :, 0].astype(np.int64), rgb[:, :, 1].astype(np.int64), rgb[:, :, 2].astype(np.int64)
    val = (r << 16) + (g << 8) + b
    return np.where(val == (1 << 23), np.nan, np.where(val < (1 << 23), val * 0.01, (val - (1 << 24)) * 0.01)).astype(np.float32)


def crop_dem1a(lat: float, lon: float, span_m: float = 340.0) -> tuple[np.ndarray | None, float]:
    z = 17
    lr = math.radians(lat)
    n = float(1 << z)
    mpp = 156543.03 * math.cos(lr) / n
    px = max(64, int(round(span_m / mpp)))
    px += px % 2
    gx = int(round((lon + 180.0) / 360.0 * n * 256.0))
    gy = int(round((1.0 - math.log(math.tan(lr) + 1.0 / math.cos(lr)) / math.pi) / 2.0 * n * 256.0))
    half = px // 2
    x0, x1 = gx - half, gx + half
    y0, y1 = gy - half, gy + half
    tx0, tx1 = x0 // 256, (x1 - 1) // 256
    ty0, ty1 = y0 // 256, (y1 - 1) // 256
    mos = np.full(((ty1 - ty0 + 1) * 256, (tx1 - tx0 + 1) * 256), np.nan, dtype=np.float32)
    any_ok = False
    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            t = fetch_dem1a_tile(tx, ty, z)
            if t is not None:
                any_ok = True
                mos[(ty - ty0) * 256 : (ty - ty0 + 1) * 256, (tx - tx0) * 256 : (tx - tx0 + 1) * 256] = t
    if not any_ok:
        return None, mpp
    sub = mos[y0 - ty0 * 256 : y0 - ty0 * 256 + px, x0 - tx0 * 256 : x0 - tx0 * 256 + px].copy()
    return sub, mpp


def crop_xyz(url_fn, lat: float, lon: float, z: int = 16, size: int = 224) -> np.ndarray:
    n = float(1 << z)
    lr = math.radians(lat)
    gx = int(round((lon + 180.0) / 360.0 * n * 256.0))
    gy = int(round((1.0 - math.log(math.tan(lr) + 1.0 / math.cos(lr)) / math.pi) / 2.0 * n * 256.0))
    half = size // 2
    x0, x1 = gx - half, gx + half
    y0, y1 = gy - half, gy + half
    tx0, tx1 = x0 // 256, (x1 - 1) // 256
    ty0, ty1 = y0 // 256, (y1 - 1) // 256
    mos = np.full(((ty1 - ty0 + 1) * 256, (tx1 - tx0 + 1) * 256, 3), 242, dtype=np.uint8)
    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            rgb, _ = decode_rgb(fetch_cached(url_fn(z, tx, ty)))
            mos[(ty - ty0) * 256 : (ty - ty0 + 1) * 256, (tx - tx0) * 256 : (tx - tx0 + 1) * 256] = rgb
    return mos[y0 - ty0 * 256 : y0 - ty0 * 256 + size, x0 - tx0 * 256 : x0 - tx0 * 256 + size].copy()


def render_chiba_rrim(dem_raw: np.ndarray, out_size: int = 224, span_m: float = 300.0) -> np.ndarray:
    valid = np.isfinite(dem_raw)
    water = ~valid
    base_med = float(np.nanmedian(dem_raw))
    _, idx = distance_transform_edt(water, return_indices=True)
    filled = dem_raw.copy()
    filled[water] = dem_raw[idx[0][water], idx[1][water]] - 0.45
    elev = zoom(filled, out_size / float(dem_raw.shape[0]), order=1).astype(np.float32)
    wmask = zoom(water.astype(np.float32), out_size / float(dem_raw.shape[0]), order=0) > 0.5
    cell_m = span_m / float(out_size)
    gy, gx = np.gradient(gaussian_filter(elev, 0.65), cell_m, cell_m)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    dirs = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    radii_px = [max(1, int(round(rm / cell_m))) for rm in (3.0, 7.0, 15.0, 30.0)]
    pos_open = np.zeros_like(elev)
    neg_open = np.zeros_like(elev)
    for dy, dx in dirs:
        max_up = np.full_like(elev, -1e9)
        max_dn = np.full_like(elev, -1e9)
        for rpx in radii_px:
            dist_m = math.hypot(dy * rpx, dx * rpx) * cell_m
            sh = np.roll(np.roll(elev, -dy * rpx, axis=0), -dx * rpx, axis=1)
            dz = sh - elev
            max_up = np.maximum(max_up, dz / dist_m)
            max_dn = np.maximum(max_dn, (-dz) / dist_m)
        pos_open += (np.pi / 2.0 - np.arctan(max_up)) / 8.0
        neg_open += (np.pi / 2.0 - np.arctan(max_dn)) / 8.0
    ridge_idx = (pos_open - neg_open) / (np.pi / 2.0)
    val_v = np.clip(0.80 + 1.45 * ridge_idx - 0.24 * np.clip(slope_deg / 42.0, 0.0, 1.0), 0.18, 1.0)
    sat_s = np.clip(np.power(np.clip(slope_deg / 36.0, 0.0, 1.0), 0.78) * 0.94, 0.0, 0.96)
    rr = np.clip(val_v * 255.0, 0, 255)
    gg = np.clip(val_v * (1.0 - 0.85 * sat_s) * 246.0, 0, 255)
    bb = np.clip(val_v * (1.0 - 0.94 * sat_s) * 234.0, 0, 255)
    rgb = np.stack([rr, gg, bb], axis=-1).astype(np.uint8)
    if wmask.any():
        rgb[wmask] = np.array([176, 206, 224], dtype=np.uint8)
    return rgb


def save_png(rgb: np.ndarray, path: Path) -> None:
    h, w, _ = rgb.shape
    chw = np.transpose(rgb, (2, 0, 1)).astype(np.uint8)
    with MemoryFile() as mf:
        with mf.open(driver="PNG", height=h, width=w, count=3, dtype="uint8") as ds:
            ds.write(chw)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(mf.read())


def draw_box(img: np.ndarray, half: int = 18) -> np.ndarray:
    out = img.copy()
    c = out.shape[0] // 2
    col = np.array([244, 63, 94], dtype=np.uint8)
    out[c - half : c - half + 2, c - half : c + half] = col
    out[c + half - 2 : c + half, c - half : c + half] = col
    out[c - half : c + half, c - half : c - half + 2] = col
    out[c - half : c + half, c + half - 2 : c + half] = col
    return out


def main() -> None:
    ds = json.loads((SHRINES_DIR / "confirmed_human_dataset.json").read_text())
    existing_pts = [(float(r["lat"]), float(r["lon"])) for r in ds["confirmed_sites"] + ds["rejected_sites"]]

    # 1. Collect the 40 QA-rejected wide-area MM5 detections from our 100 km² sweep
    mm5_obj = json.loads((SHRINES_DIR / "colab_outputs" / "multimodal_r5_100km2_discoveries.json").read_text())
    hard_negs = []
    for d in mm5_obj["discoveries"]:
        if d.get("visual_qa_status") != "FAIL":
            continue
        ep = d["primary_epoch"].split(":")[-1]
        if ep == "dem1a_z17":
            ep = "00"
        hard_negs.append(
            {
                "id": f"R6-HN-{d['discovery_id']}",
                "code": d["discovery_id"],
                "round": "R6_wide_area_hn",
                "is_positive": False,
                "human_vote": "N",
                "confirmed_class": "negative",
                "confirmed_label": "Hard Negative (100km2 QA)",
                "false_positive_class": d["predicted_class"],
                "qa_note": d.get("visual_qa_note", ""),
                "region_folder": "hamamatsu",
                "epoch": ep,
                "lat": float(d["lat"]),
                "lon": float(d["lon"]),
            }
        )
    print(f"Packaged {len(hard_negs)} wide-area MM5 hard negatives.")

    # 2. Screen Wikidata castles inside z=16 kjmapw sheets for crisp 1m Bare-Earth LiDAR Sengoku 山城 earthworks!
    kj = json.loads((TMP_DIR / "kjmap_index.json").read_text())
    wk = json.loads((TMP_DIR / "wikidata_jp_heritage.json").read_text())

    # Build sheet lookup for z=16 pre-war regions
    sheet_index = []
    for rf, eps in kj.items():
        for e in eps:
            if e.get("z") == 16 and e.get("ep") in ("00", "01", "2man"):
                for sh in e["sheets"]:
                    sheet_index.append((rf, e["ep"], sh[1], sh[2], sh[3], sh[4]))

    def match_kj_region(lat: float, lon: float) -> tuple[str, str] | None:
        # Prefer ep='00' (Taisho 1:25,000), then '01', then '2man'
        hits = [(rf, ep) for rf, ep, la0, la1, lo0, lo1 in sheet_index if la0 <= lat <= la1 and lo0 <= lon <= lo1]
        if not hits:
            return None
        for pref in ("00", "01", "2man"):
            for rf, ep in hits:
                if ep == pref:
                    return rf, ep
        return hits[0]

    raw_castles = []
    for c in wk.get("castles", []):
        nm = c.get("name", "")
        if any(kw in nm for kw in TOURIST_TENSHU_KEYWORDS):
            continue
        la, lo = float(c["lat"]), float(c["lon"])
        if any(haversine_m(la, lo, ela, elo) <= 260.0 for ela, elo in existing_pts):
            continue
        m_rf = match_kj_region(la, lo)
        if m_rf is None:
            continue
        raw_castles.append((nm, la, lo, m_rf[0], m_rf[1], c.get("qid", "")))

    print(f"Screening {len(raw_castles)} Wikidata castles inside z=16 kjmapw regions on strict 1m dem1a@z17...")

    def evaluate_castle(item):
        nm, la, lo, rf, ep, qid = item
        dem_420, mpp = crop_dem1a(la, lo, span_m=420.0)
        if dem_420 is None:
            return None
        cov = float(np.isfinite(dem_420).mean())
        if cov < 0.96:
            return None
        # Snap within +-72 m of Wikidata coordinate to the crispest fortified 主郭/本丸 bailey terrace!
        valid = np.isfinite(dem_420)
        filled = np.where(valid, dem_420, np.nanmedian(dem_420)).astype(np.float32)
        gy, gx = np.gradient(gaussian_filter(filled, 1.2), mpp, mpp)
        slope = np.degrees(np.arctan(np.hypot(gx, gy)))
        pad_sl = uniform_filter(slope, size=max(5, int(round(18.0 / mpp))))
        scarp_ring = maximum_filter(slope, size=max(15, int(round(52.0 / mpp))))
        z_loc = uniform_filter(filled, size=max(5, int(round(16.0 / mpp))))
        z_bg = uniform_filter(filled, size=max(45, int(round(135.0 / mpp))))
        prom = z_loc - z_bg

        h, w = filled.shape
        cy, cx = h // 2, w // 2
        yy, xx = np.ogrid[:h, :w]
        dist_m = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2) * mpp
        # Require genuine mountain/hilltop prominence >= 12 m, flat bailey pad <= 12.5 deg, steep kirigishi >= 31 deg!
        bailey_map = (
            (dist_m <= 72.0)
            & (prom >= 12.0)
            & (pad_sl <= 12.5)
            & (scarp_ring >= 31.0)
        )
        if not bailey_map.any():
            return None
        score_map = np.where(bailey_map, 0.55 * prom + 0.50 * (scarp_ring - pad_sl) - 0.08 * dist_m, -1e9)
        by, bx = np.unravel_index(int(np.argmax(score_map)), score_map.shape)
        best_sc = float(score_map[by, bx])

        # Convert pixel offset (by - cy, bx - cx) back to WGS84
        d_north_m = -(by - cy) * mpp
        d_east_m = (bx - cx) * mpp
        snap_lat = la + d_north_m / 111320.0
        snap_lon = lo + d_east_m / (111320.0 * math.cos(math.radians(la)))

        # Check modern GSI std z=16 at snapped Honmaru to reject dense urban roofs/quarries/golf
        std_rgb = crop_xyz(lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/std/{z}/{x}/{y}.png", snap_lat, snap_lon, 16, 224)
        r_c = std_rgb[88:136, 88:136, 0].astype(int)
        g_c = std_rgb[88:136, 88:136, 1].astype(int)
        b_c = std_rgb[88:136, 88:136, 2].astype(int)
        urban_frac = float(((r_c >= 235) & (g_c >= 190) & (g_c <= 228) & (b_c >= 170) & (b_c <= 212) & ((r_c - b_c) >= 28)).mean())
        if urban_frac > 0.06:
            return None

        dem_300, _ = crop_dem1a(snap_lat, snap_lon, span_m=300.0)
        if dem_300 is None or float(np.isfinite(dem_300).mean()) < 0.96:
            return None
        rrim_rgb = render_chiba_rrim(dem_300, out_size=224, span_m=300.0)
        kj_rgb = crop_xyz(
            lambda z, x, y: f"https://ktgis.net/kjmapw/kjtilemap/{rf}/{ep}/{z}/{x}/{(1 << z) - y - 1}.png",
            snap_lat,
            snap_lon,
            16,
            224,
        )
        ort_rgb = crop_xyz(
            lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg",
            snap_lat,
            snap_lon,
            16,
            224,
        )
        return {
            "site_name": nm,
            "qid": qid,
            "region_folder": rf,
            "epoch": ep,
            "lat": round(snap_lat, 6),
            "lon": round(snap_lon, 6),
            "prom_m": round(float(prom[by, bx]), 1),
            "pad_sl_deg": round(float(pad_sl[by, bx]), 1),
            "scarp_deg": round(float(scarp_ring[by, bx]), 1),
            "stage_score": round(best_sc, 2),
            "_panels": (kj_rgb, std_rgb, rrim_rgb, ort_rgb),
        }

    candidates = []
    with ThreadPoolExecutor(max_workers=20) as ex:
        for res in ex.map(evaluate_castle, raw_castles):
            if res is not None:
                candidates.append(res)

    candidates.sort(key=lambda d: d["stage_score"], reverse=True)
    top_castles = candidates[:32]
    print(f"Found {len(candidates)} strict 1m-LiDAR mountain castles -> rendering top {len(top_castles)} for visual-inspector QA!")

    QA_DIR.mkdir(parents=True, exist_ok=True)
    # Render 2 contact sheets (16 rows each, 4 panels per row, 168x168 per panel, separated by dark borders)
    panel_s = 160
    pad = 6
    for sh_idx, chunk in enumerate([top_castles[:16], top_castles[16:32]], 1):
        if not chunk:
            continue
        H = pad + len(chunk) * (panel_s + pad)
        W = pad + 4 * (panel_s + pad)
        sheet = np.full((H, W, 3), 16, dtype=np.uint8)
        for r_i, c in enumerate(chunk):
            c["cand_id"] = f"YC-{(sh_idx - 1) * 16 + r_i + 1:02d}"
            y0 = pad + r_i * (panel_s + pad)
            for p_i, p_arr in enumerate(c["_panels"]):
                x0 = pad + p_i * (panel_s + pad)
                im_s = zoom(draw_box(p_arr, 18), (panel_s / 224.0, panel_s / 224.0, 1.0), order=1).clip(0, 255).astype(np.uint8)
                # Color-code top-left badge pixel bar by row parity so rows are unmistakable
                im_s[0:4, 0:28] = (110, 231, 183) if (r_i % 2 == 0) else (251, 191, 36)
                sheet[y0 : y0 + panel_s, x0 : x0 + panel_s] = im_s
        save_png(sheet, QA_DIR / f"yamajiro_qa_sheet_{sh_idx}.png")

    meta_out = {
        "hard_negatives": hard_negs,
        "yamajiro_candidates": [
            {k: v for k, v in c.items() if not k.startswith("_")}
            for c in top_castles
        ],
    }
    (QA_DIR / "yamajiro_candidates_staging.json").write_text(json.dumps(meta_out, ensure_ascii=False, indent=2))
    for c in top_castles:
        print(
            f"  {c['cand_id']} | {c['site_name']:14s} | {c['region_folder']:10s} ({c['epoch']}) "
            f"| ({c['lat']:.5f}, {c['lon']:.5f}) | prom={c['prom_m']}m pad={c['pad_sl_deg']}deg scarp={c['scarp_deg']}deg"
        )


if __name__ == "__main__":
    main()
