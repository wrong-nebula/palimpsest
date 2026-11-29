"""Fast local builder (<20s, zero PIL/sklearn deps — uses numpy + scipy + rasterio GDAL MemoryFile):
1. Cleans `historical_kyuhanzu_catalog.json` (removes orthogonal `+` road-crossing MANJI FPs and low-score single-epoch SCHOOL FPs flagged by visual QA, while locking all human-confirmed ground truth!).
2. Generates the 220-card Round-3 Multi-Symbol & Multi-Region Voter Deck (`V301`..`V520` -> `symbol_r3_candidates.json`) across 8 Japanese regions (`⛩` Shrine, `卍` Temple, `文` School, `⛏` Mine) with 4 crisp panels per card!
"""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import urllib.request
import warnings

import numpy as np
from rasterio.io import MemoryFile
from scipy.ndimage import gaussian_filter, maximum_filter, uniform_filter
from scipy.signal import fftconvolve

from sync_human_votes import haversine_m

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[2]
SHRINES_DIR = REPO_ROOT / "experiments" / "shrines"
COLAB_OUT = SHRINES_DIR / "colab_outputs"


def decode_img_bytes(raw: bytes) -> np.ndarray:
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


def encode_img_b64(rgb: np.ndarray, driver: str = "PNG") -> str:
    h, w, _ = rgb.shape
    chw = np.transpose(rgb, (2, 0, 1)).astype(np.uint8)
    opts = {"driver": driver, "height": h, "width": w, "count": 3, "dtype": "uint8"}
    if driver == "JPEG":
        opts["quality"] = 80
    with MemoryFile() as mf:
        with mf.open(**opts) as ds:
            ds.write(chw)
        raw = mf.read()
    mime = "image/jpeg" if driver == "JPEG" else "image/png"
    return f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")


def nearest_upscale(rgb: np.ndarray, scale: int = 3) -> np.ndarray:
    return np.repeat(np.repeat(rgb, scale, axis=0), scale, axis=1)


def draw_ticks(rgb: np.ndarray, color: tuple[int, int, int] = (235, 45, 45)) -> np.ndarray:
    out = rgb.copy()
    h, w, _ = out.shape
    cy, cx = h // 2, w // 2
    out[0:12, cx - 1 : cx + 2] = color
    out[h - 12 : h, cx - 1 : cx + 2] = color
    out[cy - 1 : cy + 2, 0:12] = color
    out[cy - 1 : cy + 2, w - 12 : w] = color
    return out


def draw_ring(rgb: np.ndarray, r: int = 22, color: tuple[int, int, int] = (235, 40, 40)) -> np.ndarray:
    out = rgb.copy()
    h, w, _ = out.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    mask = (dist >= r - 1.1) & (dist <= r + 1.1)
    out[mask] = color
    return out


def lonlat_to_tile_px(lon: float, lat: float, z: int = 16) -> tuple[int, int, float, float]:
    n = 2.0**z
    fx = (lon + 180.0) / 360.0 * n
    lat_r = math.radians(lat)
    fy = (1.0 - math.log(math.tan(lat_r) + 1.0 / math.cos(lat_r)) / math.pi) / 2.0 * n
    tx, ty = int(fx), int(fy)
    return tx, ty, (fx - tx) * 256.0, (fy - ty) * 256.0


def tile_px_to_lonlat(tx0: int, ty0: int, px: float, py: float, z: int = 16) -> tuple[float, float]:
    n = 2.0**z
    fx = tx0 + px / 256.0
    fy = ty0 + py / 256.0
    lon = fx / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * fy / n))))
    return lon, lat


def compute_black_ink(rgb: np.ndarray) -> np.ndarray:
    f = rgb.astype(np.float32) / 255.0
    lum = 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]
    mx = f.max(axis=-1)
    sat = (mx - f.min(axis=-1)) / (mx + 1e-4)
    red_excess = np.clip(f[..., 0] - 0.5 * (f[..., 1] + f[..., 2]), 0.0, 1.0)
    ink = np.clip((0.76 - lum) / 0.55, 0.0, 1.0) * np.clip(1.0 - 1.35 * sat, 0.0, 1.0) * np.clip(1.0 - 2.2 * red_excess, 0.0, 1.0)
    return ink.astype(np.float32)


def norm_patch(p: np.ndarray) -> np.ndarray:
    p = p.astype(np.float32)
    return (p - p.mean()) / (p.std() + 1e-6)


def fft_ncc_20(ink: np.ndarray, tmpl: np.ndarray) -> np.ndarray:
    t = norm_patch(tmpl)
    ps = t.shape[0]
    num = fftconvolve(ink, t[::-1, ::-1], mode="same") / float(ps * ps)
    m1 = uniform_filter(ink, size=ps, mode="nearest")
    m2 = uniform_filter(ink * ink, size=ps, mode="nearest")
    std = np.sqrt(np.maximum(m2 - m1 * m1, 0.0)) + 1e-4
    return (num / std).astype(np.float32)


_TILE_CACHE: dict[str, np.ndarray] = {}


def fetch_tile(url: str) -> np.ndarray:
    if url in _TILE_CACHE:
        return _TILE_CACHE[url]
    req = urllib.request.Request(url, headers={"User-Agent": "PalimpsestResearch/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=7) as resp:
            if resp.status == 200:
                arr = decode_img_bytes(resp.read())
                _TILE_CACHE[url] = arr
                return arr
    except Exception:
        pass
    blank = np.full((256, 256, 3), 242, dtype=np.uint8)
    _TILE_CACHE[url] = blank
    return blank


def fetch_mosaic_fast(url_fn, z: int, tx0: int, ty0: int, tx1: int, ty1: int) -> np.ndarray:
    coords = [(x, y, url_fn(z, x, y)) for y in range(ty0, ty1 + 1) for x in range(tx0, tx1 + 1)]
    with ThreadPoolExecutor(max_workers=24) as ex:
        tiles = list(ex.map(lambda c: fetch_tile(c[2]), coords))
    H = (ty1 - ty0 + 1) * 256
    W = (tx1 - tx0 + 1) * 256
    mos = np.full((H, W, 3), 242, dtype=np.uint8)
    for (x, y, _), im in zip(coords, tiles):
        r0, c0 = (y - ty0) * 256, (x - tx0) * 256
        mos[r0 : r0 + 256, c0 : c0 + 256] = im
    return mos


def crop_point_layer(url_fn, lon: float, lat: float, half_px: int = 68) -> np.ndarray:
    tx, ty, px, py = lonlat_to_tile_px(lon, lat, 16)
    canvas = np.full((768, 768, 3), 242, dtype=np.uint8)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            xx, yy = tx + dx, ty + dy
            canvas[(dy + 1) * 256 : (dy + 2) * 256, (dx + 1) * 256 : (dx + 2) * 256] = fetch_tile(url_fn(16, xx, yy))
    cx, cy = 256 + int(round(px)), 256 + int(round(py))
    return canvas[cy - half_px : cy + half_px, cx - half_px : cx + half_px].copy()


def is_road_plus_crossing(ink: np.ndarray, x: int, y: int) -> bool:
    """Detect orthogonal `+` paddy-road intersections extending straight outside the 16x16 symbol box."""
    # Real `卍` hooks bend at +/-6..8 px and do NOT continue straight to +/-14..20 px on all 4 arms!
    n_arm = float(ink[y - 20 : y - 11, x - 2 : x + 2].mean())
    s_arm = float(ink[y + 11 : y + 20, x - 2 : x + 2].mean())
    w_arm = float(ink[y - 2 : y + 2, x - 20 : x - 11].mean())
    e_arm = float(ink[y - 2 : y + 2, x + 11 : x + 20].mean())
    active_outer_arms = sum(1 for a in (n_arm, s_arm, w_arm, e_arm) if a > 0.22)
    return active_outer_arms >= 3


def passes_torii_gate(ink: np.ndarray, x: int, y: int) -> bool:
    top_bar = float(ink[y - 7 : y - 2, x - 6 : x + 6].max(axis=0).mean())
    lp = float(ink[y - 2 : y + 7, x - 6 : x - 2].max(axis=1).mean())
    rp = float(ink[y - 2 : y + 7, x + 2 : x + 6].max(axis=1).mean())
    gap = float(ink[y + 1 : y + 7, x - 2 : x + 2].mean())
    # Veto continuous road/bridge line passing horizontally right through the doorway or extending wide
    wide_line = float(ink[y - 6 : y + 4, x - 16 : x - 9].mean()) > 0.30 and float(ink[y - 6 : y + 4, x + 9 : x + 16].mean()) > 0.30
    return top_bar >= 0.32 and lp >= 0.28 and rp >= 0.28 and gap <= 0.20 and not wide_line


def make_templates() -> dict[str, np.ndarray]:
    ps = 20
    manji = np.zeros((ps, ps), np.float32)
    manji[9:11, 4:16] = 1.0
    manji[4:16, 9:11] = 1.0
    manji[4:6, 4:10] = 1.0
    manji[14:16, 10:16] = 1.0
    manji[10:16, 4:6] = 1.0
    manji[4:10, 14:16] = 1.0
    manji = norm_patch(gaussian_filter(manji, 0.55))

    bun = np.zeros((ps, ps), np.float32)
    bun[3:5, 9:11] = 1.0
    bun[5:7, 3:17] = 1.0
    for i in range(9):
        r = 7 + i
        c1, c2 = 6 + (i * 7) // 9, 13 - (i * 7) // 9
        bun[r : r + 2, max(2, c1 - 1) : min(18, c1 + 1)] = 0.95
        bun[r : r + 2, max(2, c2 - 1) : min(18, c2 + 1)] = 0.95
    bun[10:16, 4:6] -= 0.45
    bun[10:16, 14:16] -= 0.45
    bun = norm_patch(gaussian_filter(bun, 0.55))

    mine = np.zeros((ps, ps), np.float32)
    for i in range(12):
        r = 4 + i
        c1, c2 = 4 + i, 15 - i
        mine[r : r + 2, c1 : c1 + 2] = 1.0
        mine[r : r + 2, max(2, c2 - 1) : c2 + 1] = 1.0
    mine[4:8, 3:6] = 1.05
    mine[3:6, 5:8] = 0.95
    mine[4:8, 14:17] = 1.05
    mine[3:6, 12:15] = 0.95
    mine[5:8, 8:12] -= 0.65
    mine = norm_patch(gaussian_filter(mine, 0.6))
    return {"manji": manji, "manji_mir": manji[:, ::-1], "bun": bun, "mine": mine}


def main() -> None:
    # 1. Load human-confirmed stamps from R1 + R2
    r1_hv = json.loads((SHRINES_DIR / "torii_100_human_votes.json").read_text())
    r1_map = {v["code"]: v["vote"] for v in r1_hv["votes"]}
    r1_cands = json.loads((COLAB_OUT / "torii_100_candidates.json").read_text())["candidates"]

    r2_hv = json.loads((SHRINES_DIR / "symbol_r2_human_votes.json").read_text())
    r2_map = {v["code"]: v["vote"] for v in r2_hv["votes"]}
    r2_cands = json.loads((COLAB_OUT / "symbol_r2_candidates.json").read_text())["candidates"]

    voted_ll = [(float(c["lat"]), float(c["lon"])) for c in r1_cands] + [(float(c["lat"]), float(c["lon"])) for c in r2_cands]

    pos_T, pos_M, pos_B, neg_all = [], [], [], []
    for c in r1_cands:
        v = r1_map.get(c["code"])
        if v not in ("Y", "N"):
            continue
        im = decode_img_bytes(base64.b64decode(c["ctx_b64"].split(",", 1)[1]))
        ink = compute_black_ink(im)
        ch, cw = ink.shape[0] // 2, ink.shape[1] // 2
        p = norm_patch(ink[ch - 10 : ch + 10, cw - 10 : cw + 10])
        (pos_T if v == "Y" else neg_all).append(p)

    for c in r2_cands:
        v = r2_map.get(c["code"])
        if v not in ("T", "M", "B", "N"):
            continue
        im = decode_img_bytes(base64.b64decode(c["ctx_b64"].split(",", 1)[1]))
        ink = compute_black_ink(im)
        ch, cw = ink.shape[0] // 2, ink.shape[1] // 2
        p = norm_patch(ink[ch - 10 : ch + 10, cw - 10 : cw + 10])
        if v == "T":
            pos_T.append(p)
        elif v == "M":
            pos_M.append(p)
        elif v == "B":
            pos_B.append(p)
        else:
            neg_all.append(p)

    neg_bank = np.asarray(neg_all, np.float32)
    emp_T = norm_patch(np.mean(pos_T, axis=0) - 0.55 * norm_patch(np.mean(neg_bank, axis=0)))
    emp_M = norm_patch(np.mean(pos_M, axis=0) - 0.50 * norm_patch(np.mean(neg_bank, axis=0)))
    emp_B = norm_patch(np.mean(pos_B, axis=0) - 0.50 * norm_patch(np.mean(neg_bank, axis=0)))
    tmpls = make_templates()

    def bank_margin(p20: np.ndarray, pos_list: list[np.ndarray]) -> float:
        p_arr = np.asarray(pos_list, np.float32)
        sim_pos = float(np.sort((p_arr * p20[None, :, :]).mean(axis=(1, 2)))[-3:].mean())
        sim_neg = float(np.sort((neg_bank * p20[None, :, :]).mean(axis=(1, 2)))[-3:].mean())
        return sim_pos - 0.72 * sim_neg

    # 2. Clean `historical_kyuhanzu_catalog.json` (remove `+` road-crossing MANJI FPs & single-epoch low-score SCHOOL FPs!)
    cat_path = COLAB_OUT / "historical_kyuhanzu_catalog.json"
    cat_obj = json.loads(cat_path.read_text())
    cleaned_vanished = []
    shizuoka_boundary_for_r3 = []

    print(f"Auditing {len(cat_obj.get('vanished_candidates', []))} Shizuoka vanished candidates against visual-QA rules...", flush=True)
    for vc in cat_obj.get("vanished_candidates", []):
        la, lo = float(vc["lat"]), float(vc["lon"])
        ep = (vc.get("epochs_present") or ["01"])[0]
        crop = crop_point_layer(
            lambda zz, x, y, c=ep: f"https://ktgis.net/kjmapw/kjtilemap/hamamatsu/{c}/{zz}/{x}/{(1 << zz) - y - 1}.png",
            lo, la, half_px=68,
        )
        ink = compute_black_ink(crop)
        cy, cx = 68, 68

        if vc.get("human_verified"):
            cleaned_vanished.append(vc)
            continue

        # Check road `+` crossing on MANJI
        if vc.get("kind") == "temple_manji" and is_road_plus_crossing(ink, cx, cy):
            shizuoka_boundary_for_r3.append((vc, crop, ep))
            continue

        # Check low-score single-epoch SCHOOL FPs (`s < 1.15` and `< 2` epochs)
        if vc.get("kind") == "school_bun" and len(vc.get("epochs_present", [])) < 2 and float(vc.get("consensus_score", 0.0)) < 1.15:
            shizuoka_boundary_for_r3.append((vc, crop, ep))
            continue

        cleaned_vanished.append(vc)
        # Also enqueue unvoted high-confidence Shizuoka vanished candidates into R3 so user can confirm them as 100% Ground Truth!
        if all(haversine_m(la, lo, vla, vlo) > 65.0 for vla, vlo in voted_ll):
            shizuoka_boundary_for_r3.insert(0, (vc, crop, ep))

    cat_obj["vanished_candidates"] = cleaned_vanished
    raw_clean_cat = json.dumps(cat_obj, ensure_ascii=False, indent=2)
    for p in (
        COLAB_OUT / "historical_kyuhanzu_catalog.json",
        REPO_ROOT / "viewer/dist/data/historical_kyuhanzu_catalog.json",
        REPO_ROOT / "viewer/public/data/historical_kyuhanzu_catalog.json",
    ):
        p.write_text(raw_clean_cat)
    print(f"Cleaned vanished_candidates: {len(cleaned_vanished)} crisp vanished sites retained!", flush=True)

    # 3. Build 220-card Round-3 Active-Learning Deck (`V301`..`V520`) across 8 regions!
    seen_ll = list(voted_ll)
    pools = {"torii": [], "manji": [], "bun": [], "mine": []}

    def is_fresh(la: float, lo: float, d_min: float = 70.0) -> bool:
        return all(haversine_m(la, lo, sla, slo) > d_min for sla, slo in seen_ll)

    # Seed Shizuoka unvoted vanished candidates first (highest active-learning value!)
    ep_names = {"2man": "1889 Meiji 1:20k", "00": "1916 Taisho 1:50k", "01": "1938 WW2 1:50k"}
    kind_to_tk = {"shrine_torii": "torii", "temple_manji": "manji", "school_bun": "bun"}
    for vc, crop, ep in shizuoka_boundary_for_r3:
        la, lo = float(vc["lat"]), float(vc["lon"])
        if not is_fresh(la, lo):
            continue
        tk = kind_to_tk.get(vc.get("kind", ""), "manji")
        seen_ll.append((la, lo))
        glyph = draw_ticks(nearest_upscale(crop[68 - 22 : 68 + 22, 68 - 22 : 68 + 22], 3))
        ctx_im = draw_ring(crop, r=22, color=(235, 40, 40))
        pools[tk].append((
            float(vc.get("consensus_score", 0.9)) + 0.50,
            {
                "target_kind": tk,
                "region_folder": "hamamatsu",
                "region_short": "Shizuoka-100km2",
                "region_label": "Shizuoka 100km2 Vanished Audit",
                "epoch": ep,
                "epoch_label": ep_names.get(ep, ep),
                "lon": round(lo, 6),
                "lat": round(la, 6),
                "score": round(min(0.99, float(vc.get("consensus_score", 0.85)) / 1.6), 4),
                "bucket_note": "Vanished-Shizuoka(Confirm!)",
                "glyph_b64": encode_img_b64(glyph, "PNG"),
                "ctx_b64": encode_img_b64(ctx_im, "PNG"),
            },
        ))

    windows = [
        {"folder": "hamamatsu", "short": "Shizuoka-Haruno", "label": "Shizuoka Mori/Haruno Mtns", "epochs": [("00", "1916 Taisho"), ("01", "1938 WW2")], "lat_c": 34.84, "lon_c": 137.94, "ht": 2},
        {"folder": "ina", "short": "Nagano-Ina", "label": "Nagano Ina Valley & Foothills", "epochs": [("00", "1910 Meiji/Taisho"), ("01", "1930 Showa")], "lat_c": 35.67, "lon_c": 137.93, "ht": 2},
        {"folder": "omi", "short": "Shiga-Omi", "label": "Shiga Taga / Hikone Foothills", "epochs": [("2man", "1892 Meiji 1:20k"), ("01", "1932 Showa")], "lat_c": 35.24, "lon_c": 136.28, "ht": 2},
        {"folder": "omuta", "short": "Miike-Coal", "label": "Omuta / Miike Coal Basin (三池炭田)", "epochs": [("00", "1900 Meiji"), ("01", "1931 Showa")], "lat_c": 33.02, "lon_c": 130.46, "ht": 2},
        {"folder": "toyo", "short": "Besshi-Mine", "label": "Niihama / Besshi Copper Mtns (別子銅山)", "epochs": [("00", "1902 Meiji"), ("01", "1935 Showa")], "lat_c": 33.91, "lon_c": 133.29, "ht": 2},
        {"folder": "tokyo50", "short": "Hanno-Chichibu", "label": "Saitama Hanno / Koma Foothills", "epochs": [("00", "1921 Taisho"), ("01", "1944 WW2")], "lat_c": 35.88, "lon_c": 139.29, "ht": 2},
        {"folder": "keihansin", "short": "Nara-Ikoma", "label": "Nara / Ikoma Ancient Hills", "epochs": [("2man", "1889 Meiji 1:20k"), ("01", "1937 Showa")], "lat_c": 34.69, "lon_c": 135.75, "ht": 2},
    ]

    for win in windows:
        tx_c, ty_c, _, _ = lonlat_to_tile_px(win["lon_c"], win["lat_c"], 16)
        ht = win["ht"]
        tx0, tx1, ty0, ty1 = tx_c - ht, tx_c + ht, ty_c - ht, ty_c + ht
        print(f"Scanning {win['label']}...", flush=True)
        for ep, ep_lbl in win["epochs"]:
            mos = fetch_mosaic_fast(
                lambda zz, x, y, fd=win["folder"], c=ep: f"https://ktgis.net/kjmapw/kjtilemap/{fd}/{c}/{zz}/{x}/{(1 << zz) - y - 1}.png",
                16, tx0, ty0, tx1, ty1,
            )
            if float((mos > 242).mean()) > 0.90:
                continue
            ink = compute_black_ink(mos)
            H, W = ink.shape

            def pack_card(tk: str, x: int, y: int, sc: float, note: str) -> None:
                lo, la = tile_px_to_lonlat(tx0, ty0, x, y, 16)
                if not is_fresh(la, lo):
                    return
                seen_ll.append((la, lo))
                glyph = draw_ticks(nearest_upscale(mos[y - 22 : y + 22, x - 22 : x + 22], 3))
                ctx_im = draw_ring(mos[y - 68 : y + 68, x - 68 : x + 68], r=22, color=(235, 40, 40))
                pools[tk].append((
                    sc,
                    {
                        "target_kind": tk,
                        "region_folder": win["folder"],
                        "region_short": win["short"],
                        "region_label": win["label"],
                        "epoch": ep,
                        "epoch_label": ep_lbl,
                        "lon": round(lo, 6),
                        "lat": round(la, 6),
                        "score": round(float(sc), 4),
                        "bucket_note": note,
                        "glyph_b64": encode_img_b64(glyph, "PNG"),
                        "ctx_b64": encode_img_b64(ctx_im, "PNG"),
                    },
                ))

            # ⛩ TORII
            ncc_t = fft_ncc_20(ink, emp_T)
            pk_t = (ncc_t == maximum_filter(ncc_t, size=18)) & (ncc_t >= 0.31) & (ink >= 0.14)
            pk_t[:70, :] = False; pk_t[H - 70 :, :] = False; pk_t[:, :70] = False; pk_t[:, W - 70 :] = False
            tys, txs = np.where(pk_t)
            for idx in np.argsort(-ncc_t[tys, txs])[:40]:
                x, y = int(txs[idx]), int(tys[idx])
                if not passes_torii_gate(ink, x, y):
                    continue
                m = bank_margin(norm_patch(ink[y - 10 : y + 10, x - 10 : x + 10]), pos_T)
                sc = 0.55 * float(ncc_t[y, x]) + 0.45 * m + 0.25
                if sc >= 0.42:
                    pack_card("torii", x, y, sc, "MultiReg-Shrine(⛩)")

            # 卍 MANJI
            ncc_m = np.maximum(np.maximum(fft_ncc_20(ink, tmpls["manji"]), fft_ncc_20(ink, tmpls["manji_mir"])), fft_ncc_20(ink, emp_M))
            pk_m = (ncc_m == maximum_filter(ncc_m, size=18)) & (ncc_m >= 0.43) & (ink >= 0.16)
            pk_m[:70, :] = False; pk_m[H - 70 :, :] = False; pk_m[:, :70] = False; pk_m[:, W - 70 :] = False
            mys, mxs = np.where(pk_m)
            for idx in np.argsort(-ncc_m[mys, mxs])[:30]:
                x, y = int(mxs[idx]), int(mys[idx])
                if is_road_plus_crossing(ink, x, y):
                    continue
                m = bank_margin(norm_patch(ink[y - 10 : y + 10, x - 10 : x + 10]), pos_M)
                sc = 0.55 * float(ncc_m[y, x]) + 0.45 * m + 0.20
                if sc >= 0.44:
                    pack_card("manji", x, y, sc, "MultiReg-Temple(卍)")

            # 文 SCHOOL
            ncc_b = np.maximum(fft_ncc_20(ink, tmpls["bun"]), fft_ncc_20(ink, emp_B))
            pk_b = (ncc_b == maximum_filter(ncc_b, size=18)) & (ncc_b >= 0.41) & (ink >= 0.16)
            pk_b[:70, :] = False; pk_b[H - 70 :, :] = False; pk_b[:, :70] = False; pk_b[:, W - 70 :] = False
            bys, bxs = np.where(pk_b)
            for idx in np.argsort(-ncc_b[bys, bxs])[:30]:
                x, y = int(bxs[idx]), int(bys[idx])
                m = bank_margin(norm_patch(ink[y - 10 : y + 10, x - 10 : x + 10]), pos_B)
                sc = 0.55 * float(ncc_b[y, x]) + 0.45 * m + 0.22
                if sc >= 0.42:
                    pack_card("bun", x, y, sc, "MultiReg-School(文)")

            # ⛏ MINE
            if win["folder"] in ("omuta", "toyo", "hamamatsu", "tokyo50", "ina"):
                ncc_k = fft_ncc_20(ink, tmpls["mine"])
                pk_k = (ncc_k == maximum_filter(ncc_k, size=20)) & (ncc_k >= 0.36) & (ink >= 0.16)
                pk_k[:70, :] = False; pk_k[H - 70 :, :] = False; pk_k[:, :70] = False; pk_k[:, W - 70 :] = False
                kys, kxs = np.where(pk_k)
                for idx in np.argsort(-ncc_k[kys, kxs])[:18]:
                    x, y = int(kxs[idx]), int(kys[idx])
                    ring = float(np.concatenate([ink[y - 11 : y - 9, x - 11 : x + 11].ravel(), ink[y + 9 : y + 11, x - 11 : x + 11].ravel()]).mean())
                    if ring > 0.24:
                        continue
                    sc = float(ncc_k[y, x]) + (0.15 if win["folder"] in ("omuta", "toyo") else 0.0)
                    pack_card("mine", x, y, sc, "Mine-Candidate(⛏)")

    quotas = {"torii": 75, "manji": 55, "bun": 55, "mine": 35}
    selected = []
    for k, q in quotas.items():
        arr = sorted(pools[k], key=lambda t: -t[0])
        by_reg: dict[str, list[dict]] = {}
        for _, card in arr:
            by_reg.setdefault(card["region_short"], []).append(card)
        picked_k = []
        r_idx = 0
        while len(picked_k) < q:
            added = False
            for rg in list(by_reg.keys()):
                if r_idx < len(by_reg[rg]) and len(picked_k) < q:
                    picked_k.append(by_reg[rg][r_idx])
                    added = True
            if not added:
                break
            r_idx += 1
        selected.extend(picked_k)

    print(f"Fetching Modern GSI + Ortho crops for {len(selected)} R3 cards across 24 threads...", flush=True)

    def attach_modern(idx_card: tuple[int, dict]) -> dict:
        i, c = idx_card
        c["code"] = f"V{301 + i:03d}"
        mod_rgb = draw_ring(crop_point_layer(lambda zz, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/std/{zz}/{x}/{y}.png", c["lon"], c["lat"], 68), 22, (30, 120, 240))
        ort_rgb = draw_ring(crop_point_layer(lambda zz, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{zz}/{x}/{y}.jpg", c["lon"], c["lat"], 68), 22, (52, 211, 153))
        c["mod_b64"] = encode_img_b64(mod_rgb, "PNG")
        c["ort_b64"] = encode_img_b64(ort_rgb, "JPEG")
        return c

    with ThreadPoolExecutor(max_workers=24) as ex:
        selected = list(ex.map(attach_modern, enumerate(selected)))

    out_raw = json.dumps({"round": "R3", "count": len(selected), "candidates": selected}, ensure_ascii=False)
    for dst in (
        COLAB_OUT / "symbol_r3_candidates.json",
        REPO_ROOT / "viewer/dist/data/symbol_r3_candidates.json",
        REPO_ROOT / "viewer/public/data/symbol_r3_candidates.json",
    ):
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(out_raw)

    counts = {k: sum(1 for c in selected if c["target_kind"] == k) for k in quotas}
    print(f"DONE! Wrote {len(selected)} Round-3 active-learning cards -> {counts} ({len(out_raw):,} bytes)", flush=True)


if __name__ == "__main__":
    main()
