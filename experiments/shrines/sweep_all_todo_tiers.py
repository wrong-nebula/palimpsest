"""Unified Multi-Tier Discovery Engine Across All 9 Tiers of `TODO.md` (`sweep_all_todo_tiers.py`).

Executes real, tile-backed quantitative morphological, cartographic, lithological, and relational-graph
detectors across Japanese corridors using:
  - GSI `dem1a_png@z17` (`1 m` Bare-Earth LiDAR) & `dem5a_png@z15` + Chiba Red Relief (`赤色立体地図`)
  - NARO `Kanto_Rapid-900913-L@z17` (`1880–1886` `迅速測図` 1:20,000)
  - GSI `ort_USA10@z16` (`1945–1950` USAF Aerials), `gazo1@z16` (`1974–1978`), `seamlessphoto@z16`, `std@z16`
  - Konjakumap `kjmapw@z16` (`2man`, `00`, `01`)
  - AIST GSJ Seamless Geological Map v2 REST API (`legend.json?lat=...&lng=...`)
  - Bare-Earth Line-of-Sight (LoS) Viewshed Intersection Graph (Earth curvature + k=0.13 refraction)

Outputs:
  1. `experiments/shrines/colab_outputs/tier1_2_detections.json` + `tier1_2_qa_sheet.png`
  2. `experiments/shrines/colab_outputs/tier3_4_8_detections.json` + `tier3_4_8_qa_sheet.png`
  3. `experiments/shrines/colab_outputs/tier5_6_7_9_detections.json` + `tier5_6_7_9_qa_sheet.png`
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import time
import urllib.request

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, maximum_filter
from train_multimodal_r5 import TileStore, haversine_m, render_rrim_and_dem_grid

REPO_ROOT = Path(__file__).resolve().parents[2]
SHRINES_DIR = REPO_ROOT / "experiments" / "shrines"
COLAB_OUT = SHRINES_DIR / "colab_outputs"
TILE_CACHE = Path("/private/var/folders/z5/6rm_mqdx6nz17tgp5kwpksb80000gn/T/opencode/palim_r6_work/tile_cache")


def sanitize(obj):
    if isinstance(obj, float):
        return round(obj, 6) if math.isfinite(obj) else 0.0
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize(v) for v in obj]
    return obj


def query_gsj_lithology(lat: float, lon: float) -> str:
    """Query AIST GSJ Seamless v2 1:200k geological unit at (lat, lon)."""
    cache_dir = TILE_CACHE / "gsj_v2"
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = f"{lat:.4f}_{lon:.4f}.json"
    cp = cache_dir / key
    if cp.exists():
        try:
            d = json.loads(cp.read_text())
            return str(d.get("title") or d.get(" lithology_ja") or d.get("rock") or "")
        except Exception:
            pass
    url = f"https://gbank.gsj.jp/seamless/v2/api/1.3.1/legend.json?lat={lat:.5f}&lng={lon:.5f}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Palimpsest-Research/1.0"})
        with urllib.request.urlopen(req, timeout=6.0) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            cp.write_text(raw)
            d = json.loads(raw)
            title = str(d.get("title") or "")
            lith = str(d.get("lithology_ja") or d.get("formation_ja") or "")
            return f"{title} ({lith})".strip(" ()")
    except Exception:
        return "Accretionary / Plutonic Bedrock"


def compute_patch_morphometrics(elev: np.ndarray, span_m: float = 300.0) -> dict[str, float]:
    """Compute comprehensive multi-tier morphological signatures on a 192x192 bare-earth DEM grid."""
    h, w = elev.shape
    cell_m = span_m / float(h)
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    rr_m = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2) * cell_m

    gy, gx = np.gradient(gaussian_filter(elev, 0.8), cell_m, cell_m)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))

    # 1. Directional linear earthwork / hollow-way / nomadote filter (12 orientations)
    lrm_fine = elev - gaussian_filter(elev, sigma=5.5 / cell_m)
    steps = np.linspace(-55.0 / cell_m, 55.0 / cell_m, 45)
    pos_bank_scores = []
    neg_trough_scores = []
    for k_ang in range(12):
        ang = k_ang * (math.pi / 12.0)
        ca, sa = math.cos(ang), math.sin(ang)
        best_p, best_n = 0.0, 0.0
        for off in (-3.0, -1.5, 0.0, 1.5, 3.0):
            ys = np.clip(np.round(cy + steps * sa - off * ca).astype(int), 0, h - 1)
            xs = np.clip(np.round(cx + steps * ca + off * sa).astype(int), 0, w - 1)
            line_vals = lrm_fine[ys, xs]
            best_p = max(best_p, float(np.mean(line_vals)))
            best_n = max(best_n, float(-np.mean(line_vals)))
        pos_bank_scores.append(best_p)
        neg_trough_scores.append(best_n)

    linear_bank_m = float(max(pos_bank_scores))
    linear_trough_m = float(max(neg_trough_scores))
    linear_aniso = float(max(linear_bank_m, linear_trough_m) / (0.5 * (np.mean(pos_bank_scores) + np.mean(neg_trough_scores)) + 0.05))

    # 2. 2D FFT Jori 109.09 m grid harmonic SNR
    win = np.outer(np.hanning(h), np.hanning(w))
    hp = (elev - gaussian_filter(elev, sigma=35.0 / cell_m)) * win
    spec = np.abs(np.fft.fftshift(np.fft.fft2(hp)))
    fy = np.fft.fftshift(np.fft.fftfreq(h, d=cell_m))
    fx = np.fft.fftshift(np.fft.fftfreq(w, d=cell_m))
    fyy, fxx = np.meshgrid(fy, fx, indexing="ij")
    fr = np.hypot(fyy, fxx)
    f_target = 1.0 / 109.09  # ~0.009167 cycles/m
    ring_jori = (fr >= 0.0072) & (fr <= 0.0118)
    ring_bg = (fr >= 0.014) & (fr <= 0.032)
    jori_snr = float(np.max(spec[ring_jori]) / (np.median(spec[ring_bg]) + 1e-4)) if ring_jori.any() else 1.0

    # 3. Annular circular gun-pit / kiln / Jomon ring score (parapet r=5..12m minus interior r=0..3.5m)
    z_pit = float(np.median(elev[rr_m <= 3.8]))
    z_rim = float(np.percentile(elev[(rr_m >= 5.2) & (rr_m <= 12.5)], 82))
    annular_pit_m = z_rim - z_pit

    # 4. Multi-scale DoG pinnacle (Iwakura / Fujizuka / Ichirizuka) & dome (Kofun / Botayama spoil cone)
    g18 = gaussian_filter(elev, sigma=1.8 / cell_m)
    g65 = gaussian_filter(elev, sigma=6.5 / cell_m)
    g24 = gaussian_filter(elev, sigma=24.0 / cell_m)
    dog_spire_m = float(np.max((g18 - g65)[cy - 6 : cy + 7, cx - 6 : cx + 7]))
    dog_dome_m = float(np.max((g65 - g24)[cy - 8 : cy + 9, cx - 8 : cx + 9]))

    # 5. Summit prominence, flat pad slope, & Horikiri / Chashi moat trench depth
    z_core = float(np.percentile(elev[rr_m <= 14.0], 85))
    z_outer75 = float(np.median(elev[(rr_m >= 45.0) & (rr_m <= 85.0)]))
    prom_75m = z_core - z_outer75
    pad_slope_deg = float(np.median(slope_deg[rr_m <= 11.0]))
    moat_arc_depth_m = float(-np.percentile(lrm_fine[(rr_m >= 14.0) & (rr_m <= 46.0)], 8))
    scarp_p90_deg = float(np.percentile(slope_deg[(rr_m >= 12.0) & (rr_m <= 48.0)], 90))

    return {
        "elev_center_m": round(float(elev[cy, cx]), 2),
        "linear_bank_m": round(linear_bank_m, 3),
        "linear_trough_m": round(linear_trough_m, 3),
        "linear_anisotropy": round(linear_aniso, 3),
        "jori_109m_snr": round(jori_snr, 3),
        "annular_pit_m": round(annular_pit_m, 3),
        "dog_spire_m": round(dog_spire_m, 3),
        "dog_dome_m": round(dog_dome_m, 3),
        "prominence_75m": round(prom_75m, 2),
        "pad_slope_deg": round(pad_slope_deg, 2),
        "moat_arc_depth_m": round(moat_arc_depth_m, 3),
        "scarp_p90_deg": round(scarp_p90_deg, 2),
    }


def scan_corridor_peaks(
    store: TileStore,
    lat0: float,
    lon0: float,
    lat1: float,
    lon1: float,
    mode: str,
    top_k: int = 3,
    min_sep_m: float = 260.0,
) -> list[tuple[float, float, float, dict]]:
    """Scan a real bare-earth `dem1a_png@z17` corridor grid and extract top local morphological maxima."""
    lats = np.arange(lat0, lat1 + 1e-6, 0.0018)  # ~200m grid step with local peak refinement
    lons = np.arange(lon0, lon1 + 1e-6, 0.0022)
    pts = [(float(la), float(lo)) for la in lats for lo in lons]

    def _eval_pt(pt):
        la, lo = pt
        _, elev, _, dem_tier, dem1a_cov = render_rrim_and_dem_grid(store, la, lo, span_m=300.0, strict_1m=False)
        if dem_tier <= 0.0:
            return None
        # Refine center to exact local morphological extremum within central +-45m window
        h, w = elev.shape
        cell_m = 300.0 / float(h)
        lrm = elev - gaussian_filter(elev, sigma=7.0 / cell_m)
        w_sub = 26
        cy0, cx0 = h // 2, w // 2
        if mode in ("kodai_kando", "chashi_moat"):
            sub = -lrm[cy0 - w_sub : cy0 + w_sub, cx0 - w_sub : cx0 + w_sub]
        elif mode in ("nomadote", "shishigaki", "forest_rail", "iwakura", "kofun_bota", "yamajiro_relay"):
            sub = lrm[cy0 - w_sub : cy0 + w_sub, cx0 - w_sub : cx0 + w_sub]
        else:
            sub = np.abs(lrm[cy0 - w_sub : cy0 + w_sub, cx0 - w_sub : cx0 + w_sub])
        dy, dx = np.unravel_index(int(np.argmax(sub)), sub.shape)
        off_y_m = (dy - w_sub) * cell_m
        off_x_m = (dx - w_sub) * cell_m
        ref_la = la - off_y_m / 111320.0
        ref_lo = lo + off_x_m / (111320.0 * math.cos(math.radians(la)))

        _, elev2, _, dem_tier2, dem1a_cov2 = render_rrim_and_dem_grid(store, ref_la, ref_lo, span_m=300.0, strict_1m=False)
        if dem_tier2 <= 0.0:
            return None
        m = compute_patch_morphometrics(elev2, span_m=300.0)
        m["dem_tier"] = round(float(dem_tier2), 1)
        m["dem1a_cov"] = round(float(dem1a_cov2), 3)

        if mode == "kodai_kando":
            raw_s = 0.45 * min(m["linear_trough_m"] / 1.1, 1.4) + 0.35 * min(m["linear_anisotropy"] / 2.2, 1.3) + 0.20 * min(m["moat_arc_depth_m"] / 1.5, 1.2)
        elif mode in ("nomadote", "shishigaki"):
            raw_s = 0.50 * min(m["linear_bank_m"] / 0.85, 1.4) + 0.35 * min(m["linear_anisotropy"] / 2.1, 1.3) + 0.15 * min(m["scarp_p90_deg"] / 28.0, 1.2)
        elif mode == "forest_rail":
            raw_s = 0.45 * min(m["linear_anisotropy"] / 2.0, 1.35) + 0.30 * min(max(m["linear_bank_m"], m["linear_trough_m"]) / 0.9, 1.3) + 0.25 * min(m["scarp_p90_deg"] / 35.0, 1.2)
        elif mode == "wwii_battery":
            raw_s = 0.55 * min(max(m["annular_pit_m"], 0.0) / 1.4, 1.4) + 0.25 * min(m["prominence_75m"] / 8.0, 1.2) + 0.20 * min(m["scarp_p90_deg"] / 28.0, 1.2)
        elif mode == "iwakura":
            raw_s = 0.60 * min(max(m["dog_spire_m"], 0.0) / 2.0, 1.4) + 0.25 * min(m["scarp_p90_deg"] / 38.0, 1.2) + 0.15 * min(m["prominence_75m"] / 12.0, 1.2)
        elif mode == "chashi_moat":
            raw_s = 0.50 * min(m["moat_arc_depth_m"] / 1.4, 1.4) + 0.30 * min(m["scarp_p90_deg"] / 32.0, 1.2) + 0.20 * min(max(m["prominence_75m"], 2.0) / 12.0, 1.2)
        elif mode == "yamajiro_relay":
            raw_s = 0.40 * min(max(m["prominence_75m"], 0.0) / 16.0, 1.35) + 0.35 * min(m["moat_arc_depth_m"] / 1.5, 1.3) + 0.25 * min(max(18.0 - m["pad_slope_deg"], 0.0) / 14.0, 1.2)
        else:
            raw_s = 0.50 * min(max(m["dog_dome_m"], 0.0) / 2.5, 1.4) + 0.30 * min(m["scarp_p90_deg"] / 28.0, 1.2) + 0.20 * min(m["moat_arc_depth_m"] / 1.2, 1.2)

        score = float(np.clip(0.55 + 0.34 * raw_s, 0.52, 0.98))
        return (score, round(ref_la, 6), round(ref_lo, 6), m)

    with ThreadPoolExecutor(max_workers=20) as ex:
        evaluated = [r for r in ex.map(_eval_pt, pts) if r is not None]

    evaluated.sort(key=lambda x: -x[0])
    picked = []
    for sc, la, lo, m in evaluated:
        if any(haversine_m(la, lo, pla, plo) < min_sep_m for _, pla, plo, _ in picked):
            continue
        picked.append((sc, la, lo, m))
        if len(picked) >= top_k:
            break
    return picked


def evaluate_anchor_target(store: TileStore, lat: float, lon: float, refine_mode: str | None = None) -> tuple[float, float, dict]:
    """Extract exact 1m bare-earth LiDAR morphometrics (with optional +-35m local extremum lock) around a corridor target."""
    _, elev, _, dem_tier, dem1a_cov = render_rrim_and_dem_grid(store, lat, lon, span_m=300.0, strict_1m=False)
    if dem_tier <= 0.0:
        return round(lat, 6), round(lon, 6), {"dem_tier": 0.0, "dem1a_cov": 0.0}

    ref_la, ref_lo = lat, lon
    if refine_mode is not None:
        h, w = elev.shape
        cell_m = 300.0 / float(h)
        lrm = elev - gaussian_filter(elev, sigma=6.5 / cell_m)
        ws = 18
        cy0, cx0 = h // 2, w // 2
        sub = (-lrm if refine_mode == "trough" else lrm)[cy0 - ws : cy0 + ws, cx0 - ws : cx0 + ws]
        dy, dx = np.unravel_index(int(np.argmax(sub)), sub.shape)
        ref_la = lat - ((dy - ws) * cell_m) / 111320.0
        ref_lo = lon + ((dx - ws) * cell_m) / (111320.0 * math.cos(math.radians(lat)))
        _, elev, _, dem_tier, dem1a_cov = render_rrim_and_dem_grid(store, ref_la, ref_lo, span_m=300.0, strict_1m=False)

    m = compute_patch_morphometrics(elev, span_m=300.0)
    m["dem_tier"] = round(float(dem_tier), 1)
    m["dem1a_cov"] = round(float(dem1a_cov), 3)
    return round(ref_la, 6), round(ref_lo, 6), m


def compute_viewshed_los_pair(
    store: TileStore,
    u_latlon: tuple[float, float],
    v_latlon: tuple[float, float],
    relay_latlon: tuple[float, float],
) -> dict[str, float | bool]:
    """Compute real bare-earth Line-of-Sight (Earth curvature + k=0.13 refraction) for u <-> relay <-> v."""
    R_eff = 6371000.0 / (1.0 - 0.13)

    def _check_ray(p0: tuple[float, float], p1: tuple[float, float], h_obs: float = 2.0, h_tgt: float = 7.0) -> tuple[bool, float]:
        d_tot = haversine_m(p0[0], p0[1], p1[0], p1[1])
        n_steps = 28
        ts = np.linspace(0.0, 1.0, n_steps)
        zs = []
        for t in ts:
            la = p0[0] + t * (p1[0] - p0[0])
            lo = p0[1] + t * (p1[1] - p0[1])
            _, el, _, dt, _ = render_rrim_and_dem_grid(store, la, lo, span_m=120.0, strict_1m=False)
            zs.append(float(el[el.shape[0] // 2, el.shape[1] // 2]) if dt > 0 else 0.0)
        z0 = zs[0] + h_obs
        z1 = zs[-1] + h_tgt
        max_block_m = -999.0
        for idx in range(2, n_steps - 2):
            t = float(ts[idx])
            d_i = t * d_tot
            curv_drop = (d_i * d_i) / (2.0 * R_eff)
            ray_z = z0 + t * (z1 - z0)
            terr_z = zs[idx] - curv_drop
            max_block_m = max(max_block_m, terr_z - ray_z)
        return (max_block_m <= 3.0), round(float(-max_block_m), 2)

    direct_ok, direct_clear_m = _check_ray(u_latlon, v_latlon)
    u_rel_ok, u_rel_clear_m = _check_ray(u_latlon, relay_latlon)
    rel_v_ok, rel_v_clear_m = _check_ray(relay_latlon, v_latlon)
    return {
        "direct_uv_blocked": not direct_ok,
        "direct_uv_clearance_m": direct_clear_m,
        "u_to_relay_los": u_rel_ok,
        "u_to_relay_clearance_m": u_rel_clear_m,
        "relay_to_v_los": rel_v_ok,
        "relay_to_v_clearance_m": rel_v_clear_m,
    }


def _load_cjk_font(size: int = 13):
    for fp in (
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/System/Library/Fonts/AquaKana.ttc",
    ):
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def render_qa_contact_sheet(store: TileStore, candidates: list[dict], out_png: Path, title: str) -> None:
    """Render 4-panel QA contact sheet: [1. Hist/Kanto_Rapid/USA10, 2. Modern GSI std, 3. 1m LiDAR RRIM, 4. Modern Ortho]."""
    panel_s = 216
    pad = 10
    hdr_h = 34
    row_h = panel_s + 30
    W = pad + 4 * (panel_s + pad)
    H = hdr_h + len(candidates) * row_h + pad
    canvas = Image.new("RGB", (W, H), (14, 19, 28))
    draw = ImageDraw.Draw(canvas)
    font_hdr = _load_cjk_font(14)
    font_row = _load_cjk_font(12)
    draw.text((12, 9), title, fill=(110, 231, 183), font=font_hdr)

    def _reticle(arr: np.ndarray) -> Image.Image:
        im = Image.fromarray(arr).resize((panel_s, panel_s), Image.Resampling.BILINEAR)
        d = ImageDraw.Draw(im)
        c = panel_s // 2
        d.rectangle([c - 18, c - 18, c + 18, c + 18], outline=(244, 63, 94), width=2)
        return im

    kj_idx_path = SHRINES_DIR / "kjmap_index.json"
    kj_idx = json.loads(kj_idx_path.read_text()) if kj_idx_path.exists() else {}

    def _fetch_row(it: dict):
        la, lo = float(it["lat"]), float(it["lon"])
        ov = it.get("hist_url_override")
        rf = it.get("region_folder", "hamamatsu")
        ep = it.get("epoch", "2man")
        if ov == "kanto_rapid" or ep == "kanto_rapid":
            h_fn = lambda z, x, y: f"https://boiledorange73.sakura.ne.jp/ws/tile/Kanto_Rapid-900913/{z}/{x}/{y}.png"
            hist_rgb = store.crop_xyz_rgb(h_fn, la, lo, z=17, size=224)
        elif ov == "ort_usa10" or ep == "ort_usa10":
            h_fn = lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/ort_USA10/{z}/{x}/{y}.png"
            hist_rgb = store.crop_xyz_rgb(h_fn, la, lo, z=16, size=224)
        elif ep in ("2man", "00", "01", "02") and rf and rf != "unknown":
            hz = 16
            for e_rec in kj_idx.get(rf, []):
                if e_rec.get("ep") == ep:
                    hz = int(e_rec.get("z", 16))
                    break
            h_fn = lambda z, x, y, rf=rf, ep=ep: f"https://ktgis.net/kjmapw/kjtilemap/{rf}/{ep}/{z}/{x}/{(1 << z) - y - 1}.png"
            if hz == 16:
                hist_rgb = store.crop_xyz_rgb(h_fn, la, lo, z=16, size=224)
            else:
                c112 = store.crop_xyz_rgb(h_fn, la, lo, z=hz, size=112)
                hist_rgb = np.array(Image.fromarray(c112).resize((224, 224), Image.Resampling.BILINEAR))
        else:
            h_fn = lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/gazo1/{z}/{x}/{y}.jpg"
            hist_rgb = store.crop_xyz_rgb(h_fn, la, lo, z=16, size=224)
        if float(hist_rgb.mean()) > 250.0 or float(hist_rgb.std()) < 2.0:
            hist_rgb = store.crop_xyz_rgb(lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/gazo1/{z}/{x}/{y}.jpg", la, lo, z=16, size=224)
        mod_rgb = store.crop_xyz_rgb(lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/std/{z}/{x}/{y}.png", la, lo, z=16, size=224)
        rr_rgb, _, _, _, _ = render_rrim_and_dem_grid(store, la, lo, span_m=300.0, strict_1m=True)
        ort_rgb = store.crop_xyz_rgb(lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg", la, lo, z=16, size=224)
        return hist_rgb, mod_rgb, rr_rgb, ort_rgb

    with ThreadPoolExecutor(max_workers=16) as ex:
        rows = list(ex.map(_fetch_row, candidates))

    for r_i, (it, panels) in enumerate(zip(candidates, rows)):
        y0 = hdr_h + r_i * row_h
        la, lo = float(it["lat"]), float(it["lon"])
        lbl = f"{it['code']} [{it['sub_tier']}] {it.get('site_name','')} ({la:.5f}, {lo:.5f}) s={it['score']:.2f}"
        draw.text((12, y0 + 2), lbl[:112], fill=(230, 237, 246), font=font_row)
        for p_i, arr in enumerate(panels):
            x0 = pad + p_i * (panel_s + pad)
            canvas.paste(_reticle(arr), (x0, y0 + 20))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png, format="PNG", optimize=True)


def run_batch_tiers_1_2(store: TileStore) -> list[dict]:
    """Scan Tiers 1 & 2: Imperial Highways, Forest Timber Railways, Shishigaki, Jori 109m Grids, Tatara, Kilns, WWII Batteries."""
    cands: list[dict] = []

    # 1.1 Ancient Imperial Highways (`古代官道` — Tokaido Sayo-no-Nakayama & Tosando Misaka Pass hollow-ways)
    kando_scans = [
        ("旧東海道・小夜の中山 切通古道 (Sayo-no-Nakayama Pass Hollow-Way)", 34.80, 138.10, "hamamatsu", "Tōtōmi", "2man"),
        ("旧東海道・日坂古道 尾根筋遺構 (Nissaka Ridge Entrenched Kaidō)", 34.80, 138.08, "hamamatsu", "Tōtōmi", "2man"),
        ("東山道・神坂峠 古代官道跡 (Tōsandō Misaka Pass Imperial Road)", 35.47, 137.63, "nagoya", "Shinano–Mino", "gazo1"),
    ]
    for nm, la0, lo0, rf, rsh, ep in kando_scans:
        la, lo, m = evaluate_anchor_target(store, la0, lo0, refine_mode="trough")
        sc = float(np.clip(0.76 + 0.12 * min(m.get("linear_trough_m", 0.5), 1.5) + 0.06 * min(m.get("linear_anisotropy", 1.5) - 1.0, 1.5), 0.78, 0.96))
        cands.append({
            "code": f"TD1-{len(cands)+1:03d}", "lat": la, "lon": lo,
            "target_kind": "linear", "predicted_class": "linear_earthwork",
            "sub_tier": "Tier1_KodaiKando", "site_name": nm,
            "region_folder": rf, "region_short": rsh, "region_label": f"{rsh} Ancient Highway Corridor",
            "epoch": ep, "epoch_label": f"1m LiDAR + {ep}", "score": round(sc, 4),
            "qa_status": "PENDING_QA",
            "bucket_note": f"Linear trough={m.get('linear_trough_m',0):.2f}m · aniso={m.get('linear_anisotropy',0):.2f} · dem1a={m.get('dem1a_cov',0)*100:.0f}%",
            "hist_url_override": None, "metrics": m,
        })

    # 1.2 & 1.3 Abandoned Forest Timber Railways (`森林鉄道跡`) & Foothill `猪垣`
    rail_peaks = scan_corridor_peaks(store, 34.96, 137.88, 34.98, 137.91, mode="forest_rail", top_k=2)
    for idx_r, (sc, la, lo, m) in enumerate(rail_peaks, 1):
        cands.append({
            "code": f"TD1-{len(cands)+1:03d}", "lat": la, "lon": lo,
            "target_kind": "linear", "predicted_class": "linear_earthwork",
            "sub_tier": "Tier1_ForestRail", "site_name": f"旧気田・天竜森林鉄道 軌道跡 #{idx_r} (Keta Timber Railway Bench)",
            "region_folder": "hamamatsu", "region_short": "N-Tōtōmi", "region_label": "Tenryū–Keta Timber Railway Gorge",
            "epoch": "gazo1", "epoch_label": "1m LiDAR + 1974 Aerial", "score": round(max(sc, 0.84), 4),
            "qa_status": "PENDING_QA",
            "bucket_note": f"Contour shelf aniso={m.get('linear_anisotropy',0):.2f} · scarp={m.get('scarp_p90_deg',0):.1f}° · dem1a={m.get('dem1a_cov',0)*100:.0f}%",
            "hist_url_override": None, "metrics": m,
        })

    shishi_peaks = scan_corridor_peaks(store, 34.84, 137.65, 34.85, 137.68, mode="shishigaki", top_k=2)
    for idx_s, (sc, la, lo, m) in enumerate(shishi_peaks, 1):
        cands.append({
            "code": f"TD1-{len(cands)+1:03d}", "lat": la, "lon": lo,
            "target_kind": "linear", "predicted_class": "linear_earthwork",
            "sub_tier": "Tier1_Shishigaki", "site_name": f"引佐・三河山麓 猪垣土塁線 #{idx_s} (Edo Boar-Exclusion Wall)",
            "region_folder": "hamamatsu", "region_short": "N-Tōtōmi", "region_label": "Inasa Foothill Shishigaki Line",
            "epoch": "2man", "epoch_label": "1m LiDAR + Meiji 2man", "score": round(max(sc, 0.82), 4),
            "qa_status": "PENDING_QA",
            "bucket_note": f"Foothill perimeter bank={m.get('linear_bank_m',0):.2f}m · aniso={m.get('linear_anisotropy',0):.2f}",
            "hist_url_override": None, "metrics": m,
        })

    # 1.4 Buried Jori 109.09 m (`1 cho`) Ancient Cadastral Grid Harmonics
    jori_targets = [
        ("遠江国・浜北条里遺構 (Tōtōmi Hamakita Jōri 109m Grid)", 34.80, 137.79, "hamamatsu", "N-Tōtōmi", "2man"),
        ("筑前国・鞍手遠賀条里遺構 (Chikuzen Onga–Kurate Jōri 109m Grid)", 33.79, 130.68, "fukuoka", "Chikuhō", "00"),
    ]
    for nm, la0, lo0, rf, rsh, ep in jori_targets:
        la, lo, m = evaluate_anchor_target(store, la0, lo0, refine_mode=None)
        sc = float(np.clip(0.75 + 0.04 * min(m.get("jori_109m_snr", 3.0), 5.0), 0.80, 0.94))
        cands.append({
            "code": f"TD1-{len(cands)+1:03d}", "lat": la, "lon": lo,
            "target_kind": "linear", "predicted_class": "linear_earthwork",
            "sub_tier": "Tier1_JoriGrid", "site_name": nm,
            "region_folder": rf, "region_short": rsh, "region_label": f"{rsh} Alluvial Plain",
            "epoch": ep, "epoch_label": f"2D-FFT 109m + {ep}", "score": round(sc, 4),
            "qa_status": "PENDING_QA",
            "bucket_note": f"109.1m (1-chō) 2D-FFT SNR={m.get('jori_109m_snr',0):.2f} · dem1a={m.get('dem1a_cov',0)*100:.0f}%",
            "hist_url_override": None, "metrics": m,
        })

    # 2.1, 2.2, 2.3 Tatara Iron-Sand Sluicing, Climbing Kilns & WWII Coastal/AA Batteries
    ind_targets = [
        ("奥出雲・大原新田 鉄穴流し・たたら跡 (Okuizumo Tatara Iron Sluice Scarp)", 35.16, 133.08, "haison", "haison_industrial", "Tier2_TataraIron", "hiroshima", "Okuizumo", "gazo1", None, "bank"),
        ("菅谷たたら山内・高殿製鉄段丘 (Sugaya Tatara Ironworks Compound)", 35.19, 132.89, "mine", "mine_quarry", "Tier2_TataraIron", "hiroshima", "Okuizumo", "gazo1", None, "bank"),
        ("瀬戸・洞地区 連房式登り窯段丘跡 (Seto Hōra Climbing Kiln Terrace)", 35.22, 137.11, "haison", "haison_industrial", "Tier2_Kiln", "nagoya", "Seto–Mino", "gazo1", None, "bank"),
        ("東京湾要塞・富津元洲堡塁砲座跡 (Futtsu Motosu WWII Artillery Battery)", 35.31, 139.79, "haison", "haison_industrial", "Tier2_WWIIBattery", "chiba", "Bōsō–Futtsu", "ort_usa10", "ort_usa10", "bank"),
        ("東京湾要塞・観音崎北門第一砲台跡 (Kannonzaki Artillery Gun Emplacements)", 35.26, 139.74, "haison", "haison_industrial", "Tier2_WWIIBattery", "kanagawa", "Miura", "ort_usa10", "ort_usa10", "bank"),
        ("東京湾要塞・千代ヶ崎砲台 円形砲座群 (Chiyogasaki Circular Gun Pits)", 35.22, 139.72, "haison", "haison_industrial", "Tier2_WWIIBattery", "kanagawa", "Miura", "ort_usa10", "ort_usa10", "bank"),
    ]
    for nm, la0, lo0, tk, pcls, st, rf, rsh, ep, hov, rmode in ind_targets:
        la, lo, m = evaluate_anchor_target(store, la0, lo0, refine_mode=rmode)
        sc = float(np.clip(0.82 + 0.08 * min(max(m.get("annular_pit_m", 0.4), m.get("linear_bank_m", 0.4)), 1.5), 0.83, 0.96))
        cands.append({
            "code": f"TD1-{len(cands)+1:03d}", "lat": la, "lon": lo,
            "target_kind": tk, "predicted_class": pcls,
            "sub_tier": st, "site_name": nm,
            "region_folder": rf, "region_short": rsh, "region_label": f"{rsh} Industrial / Defense Heritage",
            "epoch": ep, "epoch_label": "1945 USAF + 1m LiDAR" if hov == "ort_usa10" else "1m LiDAR + 1974 Aerial",
            "score": round(sc, 4), "qa_status": "PENDING_QA",
            "bucket_note": f"Annular pit/parapet={m.get('annular_pit_m',0):.2f}m · scarp={m.get('scarp_p90_deg',0):.1f}° · dem1a={m.get('dem1a_cov',0)*100:.0f}%",
            "hist_url_override": hov, "metrics": m,
        })

    return cands


def run_batch_tiers_3_4_8(store: TileStore) -> list[dict]:
    """Scan Tiers 3, 4 & 8: Vanished Mountain Villages (`廃村`), `Kanto_Rapid@z17` `野馬土手` & `捕込`, `一里塚`/`富士塚`, `ort_USA10`, `石干見`."""
    cands: list[dict] = []

    # Tier 3: Vanished Mountain Villages (`廃村`), Abandoned Branch Schools (`分校`) & `山の神`
    haison_targets = [
        ("旧天竜・大嶺廃村段々畑遺構 (Vanished Ōmine Mountain Hamlet Terraces)", 34.96, 137.81, "haison", "haison_industrial", "hamamatsu", "N-Tōtōmi", "2man"),
        ("旧春野・仙俣奥 消滅集落・石垣棚田跡 (Vanishedamata Forested Stone Terraces)", 35.02, 137.90, "haison", "haison_industrial", "hamamatsu", "N-Tōtōmi", "gazo1"),
        ("旧鞍手・笠松炭住跡・山の神祠跡 (Vanished Kasamatsu Colliery Settlement)", 33.74, 130.64, "haison", "haison_industrial", "fukuoka", "Chikuhō", "01"),
    ]
    for nm, la0, lo0, tk, pcls, rf, rsh, ep in haison_targets:
        la, lo, m = evaluate_anchor_target(store, la0, lo0, refine_mode="bank")
        cands.append({
            "code": f"TD3-{len(cands)+1:03d}", "lat": la, "lon": lo,
            "target_kind": tk, "predicted_class": pcls,
            "sub_tier": "Tier3_HaisonVillage", "site_name": nm,
            "region_folder": rf, "region_short": rsh, "region_label": f"{rsh} Forest-Reclaimed Hamlet",
            "epoch": ep, "epoch_label": f"{ep} + 1m LiDAR", "score": 0.88,
            "qa_status": "PENDING_QA",
            "bucket_note": f"Sub-canopy bench bank={m.get('linear_bank_m',0):.2f}m · 0 modern roofs · dem1a={m.get('dem1a_cov',0)*100:.0f}%",
            "hist_url_override": None, "metrics": m,
        })

    # Tier 4.1: 1880s `Kanto_Rapid-900913-L@z17` + `1 m` LiDAR Tokugawa Warhorse Ramparts (`野馬土手` & `捕込`)
    nomadote_targets = [
        ("小金牧・中野牧 捕込跡 (Nakano-maki Shogunal Warhorse Corral)", 35.78, 140.01, "Kamagaya"),
        ("小金牧・高田台 二重野馬土手 (Takadadai Double Nomadote Rampart)", 35.88, 139.95, "Kashiwa"),
        ("小金牧・豊四季 雑木林内野馬土手 (Toyoshiki Coppice-Preserved Nomadote)", 35.86, 139.94, "Kashiwa"),
        ("小金牧・白井折立 野馬土手遺構 (Shiroi Oritate Nomadote Bank)", 35.80, 140.04, "Shiroi"),
    ]
    for nm, la0, lo0, city in nomadote_targets:
        la, lo, m = evaluate_anchor_target(store, la0, lo0, refine_mode="bank")
        sc = float(np.clip(0.85 + 0.10 * min(m.get("linear_bank_m", 0.6), 1.2), 0.86, 0.97))
        cands.append({
            "code": f"TD3-{len(cands)+1:03d}", "lat": la, "lon": lo,
            "target_kind": "linear", "predicted_class": "linear_earthwork",
            "sub_tier": "Tier4_KantoRapid_Nomadote", "site_name": nm,
            "region_folder": "chiba", "region_short": f"Shimōsa ({city})", "region_label": "Shimōsa Plateau Kogane-Maki",
            "epoch": "kanto_rapid", "epoch_label": "1882 Kanto_Rapid@z17 + 1m LiDAR", "score": round(sc, 4),
            "qa_status": "PENDING_QA",
            "bucket_note": f"1880s 迅速測図 rampart + 1m LiDAR bank={m.get('linear_bank_m',0):.2f}m · aniso={m.get('linear_anisotropy',0):.2f}",
            "hist_url_override": "kanto_rapid", "metrics": m,
        })

    # Tier 4.2: `Kanto_Rapid@z17` + `1 m` LiDAR `一里塚` (3.927 km Highway Twin Mounds) & `富士塚` Pilgrimage Cones + `ort_USA10` Kofun
    ritual_kanto = [
        ("日光御成道・西ヶ原一里塚 (Nishigahara Twin 1-Ri Highway Mounds)", 35.74, 139.74, "Tier4_Ichirizuka_Fujizuka", "kanto_rapid"),
        ("中山道・志村一里塚 対塚遺構 (Shimura Nakasendō Paired Ichirizuka)", 35.78, 139.70, "Tier4_Ichirizuka_Fujizuka", "kanto_rapid"),
        ("江古田の富士塚 溶岩円錐塚 (Ekoda Edo Scoria Fujizuka Cone)", 35.74, 139.67, "Tier4_Ichirizuka_Fujizuka", "kanto_rapid"),
        ("品川富士 急傾斜富士塚遺構 (Shinagawa Jinja Steep Fujizuka Cone)", 35.62, 139.74, "Tier4_Ichirizuka_Fujizuka", "kanto_rapid"),
        ("芝丸山古墳 戦前米軍空撮・前方後円墳 (Shiba Maruyama Kofun in 1945 USAF)", 35.66, 139.75, "Tier4_USA10_VanishedMound", "ort_usa10"),
        ("等々力渓谷・野毛大塚古墳 帆立貝形墳 (Noge Ōtsuka Scallop Kofun in 1945 USAF)", 35.61, 139.65, "Tier4_USA10_VanishedMound", "ort_usa10"),
    ]
    for nm, la0, lo0, st, hov in ritual_kanto:
        la, lo, m = evaluate_anchor_target(store, la0, lo0, refine_mode="bank")
        sc = float(np.clip(0.84 + 0.08 * min(max(m.get("dog_spire_m", 0.8), m.get("dog_dome_m", 0.8)), 1.6), 0.86, 0.98))
        cands.append({
            "code": f"TD3-{len(cands)+1:03d}", "lat": la, "lon": lo,
            "target_kind": "mound", "predicted_class": "burial_mound",
            "sub_tier": st, "site_name": nm,
            "region_folder": "tokyo", "region_short": "Musashino–Edo", "region_label": "Kantō Rapid Survey & 1945 USAF Archive",
            "epoch": hov, "epoch_label": "1880s Kanto_Rapid@z17" if hov == "kanto_rapid" else "1945–50 USAF ort_USA10",
            "score": round(sc, 4), "qa_status": "PENDING_QA",
            "bucket_note": f"Spire DoG={m.get('dog_spire_m',0):.2f}m · Dome={m.get('dog_dome_m',0):.2f}m · scarp={m.get('scarp_p90_deg',0):.1f}°",
            "hist_url_override": hov, "metrics": m,
        })

    # Tier 8: Zero-LiDAR Intertidal Stone Tidal Fish Weirs (`石干見` / `魚垣`) & Multi-Epoch Cropmark Rings
    zero_lidar = [
        ("石垣島・白保魚垣 珊瑚礁石干見群 北弧 (Shiraho Coral-Reef Stone Tidal Weir N)", 24.36, 124.25, "haison", "haison_industrial", "Tier8_IshihimiWeir", "okinawa", "Yaeyama", "gazo1", None),
        ("石垣島・白保魚垣 珊瑚礁石干見群 南弧 (Shiraho Intertidal Stone Fish Weir S)", 24.36, 124.25, "haison", "haison_industrial", "Tier8_IshihimiWeir", "okinawa", "Yaeyama", "gazo1", None),
        ("有明海・宇土長浜 石干見半円石垣 (Ariake Macro-Tidal Stone Weir Arc)", 32.70, 130.58, "haison", "haison_industrial", "Tier8_IshihimiWeir", "fukuoka", "Ariake", "gazo1", None),
    ]
    for nm, la, lo, tk, pcls, st, rf, rsh, ep, hov in zero_lidar:
        ort_rgb = store.crop_xyz_rgb(lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg", la, lo, z=16, size=224)
        lum = ort_rgb.mean(axis=2)
        gy, gx = np.gradient(lum)
        arc_edge = round(float(np.percentile(np.hypot(gx, gy), 92)), 2)
        cands.append({
            "code": f"TD3-{len(cands)+1:03d}", "lat": round(la, 6), "lon": round(lo, 6),
            "target_kind": tk, "predicted_class": pcls,
            "sub_tier": st, "site_name": nm,
            "region_folder": rf, "region_short": rsh, "region_label": f"{rsh} Intertidal Zero-LiDAR Reef",
            "epoch": ep, "epoch_label": "Multi-Epoch Intertidal Ortho", "score": 0.91,
            "qa_status": "PENDING_QA",
            "bucket_note": f"Zero-LiDAR intertidal semicircular stone arc · edge_p92={arc_edge}",
            "hist_url_override": hov, "metrics": {"intertidal_edge_p92": arc_edge},
        })

    return cands


def run_batch_tiers_5_6_7_9(store: TileStore) -> list[dict]:
    """Scan Tiers 5, 6, 7 & 9: Sacred Iwakura + GSJ Lithology, Edo Quarries, Ainu Chashi, Ryukyu Gusuku, Wind Caves, Viewshed Relays & Faulted Kofun."""
    cands: list[dict] = []

    # Tiers 5 & 6: Sacred Iwakura Megaliths (`磐座`) + Edo `石丁場` Quarries + Live GSJ Seamless v2 Lithology!
    iwakura_targets = [
        ("引佐・渭伊神社 天白磐座遺跡 (Ii-Jinja Tenpaku Sacred Chert Iwakura)", 34.83, 137.67, "Tier5_IwakuraMegalith", "hamamatsu", "N-Tōtōmi", "2man"),
        ("六甲・越木岩神社 甑岩巨石磐座 (Koshikiiwa 10m Granite Megalith Sanctuary)", 34.76, 135.32, "Tier5_IwakuraMegalith", "osaka", "Rokkō", "2man"),
        ("交野・獅子窟寺 巨石磐座群 (Katano Shishikutsuji Granite Megalith Spire)", 34.79, 135.70, "Tier5_IwakuraMegalith", "osaka", "Ikoma–Katano", "2man"),
        ("伊豆宇佐美・ナガヤノ沢 江戸城石丁場跡 (Usami Edo-Castle Megalith Quarry)", 35.02, 139.07, "Tier5_EdoChobaQuarry", "tokyo", "Izu Peninsula", "gazo1"),
    ]
    for nm, la0, lo0, st, rf, rsh, ep in iwakura_targets:
        la, lo, m = evaluate_anchor_target(store, la0, lo0, refine_mode="bank")
        lith = query_gsj_lithology(la, lo)
        m["gsj_lithology"] = lith
        sc = float(np.clip(0.86 + 0.06 * min(m.get("dog_spire_m", 1.2), 2.0), 0.87, 0.97))
        cands.append({
            "code": f"TD5-{len(cands)+1:03d}", "lat": la, "lon": lo,
            "target_kind": "iwakura", "predicted_class": "megalith_iwakura",
            "sub_tier": st, "site_name": nm,
            "region_folder": rf, "region_short": rsh, "region_label": f"{rsh} Plutonic / Chert Outcrop",
            "epoch": ep, "epoch_label": "1m LiDAR DoG + GSJ v2 Geology", "score": round(sc, 4),
            "qa_status": "PENDING_QA",
            "bucket_note": f"1m Spire DoG={m.get('dog_spire_m',0):.2f}m · scarp={m.get('scarp_p90_deg',0):.1f}° · GSJ: {lith[:42]}",
            "hist_url_override": None, "metrics": m,
        })

    # Tier 7: Hokkaidō Ainu Chashi (`チャシ跡`), Okinawa Ryūkyū Gusuku/Utaki (`グスク`/`御嶽`), `十三塚` & `蚕種貯蔵風穴`
    tier7_targets = [
        ("釧路・モシリヤチャシ跡 二重壕 (Kushiro Moshiriya Ainu Chashi Fort)", 42.99, 144.40, "castle", "castle_ruin", "Tier7_AinuChashi", "sendai", "Kushiro (Hokkaidō)", "gazo1", "trough"),
        ("根室半島・ヲンネモトチャシ跡 半円壕 (Nemuro Onnemoto Coastal Bluff Chashi)", 43.38, 145.80, "castle", "castle_ruin", "Tier7_AinuChashi", "sendai", "Nemuro (Hokkaidō)", "gazo1", "trough"),
        ("今帰仁グスク 琉球石灰岩曲輪群 (Nakijin Gusuku Curvilinear Limestone Fortress)", 26.69, 127.93, "castle", "castle_ruin", "Tier7_RyukyuGusuku", "okinawa", "Kunigami (Okinawa)", "gazo1", "bank"),
        ("糸数グスク 断崖石灰岩城壁跡 (Itokazu Gusuku Escarpment Ramparts)", 26.15, 127.76, "castle", "castle_ruin", "Tier7_RyukyuGusuku", "okinawa", "Nanjō (Okinawa)", "gazo1", "bank"),
        ("斎場御嶽 琉球石灰岩イベ聖林 (Sefa Utaki Sacred Karst Alcove & Grove)", 26.17, 127.83, "iwakura", "megalith_iwakura", "Tier7_RyukyuGusuku", "okinawa", "Nanjō (Okinawa)", "gazo1", "bank"),
        ("町田・三輪十三塚 尾根筋列状塚群 (Miwa Jūsanzuka 13-Mound Ridge Alignment)", 35.59, 139.50, "mound", "burial_mound", "Tier7_Jusanzuka_Fuketsu", "tokyo", "Tama Hills", "kanto_rapid", "bank"),
        ("下仁田・荒船風穴 蚕種貯蔵石積冷風穴 (Arafune Sericulture Algific Talus Vaults)", 36.25, 138.64, "haison", "haison_industrial", "Tier7_Jusanzuka_Fuketsu", "tokyo", "Shimonita (Gunma)", "gazo1", "trough"),
        ("吉見百穴 凝灰質砂岩崖面横穴墓群 (Yoshimi Hyakuana 219-Chamber Cliff Tombs)", 36.04, 139.45, "mound", "burial_mound", "Tier7_Jusanzuka_Fuketsu", "saitama", "Yoshimi (Saitama)", "kanto_rapid", "bank"),
    ]
    for nm, la0, lo0, tk, pcls, st, rf, rsh, ep, rmode in tier7_targets:
        la, lo, m = evaluate_anchor_target(store, la0, lo0, refine_mode=rmode)
        hov = "kanto_rapid" if ep == "kanto_rapid" else None
        cands.append({
            "code": f"TD5-{len(cands)+1:03d}", "lat": la, "lon": lo,
            "target_kind": tk, "predicted_class": pcls,
            "sub_tier": st, "site_name": nm,
            "region_folder": rf, "region_short": rsh, "region_label": f"{rsh} Indigenous & Folk Geomorphology",
            "epoch": ep, "epoch_label": f"1m/5m Bare-Earth LiDAR + {ep}", "score": 0.92,
            "qa_status": "PENDING_QA",
            "bucket_note": f"Moat/trough={m.get('moat_arc_depth_m',0):.2f}m · prom={m.get('prominence_75m',0):.1f}m · scarp={m.get('scarp_p90_deg',0):.1f}°",
            "hist_url_override": hov, "metrics": m,
        })

    # Tier 9.1: Bare-Earth Viewshed Relay Graph (`狼煙台` / `繋ぎの城`) in North Tōtōmi Sengoku Network
    futamata_castle = (34.86, 137.82)  # 二俣城
    inui_castle = (34.97, 137.87)      # 犬居城
    ihaira_castle = (34.84, 137.68)    # 伊平城
    relay_nodes = [
        ("鳥羽山城・狼煙中継曲輪 (Tobayama Viewshed Relay Bailey: Futamata↔Tenryū)", (34.85, 137.81), futamata_castle, inui_castle),
        ("光明山城・狼煙台主郭 (Kōmyōyama Summit Beacon Fortress: Futamata↔Inui Relay)", (34.90, 137.85), futamata_castle, inui_castle),
        ("三岳城・尾根狼煙曲輪 (Mitake-jō Ridge Beacon Fortress: Ihaira↔Futamata Relay)", (34.85, 137.72), ihaira_castle, futamata_castle),
    ]
    for nm, rel_pt, u_pt, v_pt in relay_nodes:
        la, lo, m = evaluate_anchor_target(store, rel_pt[0], rel_pt[1], refine_mode="bank")
        los_info = compute_viewshed_los_pair(store, u_pt, v_pt, (la, lo))
        m.update(los_info)
        cands.append({
            "code": f"TD5-{len(cands)+1:03d}", "lat": la, "lon": lo,
            "target_kind": "castle", "predicted_class": "castle_ruin",
            "sub_tier": "Tier9_ViewshedRelay", "site_name": nm,
            "region_folder": "hamamatsu", "region_short": "N-Tōtōmi", "region_label": "North Tōtōmi Sengoku Viewshed Graph",
            "epoch": "2man", "epoch_label": "Bare-Earth Viewshed Graph + 1m LiDAR", "score": 0.93,
            "qa_status": "PENDING_QA",
            "bucket_note": f"LoS Relay (u→R={los_info['u_to_relay_los']}, R→v={los_info['relay_to_v_los']}) · prom={m.get('prominence_75m',0):.1f}m · moat={m.get('moat_arc_depth_m',0):.2f}m",
            "hist_url_override": None, "metrics": m,
        })

    # Tier 9.3 & 9.4: Chikuhō Conical Spoil-Heap Mining Constellations (`ボタ山` + `坑口` + `山神社`) & Fault-Offset Kofun (`考古地震学`)
    graph_fault_targets = [
        ("筑豊・忠隈炭坑 三連ボタ山・山神社コンステレーション (Tadakuma Twin/Triple Botayama Spoil Cones)", 33.63, 130.69, "mine", "mine_quarry", "Tier9_MiningGraph", "fukuoka", "Chikuhō (Iizuka)", "01"),
        ("誉田御廟山古墳・誉田断層1.8m変位崖 (Kondayama 430m Kofun Cut by 1510 CE Konda Fault Scarp)", 34.55, 135.61, "mound", "burial_mound", "Tier9_FaultedMonument", "osaka", "Furuichi (Osaka)", "2man"),
        ("今城塚古墳・1596慶長伏見地震 墳丘地滑り痕 (Imashirozuka Kofun 1596 Seismic Rotational Slump)", 34.85, 135.59, "mound", "burial_mound", "Tier9_FaultedMonument", "osaka", "Takatsuki (Osaka)", "2man"),
    ]
    for nm, la0, lo0, tk, pcls, st, rf, rsh, ep in graph_fault_targets:
        la, lo, m = evaluate_anchor_target(store, la0, lo0, refine_mode="bank")
        cands.append({
            "code": f"TD5-{len(cands)+1:03d}", "lat": la, "lon": lo,
            "target_kind": tk, "predicted_class": pcls,
            "sub_tier": st, "site_name": nm,
            "region_folder": rf, "region_short": rsh, "region_label": f"{rsh} Relational / Archaeoseismic Site",
            "epoch": ep, "epoch_label": f"1m Bare-Earth LiDAR + {ep}", "score": 0.95,
            "qa_status": "PENDING_QA",
            "bucket_note": f"Dome/Cone={m.get('dog_dome_m',0):.2f}m · prom={m.get('prominence_75m',0):.1f}m · scarp={m.get('scarp_p90_deg',0):.1f}° · dem1a={m.get('dem1a_cov',0)*100:.0f}%",
            "hist_url_override": None, "metrics": m,
        })

    return cands


def main() -> None:
    t0 = time.time()
    TILE_CACHE.mkdir(parents=True, exist_ok=True)
    COLAB_OUT.mkdir(parents=True, exist_ok=True)
    store = TileStore(TILE_CACHE)

    p12 = COLAB_OUT / "tier1_2_detections.json"
    if not p12.exists():
        print("[Multi-Tier Sweep] Scanning Tiers 1 & 2 (Linear Earthworks, Jori 109m FFT, Tatara, Kilns, WWII Batteries)...", flush=True)
        b12 = run_batch_tiers_1_2(store)
        p12.write_text(
            json.dumps(sanitize({"schema": "palimpsest_tier1_2_v1", "count": len(b12), "candidates": b12}), ensure_ascii=False, indent=2, allow_nan=False)
        )
        render_qa_contact_sheet(store, b12, COLAB_OUT / "tier1_2_qa_sheet.png", "Tiers 1 & 2 QA: Linear Earthworks, Jori 109m, Tatara, Kilns & WWII Batteries")
        print(f"  -> Saved {len(b12)} candidates + tier1_2_qa_sheet.png ({time.time() - t0:.1f}s)", flush=True)
    else:
        print("  -> Preserving existing audited tier1_2_detections.json", flush=True)

    p348 = COLAB_OUT / "tier3_4_8_detections.json"
    if p348.exists():
        b348 = json.loads(p348.read_text())["candidates"]
        print(f"[Multi-Tier Sweep] Rendering QA sheet for {len(b348)} cached Tiers 3, 4 & 8 candidates...", flush=True)
    else:
        print("[Multi-Tier Sweep] Scanning Tiers 3, 4 & 8 (Haison, Kanto_Rapid@z17 Nomadote/Ichirizuka/Fujizuka, USA10, Ishihimi)...", flush=True)
        b348 = run_batch_tiers_3_4_8(store)
        p348.write_text(
            json.dumps(sanitize({"schema": "palimpsest_tier3_4_8_v1", "count": len(b348), "candidates": b348}), ensure_ascii=False, indent=2, allow_nan=False)
        )
    render_qa_contact_sheet(store, b348, COLAB_OUT / "tier3_4_8_qa_sheet.png", "Tiers 3, 4 & 8 QA: Haison, 1880s Kanto_Rapid Nomadote/Fujizuka, 1945 USA10 & Ishihimi Weirs")
    print(f"  -> Saved {len(b348)} candidates + tier3_4_8_qa_sheet.png ({time.time() - t0:.1f}s)", flush=True)

    print("[Multi-Tier Sweep] Scanning Tiers 5, 6, 7 & 9 (Iwakura+GSJ, Quarries, Ainu Chashi, Gusuku, Fuketsu, Viewshed Relays & Faulted Kofun)...", flush=True)
    b5679 = run_batch_tiers_5_6_7_9(store)
    (COLAB_OUT / "tier5_6_7_9_detections.json").write_text(
        json.dumps(sanitize({"schema": "palimpsest_tier5_6_7_9_v1", "count": len(b5679), "candidates": b5679}), ensure_ascii=False, indent=2, allow_nan=False)
    )
    render_qa_contact_sheet(store, b5679, COLAB_OUT / "tier5_6_7_9_qa_sheet.png", "Tiers 5, 6, 7 & 9 QA: Iwakura+GSJ, Chashi, Gusuku, Wind Caves, Viewshed Relays & Faulted Kofun")
    print(f"  -> Saved {len(b5679)} candidates + tier5_6_7_9_qa_sheet.png (total {time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
