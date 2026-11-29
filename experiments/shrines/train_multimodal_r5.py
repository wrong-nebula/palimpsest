"""Unified 6-Class Dual-Branch Multimodal Detector (`train_multimodal_r5.py`).

Trains and evaluates the modality-aware Dual-Branch Multimodal Detector across all 6 target classes:
  0: `shrine_torii`  (⛩ Pre-war / Vanished Shrine)
  1: `temple_manji`  (卍 Pre-war / Vanished Temple)
  2: `school_bun`    (文 Closed Pre-war School)
  3: `mine_quarry`   (⚒ Abandoned Pre-war Mine / Quarry)
  4: `castle_ruin`   (⛫ Sengoku Mountain Castle / Fortified Bailey)
  5: `burial_mound`  (∴ Kofun Keyhole & Circular Burial Tumulus)

Supervised on all 627 human-confirmed R1–R5 examples (308 positives + 319 hard negatives):
  - Branch A (2D Historical Map): `kjmapw` TMS `(1<<z)-y-1` native-scale `64x64` 4-channel glyph crop
    (RGB + black copperplate ink) + `224x224` map context (`ResNet18`) + fold-clean empirical stamp bank
    & copperplate stroke anatomy features.
  - Branch B (1m Bare-Earth LiDAR Red Relief): strict `dem1a_png@z17` priority Chiba Red Relief (`赤色立体地図`,
    8-direction multi-scale topographic openness + slope saturation + `distance_transform_edt` `-0.45 m`
    water-moat fill rendered in `(176, 206, 224)`) `224x224` (`ResNet18`) + 38 quantitative 3D DEM
    morphology features (including `r = 100-150 m` outer-ring flatness for `前方後円墳` keyhole Kofun,
    azimuthal Fourier harmonics `m=1..4`, `周濠` moat rings, `切岸` scarps, and `堀切` ridge-cut saddles).
  - Modality-Aware Supervision: respects `evidence_modality` (`"lidar_relief"` masks Branch A map-glyph loss
    so bare forest contours are never forced positive in 2D map space) and multi-label `secondary_classes`
    (e.g. `C743` `室宮山古墳` `burial_mound` + `shrine_torii`, and `城山神社` castle-bailey masking).
  - Leak-Free Evaluation: 5-fold spatially-grouped stratified CV (`100 m` connected-component site clusters)
    comparing 4 ablation variants against the full Modality-Aware Dual-Branch Multimodal Detector.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import math
import os
from pathlib import Path
import time
import urllib.error
import urllib.request
import warnings

import numpy as np
from PIL import Image
from scipy.ndimage import (
    distance_transform_edt,
    gaussian_filter,
    laplace,
    maximum_filter,
    minimum_filter,
    uniform_filter,
    zoom,
)
from sklearn.cluster import KMeans
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision.models as tvm

warnings.filterwarnings("ignore")

CLASSES = [
    "shrine_torii",
    "temple_manji",
    "school_bun",
    "mine_quarry",
    "castle_ruin",
    "burial_mound",
]
CLASS_ICONS = {
    "shrine_torii": "⛩",
    "temple_manji": "卍",
    "school_bun": "文",
    "mine_quarry": "⚒",
    "castle_ruin": "⛫",
    "burial_mound": "∴",
}
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
SYNCRETIC_CASTLE_SHRINE_CODES = {"C718", "C723", "C728", "C733", "C742"}

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def seed_everything(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sanitize_json(obj):
    if isinstance(obj, float):
        return round(obj, 6) if math.isfinite(obj) else 0.0
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return round(v, 6) if math.isfinite(v) else 0.0
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    return obj


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


# ---------------------------------------------------------------------------
# Persistent Tile Fetcher & Chiba 1m Bare-Earth LiDAR Red Relief (`赤色立体地図`)
# ---------------------------------------------------------------------------
class TileStore:
    def __init__(self, cache_dir: Path):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._mem_rgb: dict[str, np.ndarray | None] = {}
        self._mem_dem: dict[str, np.ndarray | None] = {}

    def _disk_path(self, url: str) -> Path:
        h = hashlib.sha1(url.encode("utf-8")).hexdigest()
        sub = self.cache_dir / h[:2]
        sub.mkdir(parents=True, exist_ok=True)
        return sub / f"{h}.bin"

    def fetch_bytes(self, url: str, timeout: float = 6.0) -> bytes | None:
        p = self._disk_path(url)
        miss = p.with_suffix(".404")
        if p.exists():
            return p.read_bytes()
        if miss.exists():
            return None
        for attempt in range(3):
            req = urllib.request.Request(url, headers={"User-Agent": "PalimpsestResearch/1.0"})
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    if r.status == 200:
                        b = r.read()
                        if len(b) >= 64:
                            p.write_bytes(b)
                            return b
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    miss.write_bytes(b"")
                    return None
            except Exception:
                time.sleep(0.08 * (attempt + 1))
        return None

    def fetch_rgb_tile(self, url: str, fallback: int = 242) -> tuple[np.ndarray, bool]:
        if url in self._mem_rgb:
            arr = self._mem_rgb[url]
            if arr is None:
                return np.full((256, 256, 3), fallback, dtype=np.uint8), False
            return arr, True
        raw = self.fetch_bytes(url)
        if raw is not None:
            try:
                im = Image.open(io.BytesIO(raw)).convert("RGB")
                arr = np.asarray(im, dtype=np.uint8)
                if arr.shape == (256, 256, 3):
                    if len(self._mem_rgb) < 12000:
                        self._mem_rgb[url] = arr
                    return arr, True
            except Exception:
                pass
        if len(self._mem_rgb) < 12000:
            self._mem_rgb[url] = None
        return np.full((256, 256, 3), fallback, dtype=np.uint8), False

    def fetch_dem_tile(self, lyr: str, z: int, tx: int, ty: int) -> np.ndarray | None:
        key = f"{lyr}/{z}/{tx}/{ty}"
        if key in self._mem_dem:
            return self._mem_dem[key]
        url = f"https://cyberjapandata.gsi.go.jp/xyz/{lyr}/{z}/{tx}/{ty}.png"
        raw = self.fetch_bytes(url, timeout=5.0)
        if raw is None:
            if len(self._mem_dem) < 16000:
                self._mem_dem[key] = None
            return None
        try:
            # PIL .convert("RGB") automatically expands 8-bit palette PNGs on flat dem1a tiles!
            rgb = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.int64)
            if rgb.shape != (256, 256, 3):
                return None
            val = (rgb[:, :, 0] << 16) + (rgb[:, :, 1] << 8) + rgb[:, :, 2]
            elev = np.where(
                val == (1 << 23),
                np.nan,
                np.where(val < (1 << 23), val * 0.01, (val - (1 << 24)) * 0.01),
            ).astype(np.float32)
            if len(self._mem_dem) < 16000:
                self._mem_dem[key] = elev
            return elev
        except Exception:
            return None

    def crop_xyz_rgb(self, url_fn, lat: float, lon: float, z: int, size: int) -> np.ndarray:
        n = 2.0**z
        fx = (lon + 180.0) / 360.0 * n
        lr = math.radians(lat)
        fy = (1.0 - math.log(math.tan(lr) + 1.0 / math.cos(lr)) / math.pi) / 2.0 * n
        gx, gy = int(round(fx * 256.0)), int(round(fy * 256.0))
        half = size // 2
        x0, x1 = gx - half, gx + half
        y0, y1 = gy - half, gy + half
        tx0, tx1 = x0 // 256, (x1 - 1) // 256
        ty0, ty1 = y0 // 256, (y1 - 1) // 256
        mos = np.full(((ty1 - ty0 + 1) * 256, (tx1 - tx0 + 1) * 256, 3), 242, dtype=np.uint8)
        for ty in range(ty0, ty1 + 1):
            for tx in range(tx0, tx1 + 1):
                tile, _ = self.fetch_rgb_tile(url_fn(z, tx, ty))
                mos[(ty - ty0) * 256 : (ty - ty0 + 1) * 256, (tx - tx0) * 256 : (tx - tx0 + 1) * 256] = tile
        ly0, lx0 = y0 - ty0 * 256, x0 - tx0 * 256
        return mos[ly0 : ly0 + size, lx0 : lx0 + size].copy()

    def crop_dem_elev(self, lyr: str, z: int, lat: float, lon: float, span_m: float) -> np.ndarray | None:
        lr = math.radians(lat)
        n = 2.0**z
        mpp = 156543.03 * math.cos(lr) / n
        px = max(32, int(round(span_m / mpp)))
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
        any_tile = False
        for ty in range(ty0, ty1 + 1):
            for tx in range(tx0, tx1 + 1):
                t = self.fetch_dem_tile(lyr, z, tx, ty)
                if t is not None:
                    any_tile = True
                    mos[(ty - ty0) * 256 : (ty - ty0 + 1) * 256, (tx - tx0) * 256 : (tx - tx0 + 1) * 256] = t
        if not any_tile:
            return None
        ly0, lx0 = y0 - ty0 * 256, x0 - tx0 * 256
        return mos[ly0 : ly0 + px, lx0 : lx0 + px].copy()


def compute_black_ink_patch(rgb_u8: np.ndarray) -> np.ndarray:
    rgb = rgb_u8.astype(np.float32) / 255.0
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    bg = gaussian_filter(lum, sigma=10.0)
    contrast = np.clip(bg - lum, 0.0, 1.0)
    chroma = np.maximum(np.abs(rgb[..., 0] - rgb[..., 2]), np.abs(rgb[..., 0] - rgb[..., 1]))
    ink = np.clip(contrast - 1.15 * np.clip(chroma - 0.08, 0.0, 0.6), 0.0, 1.0)
    return ink.astype(np.float32)


def render_rrim_and_dem_grid(
    store: TileStore,
    lat: float,
    lon: float,
    span_m: float = 300.0,
    strict_1m: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Return `(rrim_224_u8, elev_192_f32, water_192_bool, dem_tier, dem1a_valid_frac)`.

    Enforces `distance_transform_edt` `-0.45 m` water-moat fill and Chiba Red Relief (`赤色立体地図`)
    with `(176, 206, 224)` cartographic moat blue.
    """
    raw_1m = store.crop_dem_elev("dem1a_png", 17, lat, lon, span_m)
    dem1a_cov = float(np.isfinite(raw_1m).mean()) if raw_1m is not None else 0.0

    raw = None
    dem_tier = 0.0
    if raw_1m is not None and dem1a_cov >= (0.85 if strict_1m else 0.55):
        raw = raw_1m
        dem_tier = 1.0
    elif not strict_1m:
        raw_5m = store.crop_dem_elev("dem5a_png", 15, lat, lon, span_m)
        if raw_5m is not None and float(np.isfinite(raw_5m).mean()) >= 0.55:
            raw = raw_5m
            dem_tier = 0.5
        else:
            raw_10m = store.crop_dem_elev("dem_png", 14, lat, lon, span_m)
            if raw_10m is not None and float(np.isfinite(raw_10m).mean()) >= 0.50:
                raw = raw_10m
                dem_tier = 0.2

    if raw is None or not np.isfinite(raw).any():
        blank_rgb = np.full((224, 224, 3), 235, dtype=np.uint8)
        zeros_elev = np.zeros((192, 192), dtype=np.float32)
        zeros_wat = np.zeros((192, 192), dtype=bool)
        return blank_rgb, zeros_elev, zeros_wat, 0.0, dem1a_cov

    nan_mask = ~np.isfinite(raw)
    if nan_mask.any():
        idx = distance_transform_edt(nan_mask, return_distances=False, return_indices=True)
        filled = raw[tuple(idx)] - nan_mask.astype(np.float32) * 0.45
    else:
        filled = raw

    out_size = 224
    pad = 16
    n_tot = out_size + 2 * pad
    scale_rrim = n_tot / filled.shape[0]
    elev = zoom(filled, scale_rrim, order=1).astype(np.float32)
    water = zoom(nan_mask.astype(np.float32), scale_rrim, order=0) > 0.5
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
    rgb = (np.stack([val, val * (1.0 - 0.78 * sat), val * (1.0 - 0.88 * sat)], axis=-1) * 255.0).clip(0, 255).astype(
        np.uint8
    )
    w_c = water[pad : pad + out_size, pad : pad + out_size]
    if w_c.any():
        rgb[w_c] = (176, 206, 224)

    elev_192 = zoom(c_elev, 192.0 / out_size, order=1).astype(np.float32)
    wat_192 = zoom(w_c.astype(np.float32), 192.0 / out_size, order=0) > 0.5
    return rgb, elev_192, wat_192, dem_tier, dem1a_cov


# ---------------------------------------------------------------------------
# Quantitative Copperplate Map Features + 1m LiDAR Morphology Features
# ---------------------------------------------------------------------------
def build_synthetic_templates() -> dict[str, list[np.ndarray]]:
    """Build multi-scale / chiral zero-mean unit-norm synthetic templates for ⛩, 卍, 卐, 文, ⚒, ∴."""
    out: dict[str, list[np.ndarray]] = {"torii": [], "manji": [], "manji_mirror": [], "bun": [], "mine": [], "dots3": []}
    for sym_w, sym_h in ((11, 10), (13, 12), (15, 13), (17, 15)):
        ps = 20
        t = np.zeros((ps, ps), dtype=np.float32)
        c = ps // 2
        hw = min(8, sym_w // 2)
        leg_dx = max(3, int(round(sym_w * 0.29)))
        y_top = max(2, c - sym_h // 2)
        y_nuki = y_top + 3
        y_bot = min(ps - 2, y_top + sym_h)
        t[y_top : y_top + 2, c - hw : c + hw + 1] = 1.15
        t[y_nuki : y_nuki + 2, c - hw + 1 : c + hw] = 0.90
        t[y_top + 1 : y_bot, c - leg_dx - 1 : c - leg_dx + 1] = 1.0
        t[y_top + 1 : y_bot, c + leg_dx - 1 : c + leg_dx + 1] = 1.0
        t = gaussian_filter(t, 0.55)
        if (c + leg_dx - 1) > (c - leg_dx + 1) and y_bot > (y_nuki + 2):
            t[y_nuki + 2 : y_bot, c - leg_dx + 1 : c + leg_dx - 1] -= 0.85
        t = (t - t.mean()) / (t.std() + 1e-6)
        out["torii"].append(t)

    ps = 20
    manji = np.zeros((ps, ps), dtype=np.float32)
    manji[4:16, 9:11] = 1.0
    manji[9:11, 4:16] = 1.0
    manji[4:6, 4:10] = 0.95
    manji[14:16, 10:16] = 0.95
    manji[10:16, 4:6] = 0.95
    manji[4:10, 14:16] = 0.95
    manji = gaussian_filter(manji, 0.6)
    manji = (manji - manji.mean()) / (manji.std() + 1e-6)
    out["manji"].append(manji)
    out["manji_mirror"].append(manji[:, ::-1].copy())

    bun = np.zeros((ps, ps), dtype=np.float32)
    bun[3:6, 9:11] = 1.0
    bun[6:8, 4:16] = 1.1
    for i in range(9):
        r = 7 + i
        c1, c2 = 13 - i, 6 + i
        bun[r : r + 2, max(2, c1 - 1) : min(18, c1 + 1)] = 1.0
        bun[r : r + 2, max(2, c2) : min(18, c2 + 2)] = 1.0
    bun = gaussian_filter(bun, 0.6)
    bun[10:16, 4:6] -= 0.45
    bun[10:16, 14:16] -= 0.45
    bun = (bun - bun.mean()) / (bun.std() + 1e-6)
    out["bun"].append(bun)

    mine = np.zeros((ps, ps), dtype=np.float32)
    for i in range(12):
        r = 4 + i
        c1, c2 = 4 + i, 15 - i
        mine[r : r + 2, c1 : c1 + 2] = 1.0
        mine[r : r + 2, max(2, c2 - 1) : c2 + 1] = 1.0
    mine[4:8, 3:6] = 1.05
    mine[3:6, 5:8] = 0.95
    mine[4:8, 14:17] = 1.05
    mine[3:6, 12:15] = 0.95
    mine = gaussian_filter(mine, 0.6)
    mine[5:8, 8:12] -= 0.65
    mine = (mine - mine.mean()) / (mine.std() + 1e-6)
    out["mine"].append(mine)

    dots3 = np.zeros((ps, ps), dtype=np.float32)
    dots3[5:8, 9:12] = 1.0
    dots3[12:15, 5:8] = 1.0
    dots3[12:15, 13:16] = 1.0
    dots3 = gaussian_filter(dots3, 0.65)
    dots3[8:12, 8:12] -= 0.55
    dots3 = (dots3 - dots3.mean()) / (dots3.std() + 1e-6)
    out["dots3"].append(dots3)
    return out


SYNTH_TMPLS = build_synthetic_templates()


def norm_patch20(p: np.ndarray) -> np.ndarray:
    z = p - float(np.mean(p))
    return (z / (math.sqrt(float(np.sum(z * z))) + 1e-6)).astype(np.float32)


def extract_base_map_features(glyph_rgb: np.ndarray, ink64: np.ndarray, ctx_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return `(base_map_feats_36d, jitter_norm_patches_9x20x20)` from clean 64x64 glyph & 224x224 context."""
    cy, cx = 32, 32
    jit_patches = []
    best_t, best_m, best_mm, best_b, best_k, best_d3 = -1.0, -1.0, -1.0, -1.0, -1.0, -1.0

    for dy in (-2, 0, 2):
        for dx in (-2, 0, 2):
            p20 = norm_patch20(ink64[cy + dy - 10 : cy + dy + 10, cx + dx - 10 : cx + dx + 10])
            jit_patches.append(p20)

    for dy in (-2, -1, 0, 1, 2):
        for dx in (-2, -1, 0, 1, 2):
            p20 = norm_patch20(ink64[cy + dy - 10 : cy + dy + 10, cx + dx - 10 : cx + dx + 10])
            for tk in SYNTH_TMPLS["torii"]:
                best_t = max(best_t, float(np.sum(p20 * tk) / (math.sqrt(float(np.sum(tk * tk))) + 1e-6)))
            for tk in SYNTH_TMPLS["manji"]:
                best_m = max(best_m, float(np.sum(p20 * tk) / (math.sqrt(float(np.sum(tk * tk))) + 1e-6)))
            for tk in SYNTH_TMPLS["manji_mirror"]:
                best_mm = max(best_mm, float(np.sum(p20 * tk) / (math.sqrt(float(np.sum(tk * tk))) + 1e-6)))
            for tk in SYNTH_TMPLS["bun"]:
                best_b = max(best_b, float(np.sum(p20 * tk) / (math.sqrt(float(np.sum(tk * tk))) + 1e-6)))
            for tk in SYNTH_TMPLS["mine"]:
                best_k = max(best_k, float(np.sum(p20 * tk) / (math.sqrt(float(np.sum(tk * tk))) + 1e-6)))
            for tk in SYNTH_TMPLS["dots3"]:
                best_d3 = max(best_d3, float(np.sum(p20 * tk) / (math.sqrt(float(np.sum(tk * tk))) + 1e-6)))

    # Torii best-shift anatomy
    best_anat = -99.0
    best_st = (0.0,) * 11
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            cr = ink64[cy + dy - 12 : cy + dy + 12, cx + dx - 12 : cx + dx + 12]
            kasagi = float(cr[5:8, 5:19].mean())
            kasagi_cont = float(np.percentile(cr[5:8, 7:17].max(axis=0), 20))
            nuki = float(cr[8:11, 7:17].mean())
            l_leg = float(cr[9:18, 6:10].max(axis=1).mean())
            r_leg = float(cr[9:18, 14:18].max(axis=1).mean())
            doorway = float(cr[12:19, 10:14].mean())
            center_stem = float(cr[12:19, 11:13].mean())
            bot_open = float(cr[19:23, 8:16].mean())
            top_open = float(cr[1:4, 8:16].mean())
            lr_asym = float(np.mean(np.abs(cr[5:18, 5:12] - cr[5:18, 12:19][:, ::-1])))
            core_px = float((cr[5:19, 5:19] > 0.24).mean())
            sc = (
                1.1 * kasagi
                + 0.6 * kasagi_cont
                + 0.8 * min(l_leg, r_leg)
                - 1.5 * doorway
                - 1.2 * center_stem
                - 1.1 * bot_open
                - 0.9 * top_open
                - 0.8 * lr_asym
            )
            if sc > best_anat:
                best_anat = sc
                best_st = (
                    kasagi,
                    kasagi_cont,
                    nuki,
                    l_leg,
                    r_leg,
                    doorway,
                    center_stem,
                    bot_open,
                    top_open,
                    lr_asym,
                    core_px,
                )

    c20 = ink64[cy - 10 : cy + 10, cx - 10 : cx + 10]
    h_cross = float(c20[9:11, 4:16].mean())
    v_cross = float(c20[4:16, 9:11].mean())
    top_bar = float(c20[5:8, 4:16].mean())
    top_dot = float(c20[2:5, 8:12].mean())
    x_mid = float(c20[8:15, 7:13].mean())
    bot_mid = float(c20[15:19, 8:12].mean())
    bot_wings = float(0.5 * (c20[14:18, 3:7].mean() + c20[14:18, 13:17].mean()))
    pick_ul = float(c20[3:8, 3:8].mean())
    pick_ur = float(c20[3:8, 12:17].mean())
    diag1 = float(np.mean([c20[4 + i, 4 + i] for i in range(12)]))
    diag2 = float(np.mean([c20[4 + i, 15 - i] for i in range(12)]))
    lr_sym = float(-np.mean(np.abs(c20 - c20[:, ::-1])))
    rot180_sym = float(-np.mean(np.abs(c20 - c20[::-1, ::-1])))

    g_f = glyph_rgb.astype(np.float32) / 255.0
    c16 = g_f[cy - 8 : cy + 8, cx - 8 : cx + 8]
    brown_16 = float(np.mean(np.maximum(c16[..., 0] - c16[..., 2], 0.0)))
    brown_64 = float(np.mean(np.maximum(g_f[..., 0] - g_f[..., 2], 0.0)))
    blue_64 = float(np.mean(np.maximum(g_f[..., 2] - g_f[..., 0], 0.0)))
    ink_16 = float(ink64[cy - 8 : cy + 8, cx - 8 : cx + 8].mean())
    ink_36 = float(ink64[cy - 18 : cy + 18, cx - 18 : cx + 18].mean())
    ink_64_mean = float(ink64.mean())

    ctx_ink = compute_black_ink_patch(ctx_rgb)
    ink_ctx_ring = float(ctx_ink[64:160, 64:160].mean())

    feats = np.array(
        [
            best_t,
            best_m,
            best_mm,
            best_m - best_mm,
            best_b,
            best_k,
            best_d3,
            best_anat,
            *best_st,
            h_cross,
            v_cross,
            top_bar,
            top_dot,
            x_mid,
            bot_mid,
            bot_wings,
            pick_ul,
            pick_ur,
            0.5 * (diag1 + diag2),
            lr_sym,
            rot180_sym,
            brown_16,
            brown_64,
            blue_64,
            ink_16,
            ink_36 - ink_16,
            ink_64_mean,
            ink_ctx_ring,
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0), np.stack(jit_patches, axis=0)


BASE_MAP_DIM = 38
LIDAR_MORPH_DIM = 43


def compute_stamp_bank_features(
    jit_patches_query: np.ndarray,
    pos_banks: dict[str, np.ndarray],
    neg_bank: np.ndarray,
) -> np.ndarray:
    """Compute 18-d fold-clean human copperplate stamp-bank features (`N x 9 x 20 x 20` -> `N x 18`)."""
    n = jit_patches_query.shape[0]
    out = np.zeros((n, 18), dtype=np.float32)
    sym_classes = ["shrine_torii", "temple_manji", "school_bun", "mine_quarry"]
    # Negative bank max sim
    if len(neg_bank) > 0:
        # (N, 9, B_neg)
        sims_neg = np.tensordot(jit_patches_query, neg_bank, axes=([2, 3], [1, 2]))
        max_neg = sims_neg.max(axis=(1, 2))
        top3_neg = np.sort(sims_neg.max(axis=1), axis=1)[:, -min(3, len(neg_bank)) :].mean(axis=1)
    else:
        max_neg = np.zeros(n, dtype=np.float32)
        top3_neg = np.zeros(n, dtype=np.float32)
    out[:, 16] = max_neg
    out[:, 17] = top3_neg

    for idx_c, cls in enumerate(sym_classes):
        bank = pos_banks.get(cls)
        if bank is None or len(bank) == 0:
            continue
        sims = np.tensordot(jit_patches_query, bank, axes=([2, 3], [1, 2]))  # (N, 9, B_pos)
        best_per_stamp = sims.max(axis=1)  # (N, B_pos)
        s_sorted = np.sort(best_per_stamp, axis=1)
        top1 = s_sorted[:, -1]
        top3 = s_sorted[:, -min(3, len(bank)) :].mean(axis=1)
        top7 = s_sorted[:, -min(7, len(bank)) :].mean(axis=1)
        margin = top1 - max_neg
        out[:, idx_c * 4 + 0] = top1
        out[:, idx_c * 4 + 1] = top3
        out[:, idx_c * 4 + 2] = top7
        out[:, idx_c * 4 + 3] = margin
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def extract_lidar_morphology_features(
    elev_192: np.ndarray,
    water_192: np.ndarray,
    dem_tier: float,
    dem1a_cov: float,
    span_m: float = 300.0,
) -> np.ndarray:
    """Extract 38 quantitative physical 3D DEM morphology features on 300x300 m grid (`1.5625 m/px`).

    Explicitly captures:
      - Keyhole & circular Kofun (`∴`) prominence vs outer ring `r = 100-150 m` (`th_100_150`, `outer_iqr_100_150`),
        azimuthal Fourier harmonics (`m=1,2,3,4`), and `周濠` water/moat rings.
      - Sengoku `山城` (`⛫`) bailey terrace flatness (`pad_slope`), `切岸` artificial scarps (`scarp_p90`),
        `堀切` ridge-cut saddles, `土塁` rim steps, and multi-scale topographic openness.
      - Mountain shrine/temple/mine terrace & valley-incision signatures.
    """
    if dem_tier <= 0.0:
        return np.zeros(LIDAR_MORPH_DIM, dtype=np.float32)

    h, w = elev_192.shape
    cell_m = span_m / float(h)
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    rr_m = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2) * cell_m
    theta = np.arctan2(yy - cy, xx - cx)

    gy, gx = np.gradient(gaussian_filter(elev_192, 0.8), cell_m, cell_m)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))

    def ring_stats(r0: float, r1: float) -> tuple[float, float, float]:
        m = (rr_m >= r0) & (rr_m < r1)
        vals = elev_192[m]
        if vals.size == 0:
            return 0.0, 0.0, 0.0
        q25, q50, q75 = np.percentile(vals, [25, 50, 75])
        return float(q50), float(q75 - q25), float(np.percentile(vals, 90))

    z_c8, iqr_0_15, z_p90_15 = ring_stats(0.0, 15.0)
    z_20_40, iqr_20_40, _ = ring_stats(20.0, 40.0)
    z_40_70, iqr_40_70, _ = ring_stats(40.0, 70.0)
    z_70_100, iqr_70_100, _ = ring_stats(70.0, 100.0)
    z_100_148, outer_iqr_100_150, _ = ring_stats(100.0, 148.0)

    prom_20_40 = z_p90_15 - z_20_40
    prom_40_70 = z_p90_15 - z_40_70
    prom_70_100 = z_p90_15 - z_70_100
    th_100_150 = z_p90_15 - z_100_148
    kofun_gate = float(th_100_150 >= 3.0 and outer_iqr_100_150 <= 8.5 and prom_20_40 >= 1.2)

    # Moat / 周濠 depression & water rings
    wat_15_85 = float(water_192[(rr_m >= 15.0) & (rr_m <= 85.0)].mean())
    wat_40_125 = float(water_192[(rr_m >= 40.0) & (rr_m <= 125.0)].mean())
    moat_dip = float(z_100_148 - min(z_20_40, z_40_70))

    # Slope & 切岸 scarp features
    pad_sl_12 = float(np.median(slope_deg[rr_m <= 12.0]))
    pad_sl_24 = float(np.median(slope_deg[rr_m <= 24.0]))
    scarp_p90_15_45 = float(np.percentile(slope_deg[(rr_m >= 15.0) & (rr_m <= 45.0)], 90))
    scarp_p90_25_65 = float(np.percentile(slope_deg[(rr_m >= 25.0) & (rr_m <= 65.0)], 90))
    bg_sl_70_140 = float(np.median(slope_deg[(rr_m >= 70.0) & (rr_m <= 140.0)]))
    flat_contrast = bg_sl_70_140 - 1.2 * pad_sl_12
    scarp_over_pad = scarp_p90_15_45 - pad_sl_12

    # Azimuthal Fourier harmonics (m=1, 2, 3, 4) on detrended relief
    trend = gaussian_filter(elev_192, sigma=45.0 / cell_m)
    lrm = elev_192 - trend
    lrm_c = float(lrm[rr_m <= 14.0].mean())

    def harmonics(r0: float, r1: float) -> list[float]:
        m = (rr_m >= r0) & (rr_m <= r1)
        v = lrm[m]
        th = theta[m]
        norm = float(np.std(v)) + 0.35
        amps = []
        for k in (1, 2, 3, 4):
            c_k = float(np.mean(v * np.cos(k * th)))
            s_k = float(np.mean(v * np.sin(k * th)))
            amps.append(math.hypot(c_k, s_k) / norm)
        return amps

    h_inner = harmonics(12.0, 55.0)
    h_outer = harmonics(25.0, 95.0)

    # Multi-scale 8-dir openness at center disk (r_step = 8m, 22m, 48m)
    dirs = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    open_feats = []
    for rad_m in (9.0, 24.0, 48.0):
        rpx = max(2, int(round(rad_m / cell_m)))
        pos_o, neg_o = 0.0, 0.0
        z0 = float(elev_192[cy, cx])
        for dy, dx in dirs:
            d_m = math.hypot(dy, dx) * rpx * cell_m
            dz = float(elev_192[cy + dy * rpx, cx + dx * rpx]) - z0
            pos_o += math.pi / 2.0 - math.atan2(dz, d_m)
            neg_o += math.pi / 2.0 - math.atan2(-dz, d_m)
        pos_o /= 8.0
        neg_o /= 8.0
        open_feats.extend([pos_o - neg_o, pos_o])

    # Hessian principal curvatures -> 堀切 (horikiri) ridge-cut saddle & 土塁 (dorui) rim step
    sm = gaussian_filter(elev_192, sigma=4.5 / cell_m)
    zy, zx = np.gradient(sm, cell_m, cell_m)
    zyy, zyx = np.gradient(zy, cell_m, cell_m)
    zxy, zxx = np.gradient(zx, cell_m, cell_m)
    tr = zxx + zyy
    det = zxx * zyy - zxy * zyx
    disc = np.sqrt(np.maximum(0.25 * tr * tr - det, 0.0))
    k1 = 0.5 * tr + disc
    k2 = 0.5 * tr - disc
    saddle_map = np.maximum(-k1 * k2, 0.0) * (k1 > 0.002) * (k2 < -0.002)
    m_horikiri = (rr_m >= 18.0) & (rr_m <= 88.0)
    horikiri_p98 = float(np.percentile(saddle_map[m_horikiri], 98) * 1000.0)
    horikiri_cnt = float((saddle_map[m_horikiri] > 0.00018).mean() * 100.0)

    rim_14_32 = float(np.percentile(elev_192[(rr_m >= 14.0) & (rr_m <= 32.0)], 85) - np.median(elev_192[rr_m <= 9.0]))
    valley_incision = float(z_40_70 - z_c8)
    terrace_steps = float(np.std([z_c8 - z_20_40, z_20_40 - z_40_70, z_40_70 - z_70_100]))

    feats = np.array(
        [
            dem_tier,
            dem1a_cov,
            z_c8,
            prom_20_40,
            prom_40_70,
            prom_70_100,
            th_100_150,
            iqr_0_15,
            iqr_20_40,
            iqr_40_70,
            iqr_70_100,
            outer_iqr_100_150,
            kofun_gate,
            wat_15_85,
            wat_40_125,
            moat_dip,
            pad_sl_12,
            pad_sl_24,
            scarp_p90_15_45,
            scarp_p90_25_65,
            bg_sl_70_140,
            flat_contrast,
            scarp_over_pad,
            lrm_c,
            *h_inner,
            *h_outer,
            *open_feats,
            horikiri_p98,
            horikiri_cnt,
            rim_14_32,
            valley_incision,
            terrace_steps,
        ],
        dtype=np.float32,
    )
    assert feats.shape == (LIDAR_MORPH_DIM,), f"Expected {LIDAR_MORPH_DIM} lidar features, got {feats.shape}"
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


# ---------------------------------------------------------------------------
# Dual-Branch Multimodal Neural Network (`DualBranchPalimpsestNet`)
# ---------------------------------------------------------------------------
class GlyphMicroCNN(nn.Module):
    """High-resolution 4x64x64 copperplate glyph encoder preserving exact center-box stamp geometry."""

    def __init__(self, out_dim: int = 128):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )
        self.mid = nn.Sequential(
            nn.MaxPool2d(2),  # 32x32
            nn.Conv2d(64, 96, kernel_size=3, padding=1),
            nn.BatchNorm2d(96),
            nn.GELU(),
            nn.Conv2d(96, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(64 + 128 + 128, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h64 = self.stem(x)
        # Exact center 20x20 ROI pool on 64x64 feature map
        roi_center = h64[:, :, 22:42, 22:42].mean(dim=(2, 3))
        h32 = self.mid(h64)
        roi_mid = h32[:, :, 10:22, 10:22].mean(dim=(2, 3))
        glob = F.adaptive_avg_pool2d(h32, 1).flatten(1)
        return self.proj(torch.cat([roi_center, roi_mid, glob], dim=1))


def make_resnet18_encoder(out_dim: int = 192) -> nn.Module:
    m = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1)
    # Freeze very early conv1+bn1+layer1 to prevent overfitting on N=627 while fine-tuning layer2..4
    for p in list(m.conv1.parameters()) + list(m.bn1.parameters()) + list(m.layer1.parameters()):
        p.requires_grad = False
    in_f = m.fc.in_features
    m.fc = nn.Sequential(
        nn.Dropout(0.25),
        nn.Linear(in_f, out_dim),
        nn.LayerNorm(out_dim),
        nn.GELU(),
    )
    return m


class DualBranchPalimpsestNet(nn.Module):
    """Modality-Aware Dual-Branch Multimodal Detector (Branch A: Map + Branch B: 1m LiDAR RRIM)."""

    def __init__(self, d_map_tab: int, d_lidar_tab: int, n_classes: int = 6, mode: str = "dual"):
        super().__init__()
        self.mode = mode  # "dual" | "map_only" | "lidar_only"
        self.n_classes = n_classes

        if mode in ("dual", "map_only"):
            self.glyph_cnn = GlyphMicroCNN(128)
            self.ctx_cnn = make_resnet18_encoder(192)
            self.map_tab_mlp = nn.Sequential(
                nn.Linear(d_map_tab, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(128, 128),
                nn.LayerNorm(128),
                nn.GELU(),
            )
            self.map_fuse = nn.Sequential(
                nn.Linear(128 + 192 + 128, 192),
                nn.LayerNorm(192),
                nn.GELU(),
                nn.Dropout(0.25),
            )
            self.head_map = nn.Linear(192, n_classes)

        if mode in ("dual", "lidar_only"):
            self.rrim_cnn = make_resnet18_encoder(192)
            self.lidar_tab_mlp = nn.Sequential(
                nn.Linear(d_lidar_tab, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(128, 128),
                nn.LayerNorm(128),
                nn.GELU(),
            )
            self.lidar_fuse = nn.Sequential(
                nn.Linear(192 + 128, 192),
                nn.LayerNorm(192),
                nn.GELU(),
                nn.Dropout(0.25),
            )
            self.head_lidar = nn.Linear(192, n_classes)

        if mode == "dual":
            # Per-class modality gate conditioned on both embeddings + interaction + dem_tier
            self.gate_net = nn.Sequential(
                nn.Linear(192 * 3 + 2, 128),
                nn.GELU(),
                nn.Linear(128, n_classes),
                nn.Sigmoid(),
            )
            self.joint_mlp = nn.Sequential(
                nn.Linear(192 * 3, 192),
                nn.LayerNorm(192),
                nn.GELU(),
                nn.Dropout(0.25),
                nn.Linear(192, n_classes),
            )

    def forward(
        self,
        x_glyph: torch.Tensor,
        x_ctx: torch.Tensor,
        f_map: torch.Tensor,
        x_rrim: torch.Tensor,
        f_lidar: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if self.mode == "map_only":
            zm = self.map_fuse(torch.cat([self.glyph_cnn(x_glyph), self.ctx_cnn(x_ctx), self.map_tab_mlp(f_map)], dim=1))
            lm = self.head_map(zm)
            return {"logits_fused": lm, "logits_map": lm}

        if self.mode == "lidar_only":
            zl = self.lidar_fuse(torch.cat([self.rrim_cnn(x_rrim), self.lidar_tab_mlp(f_lidar)], dim=1))
            ll = self.head_lidar(zl)
            return {"logits_fused": ll, "logits_lidar": ll}

        zm = self.map_fuse(torch.cat([self.glyph_cnn(x_glyph), self.ctx_cnn(x_ctx), self.map_tab_mlp(f_map)], dim=1))
        zl = self.lidar_fuse(torch.cat([self.rrim_cnn(x_rrim), self.lidar_tab_mlp(f_lidar)], dim=1))
        lm = self.head_map(zm)
        ll = self.head_lidar(zl)

        dem_info = f_lidar[:, :2]  # [dem_tier, dem1a_cov]
        inter = zm * zl
        gate = self.gate_net(torch.cat([zm, zl, inter, dem_info], dim=1))  # (B, 6) in (0,1), higher -> more map weight
        lj = self.joint_mlp(torch.cat([zm, zl, inter], dim=1))
        logits_fused = 0.55 * lj + 0.45 * (gate * lm + (1.0 - gate) * ll)
        return {
            "logits_fused": logits_fused,
            "logits_map": lm,
            "logits_lidar": ll,
            "gate_map_weight": gate,
        }


class MultimodalDataset(Dataset):
    def __init__(
        self,
        glyph_4ch: np.ndarray,
        ctx_u8: np.ndarray,
        f_map: np.ndarray,
        rrim_u8: np.ndarray,
        f_lidar: np.ndarray,
        y: np.ndarray | None = None,
        m_fused: np.ndarray | None = None,
        m_map: np.ndarray | None = None,
        m_lidar: np.ndarray | None = None,
        augment: bool = False,
    ):
        self.glyph_4ch = glyph_4ch
        self.ctx_u8 = ctx_u8
        self.f_map = f_map
        self.rrim_u8 = rrim_u8
        self.f_lidar = f_lidar
        self.y = y
        self.m_fused = m_fused
        self.m_map = m_map
        self.m_lidar = m_lidar
        self.augment = augment

    def __len__(self) -> int:
        return len(self.glyph_4ch)

    def __getitem__(self, idx: int):
        g = self.glyph_4ch[idx].copy()  # (4, 64, 64) float32 in [0,1]
        ctx = self.ctx_u8[idx].transpose(2, 0, 1).astype(np.float32) / 255.0
        rrim = self.rrim_u8[idx].transpose(2, 0, 1).astype(np.float32) / 255.0

        if self.augment:
            # Small +-2 px translation jitter on glyph & context (preserves chirality of 卍!)
            dy = int(np.random.randint(-2, 3))
            dx = int(np.random.randint(-2, 3))
            g = np.roll(np.roll(g, dy, axis=1), dx, axis=2)
            ctx = np.roll(np.roll(ctx, dy, axis=1), dx, axis=2)
            # Mild brightness/contrast jitter
            scale_c = float(np.random.uniform(0.93, 1.07))
            g[:3] = np.clip(g[:3] * scale_c, 0.0, 1.0)
            ctx = np.clip(ctx * scale_c, 0.0, 1.0)
            # RRIM can undergo random horizontal/vertical flips since terrain relief is orientation-equivariant!
            if np.random.rand() < 0.5:
                rrim = rrim[:, :, ::-1].copy()
            if np.random.rand() < 0.5:
                rrim = rrim[:, ::-1, :].copy()

        ctx = (ctx - IMAGENET_MEAN) / IMAGENET_STD
        rrim = (rrim - IMAGENET_MEAN) / IMAGENET_STD

        item = {
            "x_glyph": torch.from_numpy(g),
            "x_ctx": torch.from_numpy(ctx),
            "f_map": torch.from_numpy(self.f_map[idx]),
            "x_rrim": torch.from_numpy(rrim),
            "f_lidar": torch.from_numpy(self.f_lidar[idx]),
        }
        if self.y is not None:
            item["y"] = torch.from_numpy(self.y[idx])
            item["m_fused"] = torch.from_numpy(self.m_fused[idx])
            item["m_map"] = torch.from_numpy(self.m_map[idx])
            item["m_lidar"] = torch.from_numpy(self.m_lidar[idx])
        return item


def masked_bce_loss(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor, pos_weight: torch.Tensor) -> torch.Tensor:
    raw = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight, reduction="none")
    denom = torch.clamp(mask.sum(), min=1.0)
    return (raw * mask).sum() / denom


def train_neural_fold(
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    glyph_4ch: np.ndarray,
    ctx_u8: np.ndarray,
    f_map_scaled: np.ndarray,
    rrim_u8: np.ndarray,
    f_lidar_scaled: np.ndarray,
    y: np.ndarray,
    m_fused: np.ndarray,
    m_map: np.ndarray,
    m_lidar: np.ndarray,
    mode: str,
    device: torch.device,
    epochs: int = 22,
) -> tuple[DualBranchPalimpsestNet, np.ndarray, np.ndarray]:
    ds_tr = MultimodalDataset(
        glyph_4ch[tr_idx],
        ctx_u8[tr_idx],
        f_map_scaled[tr_idx],
        rrim_u8[tr_idx],
        f_lidar_scaled[tr_idx],
        y[tr_idx],
        m_fused[tr_idx],
        m_map[tr_idx],
        m_lidar[tr_idx],
        augment=True,
    )
    ds_va = MultimodalDataset(
        glyph_4ch[va_idx],
        ctx_u8[va_idx],
        f_map_scaled[va_idx],
        rrim_u8[va_idx],
        f_lidar_scaled[va_idx],
        augment=False,
    )
    dl_tr = DataLoader(ds_tr, batch_size=32, shuffle=True, drop_last=False)
    dl_va = DataLoader(ds_va, batch_size=64, shuffle=False)

    pos_cnt = np.maximum((y[tr_idx] * m_fused[tr_idx]).sum(axis=0), 1.0)
    neg_cnt = np.maximum(((1.0 - y[tr_idx]) * m_fused[tr_idx]).sum(axis=0), 1.0)
    pw = torch.tensor(np.clip(np.sqrt(neg_cnt / pos_cnt), 1.0, 5.5), dtype=torch.float32, device=device)

    model = DualBranchPalimpsestNet(f_map_scaled.shape[1], f_lidar_scaled.shape[1], n_classes=6, mode=mode).to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5.5e-4, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    for _ in range(epochs):
        model.train()
        for batch in dl_tr:
            xg = batch["x_glyph"].to(device)
            xc = batch["x_ctx"].to(device)
            fm = batch["f_map"].to(device)
            xr = batch["x_rrim"].to(device)
            fl = batch["f_lidar"].to(device)
            yt = batch["y"].to(device)
            mf = batch["m_fused"].to(device)
            mm = batch["m_map"].to(device)
            ml = batch["m_lidar"].to(device)

            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                out = model(xg, xc, fm, xr, fl)
                if mode == "map_only":
                    loss = masked_bce_loss(out["logits_fused"], yt, mm, pw)
                elif mode == "lidar_only":
                    loss = masked_bce_loss(out["logits_fused"], yt, ml, pw)
                else:
                    loss = (
                        masked_bce_loss(out["logits_fused"], yt, mf, pw)
                        + 0.35 * masked_bce_loss(out["logits_map"], yt, mm, pw)
                        + 0.35 * masked_bce_loss(out["logits_lidar"], yt, ml, pw)
                    )
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        sched.step()

    model.eval()
    preds, gates = [], []
    with torch.no_grad():
        for batch in dl_va:
            out = model(
                batch["x_glyph"].to(device),
                batch["x_ctx"].to(device),
                batch["f_map"].to(device),
                batch["x_rrim"].to(device),
                batch["f_lidar"].to(device),
            )
            preds.append(torch.sigmoid(out["logits_fused"]).cpu().numpy())
            if "gate_map_weight" in out:
                gates.append(out["gate_map_weight"].cpu().numpy())
            else:
                gates.append(np.full((len(batch["x_glyph"]), 6), 1.0 if mode == "map_only" else 0.0, dtype=np.float32))
    return model, np.concatenate(preds, axis=0), np.concatenate(gates, axis=0)


def fit_tabular_specialist_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    mask_tr: np.ndarray,
    X_va: np.ndarray,
    seed: int = 42,
) -> tuple[list[tuple], np.ndarray]:
    """Fit per-class modality-masked HistGBDT + ExtraTrees ensemble and predict on validation fold."""
    models_per_cls = []
    va_probs = np.zeros((len(X_va), 6), dtype=np.float32)
    for c in range(6):
        valid = mask_tr[:, c] > 0.25
        Xc = X_tr[valid]
        yc = (y_tr[valid, c] > 0.5).astype(int)
        if len(np.unique(yc)) < 2:
            models_per_cls.append((None, None))
            continue
        hgb = HistGradientBoostingClassifier(
            max_iter=180,
            max_depth=5,
            learning_rate=0.055,
            min_samples_leaf=8,
            l2_regularization=1.5,
            random_state=seed + c,
        )
        et = ExtraTreesClassifier(
            n_estimators=260,
            max_depth=14,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=seed + 100 + c,
            n_jobs=-1,
        )
        hgb.fit(Xc, yc)
        et.fit(Xc, yc)
        p_hgb = hgb.predict_proba(X_va)[:, 1]
        p_et = et.predict_proba(X_va)[:, 1]
        va_probs[:, c] = (0.52 * p_hgb + 0.48 * p_et).astype(np.float32)
        models_per_cls.append((hgb, et))
    return models_per_cls, va_probs


def build_spatial_clusters(records: list[dict], radius_m: float = 100.0) -> np.ndarray:
    """Connected-component spatial grouping so sites within `radius_m` never split across CV folds."""
    n = len(records)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        la1, lo1 = float(records[i]["lat"]), float(records[i]["lon"])
        for j in range(i + 1, n):
            la2, lo2 = float(records[j]["lat"]), float(records[j]["lon"])
            if abs(la1 - la2) < 0.0012 and abs(lo1 - lo2) < 0.0015:
                if haversine_m(la1, lo1, la2, lo2) <= radius_m:
                    union(i, j)
    return np.array([find(i) for i in range(n)], dtype=np.int64)


def compute_metrics_table(y_true: np.ndarray, m_eval: np.ndarray, probs: np.ndarray) -> dict:
    per_class = {}
    rocs, prs, f1s = [], [], []
    for c, cls_name in enumerate(CLASSES):
        valid = m_eval[:, c] > 0.5
        yt = (y_true[valid, c] > 0.5).astype(int)
        yp = probs[valid, c]
        roc = float(roc_auc_score(yt, yp))
        ap = float(average_precision_score(yt, yp))
        prec, rec, thr = precision_recall_curve(yt, yp)
        f1_arr = 2.0 * prec * rec / np.maximum(prec + rec, 1e-8)
        best_i = int(np.argmax(f1_arr))
        best_f1 = float(f1_arr[best_i])
        best_thr = float(thr[min(best_i, max(0, len(thr) - 1))]) if len(thr) > 0 else 0.5
        per_class[cls_name] = {
            "positives": int(yt.sum()),
            "evaluated_n": int(len(yt)),
            "roc_auc": round(roc, 4),
            "pr_auc": round(ap, 4),
            "best_f1": round(best_f1, 4),
            "best_threshold": round(best_thr, 4),
        }
        rocs.append(roc)
        prs.append(ap)
        f1s.append(best_f1)

    # Also any-historic-site vs hard-negative binary detection metric across all 627 examples
    y_any = (y_true.max(axis=1) > 0.5).astype(int)
    p_any = probs.max(axis=1)
    return {
        "macro_roc_auc": round(float(np.mean(rocs)), 4),
        "macro_pr_auc": round(float(np.mean(prs)), 4),
        "macro_best_f1": round(float(np.mean(f1s)), 4),
        "any_site_vs_hard_neg_roc_auc": round(float(roc_auc_score(y_any, p_any)), 4),
        "any_site_vs_hard_neg_pr_auc": round(float(average_precision_score(y_any, p_any)), 4),
        "per_class": per_class,
    }


def extract_all_627_samples(work_dir: Path, store: TileStore) -> dict[str, np.ndarray | list]:
    cache_npz = work_dir / "dataset_627_multimodal_v1.npz"
    ds_path = work_dir / "confirmed_human_dataset.json"
    if not ds_path.exists():
        ds_path = Path(__file__).resolve().parent / "confirmed_human_dataset.json"
    ds = json.loads(ds_path.read_text())

    kj_path = work_dir / "kjmap_index.json"
    if not kj_path.exists():
        kj_path = Path("/private/var/folders/z5/6rm_mqdx6nz17tgp5kwpksb80000gn/T/opencode/kjmap_index.json")
    kj_index = json.loads(kj_path.read_text())

    records = ds["confirmed_sites"] + ds["rejected_sites"]
    n = len(records)
    print(f"[Dataset] Loaded {n} human-labeled examples ({len(ds['confirmed_sites'])} pos + {len(ds['rejected_sites'])} hard neg)", flush=True)

    if cache_npz.exists():
        z = np.load(cache_npz, allow_pickle=False)
        if len(z["y"]) == n:
            print(f"[Dataset] Loaded cached multimodal tensors from {cache_npz}", flush=True)
            return {
                "records": records,
                "glyph_4ch": z["glyph_4ch"],
                "ctx_u8": z["ctx_u8"],
                "rrim_u8": z["rrim_u8"],
                "base_map_f": z["base_map_f"],
                "jit_patches": z["jit_patches"],
                "lidar_f": z["lidar_f"],
                "y": z["y"],
                "m_fused": z["m_fused"],
                "m_map": z["m_map"],
                "m_lidar": z["m_lidar"],
            }

    def resolve_z(rf: str, ep: str) -> int:
        for e in kj_index.get(rf, []):
            if e["ep"] == ep:
                return int(e["z"])
        return 16

    def process_one(idx_rec: tuple[int, dict]):
        i, r = idx_rec
        rf = r["region_folder"]
        ep = r["epoch"]
        z_hist = resolve_z(rf, ep)
        lat, lon = float(r["lat"]), float(r["lon"])

        def kj_url(z: int, x: int, y: int) -> str:
            return f"https://ktgis.net/kjmapw/kjtilemap/{rf}/{ep}/{z}/{x}/{(1 << z) - y - 1}.png"

        if z_hist == 16:
            glyph_rgb = store.crop_xyz_rgb(kj_url, lat, lon, z=16, size=64)
            ctx_rgb = store.crop_xyz_rgb(kj_url, lat, lon, z=16, size=224)
        else:
            g32 = store.crop_xyz_rgb(kj_url, lat, lon, z=z_hist, size=32)
            glyph_rgb = zoom(g32, (2.0, 2.0, 1.0), order=1).clip(0, 255).astype(np.uint8)
            c112 = store.crop_xyz_rgb(kj_url, lat, lon, z=z_hist, size=112)
            ctx_rgb = zoom(c112, (2.0, 2.0, 1.0), order=1).clip(0, 255).astype(np.uint8)

        ink64 = compute_black_ink_patch(glyph_rgb)
        glyph_4 = np.concatenate([glyph_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0, ink64[None, :, :]], axis=0)
        base_map_f, jit_p = extract_base_map_features(glyph_rgb, ink64, ctx_rgb)

        rrim_rgb, elev_192, wat_192, dem_tier, dem1a_cov = render_rrim_and_dem_grid(
            store, lat, lon, span_m=300.0, strict_1m=False
        )
        lidar_f = extract_lidar_morphology_features(elev_192, wat_192, dem_tier, dem1a_cov, span_m=300.0)
        return i, glyph_4, ctx_rgb, rrim_rgb, base_map_f, jit_p, lidar_f

    t0 = time.time()
    glyph_4ch = np.zeros((n, 4, 64, 64), dtype=np.float32)
    ctx_u8 = np.zeros((n, 224, 224, 3), dtype=np.uint8)
    rrim_u8 = np.zeros((n, 224, 224, 3), dtype=np.uint8)
    base_map_f = np.zeros((n, BASE_MAP_DIM), dtype=np.float32)
    jit_patches = np.zeros((n, 9, 20, 20), dtype=np.float32)
    lidar_f = np.zeros((n, LIDAR_MORPH_DIM), dtype=np.float32)

    with ThreadPoolExecutor(max_workers=28) as ex:
        for done_cnt, res in enumerate(ex.map(process_one, enumerate(records)), 1):
            i, g4, cx_u, rr_u, bmf, jp, lf = res
            glyph_4ch[i] = g4
            ctx_u8[i] = cx_u
            rrim_u8[i] = rr_u
            base_map_f[i] = bmf
            jit_patches[i] = jp
            lidar_f[i] = lf
            if done_cnt % 100 == 0 or done_cnt == n:
                print(f"  extracted {done_cnt}/{n} multimodal samples ({time.time() - t0:.1f}s)", flush=True)

    # Build multi-label target Y and modality-aware supervision masks
    y = np.zeros((n, 6), dtype=np.float32)
    m_fused = np.ones((n, 6), dtype=np.float32)
    m_map = np.ones((n, 6), dtype=np.float32)
    m_lidar = np.ones((n, 6), dtype=np.float32)

    for i, r in enumerate(records):
        ev_mod = r.get("evidence_modality", "")
        if r["is_positive"]:
            c_idx = CLASS_TO_IDX[r["confirmed_class"]]
            y[i, c_idx] = 1.0
            for sec in r.get("secondary_classes") or []:
                if sec in CLASS_TO_IDX:
                    y[i, CLASS_TO_IDX[sec]] = 1.0

            # Syncretic castle-bailey shrines (城山神社): don't penalize castle_ruin head on genuine castle baileys!
            if r.get("code") in SYNCRETIC_CASTLE_SHRINE_CODES and r["confirmed_class"] == "shrine_torii":
                m_fused[i, CLASS_TO_IDX["castle_ruin"]] = 0.0
                m_lidar[i, CLASS_TO_IDX["castle_ruin"]] = 0.0

            # Modality-aware masking on Branch A (2D map): never train Branch A positive on lidar_relief-only sites
            # or unprinted forest castles/mounds lacking map ink at center!
            ink_center = float(base_map_f[i, 34])  # ink_16 mean
            if ev_mod == "lidar_relief" or (
                r["confirmed_class"] in ("castle_ruin", "burial_mound")
                and ev_mod != "map_symbol+lidar_relief"
                and ink_center < 0.032
            ):
                m_map[i, c_idx] = 0.0

            # Downweight pure flat-urban school_bun on Branch B auxiliary terrain loss
            if r["confirmed_class"] == "school_bun":
                m_lidar[i, CLASS_TO_IDX["school_bun"]] = 0.20

        # If DEM tile missing (dem_tier == 0), mask Branch B aux loss
        if lidar_f[i, 0] <= 0.0:
            m_lidar[i, :] = 0.0

    np.savez_compressed(
        cache_npz,
        glyph_4ch=glyph_4ch,
        ctx_u8=ctx_u8,
        rrim_u8=rrim_u8,
        base_map_f=base_map_f,
        jit_patches=jit_patches,
        lidar_f=lidar_f,
        y=y,
        m_fused=m_fused,
        m_map=m_map,
        m_lidar=m_lidar,
    )
    return {
        "records": records,
        "glyph_4ch": glyph_4ch,
        "ctx_u8": ctx_u8,
        "rrim_u8": rrim_u8,
        "base_map_f": base_map_f,
        "jit_patches": jit_patches,
        "lidar_f": lidar_f,
        "y": y,
        "m_fused": m_fused,
        "m_map": m_map,
        "m_lidar": m_lidar,
    }


def build_fold_stamp_banks(
    tr_idx: np.ndarray,
    records: list[dict],
    jit_patches: np.ndarray,
    m_map: np.ndarray,
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, np.ndarray]]:
    """Build fold-clean copperplate stamp banks AND K=4 empirical medoid templates for Stage-1 scanning."""
    pos_banks: dict[str, list[np.ndarray]] = {c: [] for c in ("shrine_torii", "temple_manji", "school_bun", "mine_quarry")}
    neg_list: list[np.ndarray] = []
    for i in tr_idx:
        r = records[i]
        p_center = jit_patches[i, 4]  # dy=0, dx=0 normalized 20x20 patch
        if not r["is_positive"]:
            neg_list.append(p_center)
            continue
        cls = r["confirmed_class"]
        if cls in pos_banks and m_map[i, CLASS_TO_IDX[cls]] > 0.5:
            pos_banks[cls].append(p_center)
        for sec in r.get("secondary_classes") or []:
            if sec in pos_banks:
                pos_banks[sec].append(p_center)

    pos_arrs = {k: (np.stack(v, axis=0) if v else np.zeros((0, 20, 20), dtype=np.float32)) for k, v in pos_banks.items()}
    neg_arr = np.stack(neg_list, axis=0) if neg_list else np.zeros((0, 20, 20), dtype=np.float32)

    medoids: dict[str, np.ndarray] = {}
    for cls, arr in pos_arrs.items():
        if len(arr) >= 6:
            flat = arr.reshape(len(arr), -1)
            km = KMeans(n_clusters=min(4, len(arr)), n_init=8, random_state=42).fit(flat)
            centers = km.cluster_centers_.reshape(-1, 20, 20)
            meds = np.stack([norm_patch20(c) for c in centers], axis=0)
            medoids[cls] = meds
    return pos_arrs, neg_arr, medoids


def run_training_and_evaluation(work_dir: Path) -> dict:
    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train] Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    store = TileStore(work_dir / "tile_cache")
    data = extract_all_627_samples(work_dir, store)
    records = data["records"]
    glyph_4ch = data["glyph_4ch"]
    ctx_u8 = data["ctx_u8"]
    rrim_u8 = data["rrim_u8"]
    base_map_f = data["base_map_f"]
    jit_patches = data["jit_patches"]
    lidar_f = data["lidar_f"]
    y = data["y"]
    m_fused = data["m_fused"]
    m_map = data["m_map"]
    m_lidar = data["m_lidar"]

    n = len(records)
    dem1a_cnt = int((lidar_f[:, 0] >= 0.99).sum())
    dem5a_cnt = int(((lidar_f[:, 0] >= 0.49) & (lidar_f[:, 0] < 0.99)).sum())
    print(f"[Terrain] 1m dem1a@z17 samples: {dem1a_cnt}/{n} | 5m dem5a@z15 fallback: {dem5a_cnt}/{n}", flush=True)

    # Stratification label (0 = negative, 1..6 = primary positive class) + 100m spatial groups
    strat_y = np.array([0 if not r["is_positive"] else (CLASS_TO_IDX[r["confirmed_class"]] + 1) for r in records])
    groups = build_spatial_clusters(records, radius_m=100.0)
    n_clusters = len(np.unique(groups))
    print(f"[CV] 100m spatial site clusters: {n_clusters} unique physical locations across {n} examples", flush=True)

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(sgkf.split(np.zeros(n), strat_y, groups))

    oof_branch_a = np.zeros((n, 6), dtype=np.float32)
    oof_branch_b = np.zeros((n, 6), dtype=np.float32)
    oof_naive_unmasked = np.zeros((n, 6), dtype=np.float32)
    oof_dual_neural = np.zeros((n, 6), dtype=np.float32)
    oof_dual_tabular = np.zeros((n, 6), dtype=np.float32)
    oof_gates = np.zeros((n, 6), dtype=np.float32)

    saved_fold_bundles = []
    ones_mask = np.ones_like(m_fused)

    for fold_i, (tr_idx, va_idx) in enumerate(folds):
        t_f = time.time()
        pos_banks, neg_bank, medoids = build_fold_stamp_banks(tr_idx, records, jit_patches, m_map)
        sb_tr = compute_stamp_bank_features(jit_patches[tr_idx], pos_banks, neg_bank)
        sb_va = compute_stamp_bank_features(jit_patches[va_idx], pos_banks, neg_bank)

        f_map_raw = np.zeros((n, base_map_f.shape[1] + sb_tr.shape[1]), dtype=np.float32)
        f_map_raw[tr_idx] = np.concatenate([base_map_f[tr_idx], sb_tr], axis=1)
        f_map_raw[va_idx] = np.concatenate([base_map_f[va_idx], sb_va], axis=1)

        sc_map = StandardScaler().fit(f_map_raw[tr_idx])
        sc_lid = StandardScaler().fit(lidar_f[tr_idx])
        f_map_sc = np.clip(sc_map.transform(f_map_raw).astype(np.float32), -6.0, 6.0)
        f_lid_sc = np.clip(sc_lid.transform(lidar_f).astype(np.float32), -6.0, 6.0)

        # 1. Ablation 1: Branch A (2D Historical Map Only: Neural + Map Tabular)
        _, nn_a_va, _ = train_neural_fold(
            tr_idx, va_idx, glyph_4ch, ctx_u8, f_map_sc, rrim_u8, f_lid_sc,
            y, m_fused, m_map, m_lidar, mode="map_only", device=device, epochs=20,
        )
        _, tab_a_va = fit_tabular_specialist_fold(f_map_raw[tr_idx], y[tr_idx], m_map[tr_idx], f_map_raw[va_idx], seed=10 + fold_i)
        oof_branch_a[va_idx] = 0.50 * nn_a_va + 0.50 * tab_a_va

        # 2. Ablation 2: Branch B (1m LiDAR Red-Relief + 3D DEM Morphology Only)
        _, nn_b_va, _ = train_neural_fold(
            tr_idx, va_idx, glyph_4ch, ctx_u8, f_map_sc, rrim_u8, f_lid_sc,
            y, m_fused, m_map, m_lidar, mode="lidar_only", device=device, epochs=20,
        )
        _, tab_b_va = fit_tabular_specialist_fold(lidar_f[tr_idx], y[tr_idx], m_lidar[tr_idx], lidar_f[va_idx], seed=20 + fold_i)
        oof_branch_b[va_idx] = 0.50 * nn_b_va + 0.50 * tab_b_va

        # 3. Ablation 3: Naive Unmasked Single-Target Fusion (no evidence_modality masking, map+lidar concatenated naively)
        pos_banks_unm, neg_bank_unm, _ = build_fold_stamp_banks(tr_idx, records, jit_patches, ones_mask)
        sb_tr_u = compute_stamp_bank_features(jit_patches[tr_idx], pos_banks_unm, neg_bank_unm)
        sb_va_u = compute_stamp_bank_features(jit_patches[va_idx], pos_banks_unm, neg_bank_unm)
        f_map_u = np.zeros((n, base_map_f.shape[1] + sb_tr_u.shape[1]), dtype=np.float32)
        f_map_u[tr_idx] = np.concatenate([base_map_f[tr_idx], sb_tr_u], axis=1)
        f_map_u[va_idx] = np.concatenate([base_map_f[va_idx], sb_va_u], axis=1)
        sc_map_u = StandardScaler().fit(f_map_u[tr_idx])
        f_map_u_sc = np.clip(sc_map_u.transform(f_map_u).astype(np.float32), -6.0, 6.0)
        # Single-label target ignoring secondary_classes and ignoring evidence_modality masks
        y_single = np.zeros_like(y)
        for ii, rr in enumerate(records):
            if rr["is_positive"]:
                y_single[ii, CLASS_TO_IDX[rr["confirmed_class"]]] = 1.0
        _, nn_naive_va, _ = train_neural_fold(
            tr_idx, va_idx, glyph_4ch, ctx_u8, f_map_u_sc, rrim_u8, f_lid_sc,
            y_single, ones_mask, ones_mask, ones_mask, mode="dual", device=device, epochs=20,
        )
        X_joint_u = np.concatenate([f_map_u, lidar_f], axis=1)
        _, tab_naive_va = fit_tabular_specialist_fold(
            X_joint_u[tr_idx], y_single[tr_idx], ones_mask[tr_idx], X_joint_u[va_idx], seed=30 + fold_i
        )
        oof_naive_unmasked[va_idx] = 0.50 * nn_naive_va + 0.50 * tab_naive_va

        # 4. Proposed Modality-Aware Dual-Branch Multimodal Detector
        dual_model, nn_dual_va, gate_va = train_neural_fold(
            tr_idx, va_idx, glyph_4ch, ctx_u8, f_map_sc, rrim_u8, f_lid_sc,
            y, m_fused, m_map, m_lidar, mode="dual", device=device, epochs=24,
        )
        oof_dual_neural[va_idx] = nn_dual_va
        oof_gates[va_idx] = gate_va

        # Modality-gated tabular specialist: combines Branch-A map specialist, Branch-B lidar specialist, and masked joint
        X_joint = np.concatenate([f_map_raw, lidar_f], axis=1)
        joint_tab_models, tab_joint_va = fit_tabular_specialist_fold(
            X_joint[tr_idx], y[tr_idx], m_fused[tr_idx], X_joint[va_idx], seed=40 + fold_i
        )
        map_tab_models, tab_map_va = fit_tabular_specialist_fold(
            f_map_raw[tr_idx], y[tr_idx], m_map[tr_idx], f_map_raw[va_idx], seed=50 + fold_i
        )
        lid_tab_models, tab_lid_va = fit_tabular_specialist_fold(
            lidar_f[tr_idx], y[tr_idx], m_lidar[tr_idx], lidar_f[va_idx], seed=60 + fold_i
        )
        # Modality-aware blend weights per class: symbols lean map+joint, terrain classes lean lidar+joint
        cls_w_map = np.array([0.45, 0.50, 0.55, 0.50, 0.12, 0.12], dtype=np.float32)
        cls_w_lid = np.array([0.15, 0.10, 0.05, 0.10, 0.53, 0.53], dtype=np.float32)
        cls_w_jnt = 1.0 - cls_w_map - cls_w_lid
        oof_dual_tabular[va_idx] = (
            cls_w_map[None, :] * tab_map_va + cls_w_lid[None, :] * tab_lid_va + cls_w_jnt[None, :] * tab_joint_va
        )

        saved_fold_bundles.append(
            {
                "state_dict": {k: v.cpu() for k, v in dual_model.state_dict().items()},
                "sc_map_mean": sc_map.mean_.astype(np.float32),
                "sc_map_scale": sc_map.scale_.astype(np.float32),
                "sc_lid_mean": sc_lid.mean_.astype(np.float32),
                "sc_lid_scale": sc_lid.scale_.astype(np.float32),
                "pos_banks": pos_banks,
                "neg_bank": neg_bank,
                "medoids": medoids,
                "joint_tab_models": joint_tab_models,
                "map_tab_models": map_tab_models,
                "lid_tab_models": lid_tab_models,
            }
        )
        print(f"  [Fold {fold_i + 1}/5] finished in {time.time() - t_f:.1f}s (val={len(va_idx)})", flush=True)

    # Calibrate neural + modality-gated tabular meta-blend out-of-fold via nested OOF logistic calibration per class
    oof_proposed = np.zeros((n, 6), dtype=np.float32)
    meta_weights = {}
    for c, cls_name in enumerate(CLASSES):
        # Nested out-of-fold meta-combiner so oof_proposed has ZERO in-sample fitting!
        for fold_i, (tr_idx, va_idx) in enumerate(folds):
            valid_tr = m_fused[tr_idx, c] > 0.5
            X_meta_tr = np.column_stack(
                [
                    oof_dual_neural[tr_idx[valid_tr], c],
                    oof_dual_tabular[tr_idx[valid_tr], c],
                    oof_branch_a[tr_idx[valid_tr], c],
                    oof_branch_b[tr_idx[valid_tr], c],
                ]
            )
            y_meta_tr = (y[tr_idx[valid_tr], c] > 0.5).astype(int)
            lr_meta = LogisticRegression(C=1.5)
            lr_meta.fit(X_meta_tr, y_meta_tr)
            X_meta_va = np.column_stack(
                [
                    oof_dual_neural[va_idx, c],
                    oof_dual_tabular[va_idx, c],
                    oof_branch_a[va_idx, c],
                    oof_branch_b[va_idx, c],
                ]
            )
            oof_proposed[va_idx, c] = lr_meta.predict_proba(X_meta_va)[:, 1].astype(np.float32)

        # Fit final meta-calibrator on all OOF predictions for wide-area inference
        valid_all = m_fused[:, c] > 0.5
        lr_full = LogisticRegression(C=1.5).fit(
            np.column_stack(
                [
                    oof_dual_neural[valid_all, c],
                    oof_dual_tabular[valid_all, c],
                    oof_branch_a[valid_all, c],
                    oof_branch_b[valid_all, c],
                ]
            ),
            (y[valid_all, c] > 0.5).astype(int),
        )
        meta_weights[cls_name] = {
            "coef": lr_full.coef_[0].tolist(),
            "intercept": float(lr_full.intercept_[0]),
        }

    # Evaluate all 4 ablation variants + neural-only + proposed Dual-Branch Multimodal Detector
    eval_variants = {
        "1_branch_a_map_only": compute_metrics_table(y, m_fused, oof_branch_a),
        "2_branch_b_1m_lidar_only": compute_metrics_table(y, m_fused, oof_branch_b),
        "3_naive_unmasked_fusion": compute_metrics_table(y, m_fused, oof_naive_unmasked),
        "4_dual_branch_neural_only": compute_metrics_table(y, m_fused, oof_dual_neural),
        "5_proposed_modality_aware_dual_branch": compute_metrics_table(y, m_fused, oof_proposed),
    }

    # Also evaluate specifically on the 8 explicit compound / lidar-relief R5 sites (C729, C735, C739, C740, C743, C751, C779, C783)
    special_check = []
    for i, r in enumerate(records):
        if r.get("evidence_modality") or r.get("secondary_classes"):
            c_idx = CLASS_TO_IDX[r["confirmed_class"]]
            sec_scores = {s: round(float(oof_proposed[i, CLASS_TO_IDX[s]]), 4) for s in (r.get("secondary_classes") or [])}
            special_check.append(
                {
                    "id": r["id"],
                    "site_name": r.get("site_name", ""),
                    "confirmed_class": r["confirmed_class"],
                    "secondary_classes": r.get("secondary_classes") or [],
                    "evidence_modality": r.get("evidence_modality", ""),
                    "oof_branch_a_prob": round(float(oof_branch_a[i, c_idx]), 4),
                    "oof_branch_b_prob": round(float(oof_branch_b[i, c_idx]), 4),
                    "oof_proposed_prob": round(float(oof_proposed[i, c_idx]), 4),
                    "oof_secondary_probs": sec_scores,
                }
            )

    gate_means = {
        cls_name: round(float(oof_gates[y[:, c] > 0.5, c].mean()), 4)
        for c, cls_name in enumerate(CLASSES)
    }

    report = sanitize_json(
        {
            "schema": "palimpsest_multimodal_r5_eval_v1",
            "dataset_summary": {
                "total_labeled": n,
                "confirmed_positives": int((y.max(axis=1) > 0.5).sum()),
                "confirmed_hard_negatives": int((y.max(axis=1) <= 0.5).sum()),
                "spatial_clusters_100m": n_clusters,
                "dem1a_1m_samples": dem1a_cnt,
                "positive_targets_per_class": {cls_name: int((y[:, c] > 0.5).sum()) for c, cls_name in enumerate(CLASSES)},
            },
            "learned_modality_gate_map_weights_by_class": gate_means,
            "ablation_5fold_spatial_cv": eval_variants,
            "modality_and_compound_site_audit": special_check,
            "meta_calibrator": meta_weights,
        }
    )

    out_report = work_dir / "multimodal_r5_eval_report.json"
    out_report.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))

    import pickle
    bundle_path = work_dir / "multimodal_r5_models.pkl"
    with bundle_path.open("wb") as f:
        pickle.dump(
            {
                "folds": saved_fold_bundles,
                "meta_weights": meta_weights,
                "thresholds": {
                    cls_name: eval_variants["5_proposed_modality_aware_dual_branch"]["per_class"][cls_name]["best_threshold"]
                    for cls_name in CLASSES
                },
            },
            f,
        )
    print(f"[Saved] {out_report} and {bundle_path}", flush=True)
    return report


if __name__ == "__main__":
    wdir = Path(os.environ.get("PALIM_WORKDIR", "/content/palim_r5"))
    wdir.mkdir(parents=True, exist_ok=True)
    rep = run_training_and_evaluation(wdir)
    print("=== 5-FOLD SPATIAL-GROUPED CV SUMMARY ===")
    for k, v in rep["ablation_5fold_spatial_cv"].items():
        print(
            f"  {k:40s} | Macro ROC-AUC={v['macro_roc_auc']:.4f} "
            f"| Macro PR-AUC={v['macro_pr_auc']:.4f} | Macro F1={v['macro_best_f1']:.4f} "
            f"| AnySite ROC={v['any_site_vs_hard_neg_roc_auc']:.4f}"
        )
    print("=== PROPOSED PER-CLASS METRICS ===")
    for cls_name, cm in rep["ablation_5fold_spatial_cv"]["5_proposed_modality_aware_dual_branch"]["per_class"].items():
        print(
            f"  {CLASS_ICONS[cls_name]} {cls_name:14s} (n={cm['positives']:2d}) "
            f"| ROC-AUC={cm['roc_auc']:.4f} | PR-AUC={cm['pr_auc']:.4f} | F1={cm['best_f1']:.4f}"
        )
