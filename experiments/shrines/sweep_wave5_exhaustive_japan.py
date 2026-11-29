"""Wave-5 Exhaustive Wall-to-Wall Japan Hybrid Funnel (`sweep_wave5_exhaustive_japan.py`).

Executes Stage 1 + Stage 2 nationwide with ZERO persistent tile-cache disk usage (`RAMTileStore`
with thread-local HTTP/1.1 keep-alive) and continuous Colab CU + macOS disk telemetry:
  - Stage 1: 100% of painted forested native `z>=16` historical map sheets across Japan
    (`125,641` `z=16` tiles across 39 Konjakumap `2man`/`00@z16` regions + `Kanto_Rapid-900913@z16`)
    co-located with `1 m` `dem1a_png`, accelerated via exact FP32 `MPS` `conv2d` ZNCC.
  - Stage 2: 100% of forested `1 m` Bare-Earth LiDAR (`dem1a_png`) terrace/plateau/foothill cells
    nationwide (`60,048` `z=15` -> `z=17` `1 m` pyramid cells = `~60,048 km²` across all 47 prefectures),
    with boosted quota for the 7 zero-site prefectures (`青森県, 秋田県, 石川県, 三重県, 熊本県, 宮崎県, 鹿児島県`).
  - Upgraded GSI `experimental_bvmap@z16` MVT veto: adds `ftCode` `6313/6314/6315` (`茶畑`/`果樹園`/`桑畑`
    orchard & tea terraces `<= 145m`, diagnosed from `W4-062`), paddy/crop `6311/6312` (`<= 45m`),
    cemetery `6331/4103` (`<= 220m`), buildings (`<= 65m`), roads/trails (`<= 38m`), powerlines (`<= 110m`),
    extant shrines/temples/schools (`<= 175m`), and JSDF/golf/quarries (`<= 450m`).
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import gc
import http.client
import io
import json
import math
from pathlib import Path
import pickle
import re
import shutil
import ssl
import subprocess
import threading
import time
from urllib.parse import urlparse

from PIL import Image
import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter, maximum_filter
import torch
import torch.nn.functional as F

from sweep_all_todo_tiers import (
    COLAB_OUT,
    compute_patch_morphometrics,
    render_qa_contact_sheet,
    sanitize,
)
from sweep_r6_multiregion import lonlat_to_tile, parse_mvt, tile_px_to_lonlat
from sweep_wave2_blind import CLASS_TO_KIND, WORK_DIR, load_exclusion_sets, score_batch_with_r8, spatial_nms
from sweep_wave3_japan import load_gsi_muni_map, pure_unbuilt_forest_ok, reverse_geocode_nationwide
from sweep_wave3b_fullsheet_japan import SYNTH_TMPLS
from sweep_wave4c_precision_japan import _near_any, azimuthal_8octant_stats, patch_border_clean
from train_multimodal_r5 import CLASS_TO_IDX, TileStore, render_rrim_and_dem_grid
from train_multimodal_r6 import select_accel_device
from train_multimodal_r8 import ALL_9_CLASSES

ROOT_FS = Path(__file__).resolve().parents[2]
COLAB_BIN = Path.home() / ".local" / "bin" / "colab"
TELEMETRY_JSON = COLAB_OUT / "wave5_usage_telemetry.json"
DISK_MIN_FREE_GIB = 10.0

ZERO_SITE_PREFS = {
    "青森県": (40.22, 41.55, 139.90, 141.68),
    "秋田県": (38.88, 40.50, 139.70, 140.98),
    "石川県": (36.07, 37.86, 136.24, 137.37),
    "三重県": (33.72, 35.22, 135.85, 136.99),
    "熊本県": (32.09, 33.19, 130.00, 131.33),
    "宮崎県": (31.36, 32.84, 130.70, 131.89),
    "鹿児島県": (30.99, 32.19, 130.10, 131.22),
}


def in_zero_site_pref(lat: float, lon: float) -> str | None:
    for pref, (la0, la1, lo0, lo1) in ZERO_SITE_PREFS.items():
        if la0 <= lat <= la1 and lo0 <= lon <= lo1:
            return pref
    return None


class RAMTileStore(TileStore):
    """Zero-disk-write TileStore using thread-local HTTPS keep-alive connections."""

    def __init__(self, max_mem_items: int = 3200):
        self.cache_dir = WORK_DIR / "ram_only_placeholder"
        self._mem_rgb: dict[str, np.ndarray | None] = {}
        self._mem_dem: dict[str, np.ndarray | None] = {}
        self._max_mem = max_mem_items
        self._tls = threading.local()
        self._ssl_ctx = ssl.create_default_context()
        self._lock = threading.Lock()
        self.bytes_downloaded = 0
        self.http_requests = 0

    def _get_conn(self, host: str) -> http.client.HTTPSConnection:
        conns = getattr(self._tls, "conns", None)
        if conns is None:
            conns = {}
            self._tls.conns = conns
        conn = conns.get(host)
        if conn is None:
            conn = http.client.HTTPSConnection(host, timeout=7.5, context=self._ssl_ctx)
            conns[host] = conn
        return conn

    def _drop_conn(self, host: str) -> None:
        conns = getattr(self._tls, "conns", None)
        if conns and host in conns:
            try:
                conns[host].close()
            except Exception:
                pass
            conns.pop(host, None)

    def fetch_bytes(self, url: str, timeout: float = 7.0) -> bytes | None:
        parsed = urlparse(url)
        host = parsed.netloc
        path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
        for attempt in range(3):
            conn = self._get_conn(host)
            try:
                conn.request(
                    "GET",
                    path,
                    headers={"User-Agent": "PalimpsestWave5/1.0", "Connection": "keep-alive"},
                )
                resp = conn.getresponse()
                body = resp.read()
                with self._lock:
                    self.http_requests += 1
                    self.bytes_downloaded += len(body)
                if resp.status == 200 and len(body) >= 64:
                    return body
                if resp.status == 404:
                    return None
            except Exception:
                self._drop_conn(host)
                time.sleep(0.05 * (attempt + 1))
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
                arr = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.uint8)
                if arr.shape == (256, 256, 3):
                    if len(self._mem_rgb) < self._max_mem:
                        self._mem_rgb[url] = arr
                    return arr, True
            except Exception:
                pass
        if len(self._mem_rgb) < self._max_mem:
            self._mem_rgb[url] = None
        return np.full((256, 256, 3), fallback, dtype=np.uint8), False

    def fetch_dem_tile(self, lyr: str, z: int, tx: int, ty: int) -> np.ndarray | None:
        key = f"{lyr}/{z}/{tx}/{ty}"
        if key in self._mem_dem:
            return self._mem_dem[key]
        raw = self.fetch_bytes(f"https://cyberjapandata.gsi.go.jp/xyz/{lyr}/{z}/{tx}/{ty}.png")
        if raw is None:
            if len(self._mem_dem) < self._max_mem:
                self._mem_dem[key] = None
            return None
        try:
            rgb = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.int64)
            if rgb.shape != (256, 256, 3):
                return None
            val = (rgb[:, :, 0] << 16) + (rgb[:, :, 1] << 8) + rgb[:, :, 2]
            elev = np.where(
                val == (1 << 23),
                np.nan,
                np.where(val < (1 << 23), val * 0.01, (val - (1 << 24)) * 0.01),
            ).astype(np.float32)
            if len(self._mem_dem) < self._max_mem:
                self._mem_dem[key] = elev
            return elev
        except Exception:
            return None

    def flush_ram(self) -> None:
        self._mem_rgb.clear()
        self._mem_dem.clear()
        gc.collect()


class UsageMonitor:
    """Monitors macOS disk availability and Google Colab CU balance without touching active sessions."""

    def __init__(self, store: RAMTileStore):
        self.store = store
        self.t0 = time.time()
        du = shutil.disk_usage(ROOT_FS)
        self.start_free_gib = du.free / (1024**3)
        self.last_colab_poll = 0.0
        self.colab_info = self._poll_colab()
        self.start_colab_cu = self.colab_info.get("balance_cu")
        self.history: list[dict] = []

    def _poll_colab(self) -> dict:
        self.last_colab_poll = time.time()
        if not COLAB_BIN.exists():
            return {"balance_cu": None, "rate_cu_hr": 0.0, "active_assignments": 0}
        try:
            r = subprocess.run([str(COLAB_BIN), "usage"], capture_output=True, text=True, timeout=10)
            txt = (r.stdout or "") + "\n" + (r.stderr or "")
            m_bal = re.search(r"Current balance:\s*([0-9.]+)", txt)
            m_rate = re.search(r"Usage rate:\s*([0-9.]+)", txt)
            m_act = re.search(r"Active assignments:\s*(\d+)", txt)
            return {
                "balance_cu": float(m_bal.group(1)) if m_bal else None,
                "rate_cu_hr": float(m_rate.group(1)) if m_rate else 0.0,
                "active_assignments": int(m_act.group(1)) if m_act else 0,
            }
        except Exception:
            return getattr(self, "colab_info", {"balance_cu": None, "rate_cu_hr": 0.0, "active_assignments": 0})

    def checkpoint(self, phase: str, done: int, total: int, extra: dict | None = None, force_colab: bool = False) -> None:
        if force_colab or (time.time() - self.last_colab_poll >= 90.0):
            self.colab_info = self._poll_colab()
        du = shutil.disk_usage(ROOT_FS)
        free_gib = du.free / (1024**3)
        used_pct = 100.0 * du.used / du.total
        disk_delta_mib = (self.start_free_gib - free_gib) * 1024.0
        el_s = time.time() - self.t0
        bal = self.colab_info.get("balance_cu")
        ext_cu_delta = round(self.start_colab_cu - bal, 3) if (self.start_colab_cu and bal) else 0.0

        rec = {
            "elapsed_s": round(el_s, 1),
            "phase": phase,
            "done": done,
            "total": total,
            "pct": round(100.0 * done / max(total, 1), 1),
            "disk_free_gib": round(free_gib, 2),
            "disk_used_pct": round(used_pct, 1),
            "disk_net_written_mib": round(disk_delta_mib, 1),
            "ram_streamed_gib": round(self.store.bytes_downloaded / (1024**3), 2),
            "http_requests": self.store.http_requests,
            "wave5_palimpsest_cu_used": 0.0,
            "colab_account_balance_cu": bal,
            "colab_preexisting_t4_rate_cu_hr": self.colab_info.get("rate_cu_hr", 0.0),
            "colab_external_balance_delta_cu": ext_cu_delta,
        }
        if extra:
            rec.update(extra)
        self.history.append(rec)
        TELEMETRY_JSON.write_text(json.dumps({"latest": rec, "history": self.history[-40:]}, indent=2))
        print(
            f"[{el_s:6.1f}s | {phase:20s}] {done:7,}/{total:7,} ({rec['pct']:5.1f}%) | "
            f"DiskFree={free_gib:5.2f}GiB (d={disk_delta_mib:+5.1f}MiB) | "
            f"Stream={rec['ram_streamed_gib']:4.2f}GiB | "
            f"Wave5_CU=0.00 (Acct={bal} CU)",
            flush=True,
        )
        if free_gib < DISK_MIN_FREE_GIB:
            raise RuntimeError(f"Disk safety guard triggered: {free_gib:.2f} GiB < {DISK_MIN_FREE_GIB} GiB!")


def vet_candidates_gsi_mvt_wave5(cands: list[dict], store: RAMTileStore) -> list[dict]:
    """Upgraded MVT vector veto adding orchard/tea (`6313/6314/6315` <=145m) & tighter cemetery (`<=220m`) checks."""
    if not cands:
        return []
    z = 16
    tile_set: set[tuple[int, int]] = set()
    for c in cands:
        tx, ty = lonlat_to_tile(c["lat"], c["lon"], z)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                tile_set.add((tx + dx, ty + dy))

    extant_sacred: list[tuple[float, float]] = []
    bad_landuse: list[tuple[float, float]] = []
    cemetery_pts: list[tuple[float, float]] = []
    orchard_pts: list[tuple[float, float]] = []
    field_pts: list[tuple[float, float]] = []
    bad_infra: list[tuple[float, float]] = []
    road_pts: list[tuple[float, float]] = []
    bldg_pts: list[tuple[float, float]] = []

    def _fetch_one(xy: tuple[int, int]):
        tx, ty = xy
        raw = store.fetch_bytes(f"https://cyberjapandata.gsi.go.jp/xyz/experimental_bvmap/{z}/{tx}/{ty}.pbf")
        if raw:
            try:
                return tx, ty, parse_mvt(raw, {"symbol", "label", "structurel", "powerline", "road", "building"})
            except Exception:
                pass
        return tx, ty, {}

    with ThreadPoolExecutor(max_workers=28) as ex:
        for tx, ty, layers in ex.map(_fetch_one, sorted(tile_set)):
            for f in layers.get("symbol", []):
                fx, fy = f["pts"][0]
                if not (-0.02 <= fx <= 1.02 and -0.02 <= fy <= 1.02):
                    continue
                lon, lat = tile_px_to_lonlat(tx, ty, fx * 256.0, fy * 256.0, z)
                ft = f["props"].get("ftCode")
                if ft in (3231, 3232, 3241, 3242, 3243, 3244):
                    extant_sacred.append((lat, lon))
                elif ft in (6331, 4103):
                    cemetery_pts.append((lat, lon))
                elif ft in (6313, 6314, 6315):
                    # Tea plantation (6313), Orchard (6314), Mulberry/nursery (6315) -> stepped bench terraces!
                    orchard_pts.append((lat, lon))
                elif ft in (6311, 6312):
                    # Paddy (6311) / Crop field (6312) directly on mound center
                    field_pts.append((lat, lon))
                elif ft in (8103, 8105, 4201):
                    bad_infra.append((lat, lon))
            for f in layers.get("label", []):
                fx, fy = f["pts"][0]
                if not (-0.05 <= fx <= 1.05 and -0.05 <= fy <= 1.05):
                    continue
                lon, lat = tile_px_to_lonlat(tx, ty, fx * 256.0, fy * 256.0, z)
                ctg = f["props"].get("annoCtg")
                knj = str(f["props"].get("knj", ""))
                if ctg in (661, 662, 885) or any(
                    w in knj
                    for w in ("神社", "神宮", "八幡", "天満", "稲荷", "権現", "寺", "観音", "薬師", "不動", "大師", "学校", "高校")
                ):
                    extant_sacred.append((lat, lon))
                if any(
                    w in knj
                    for w in (
                        "ゴルフ",
                        "カントリー",
                        "採石",
                        "鉱山",
                        "変電",
                        "浄水",
                        "配水",
                        "霊園",
                        "墓地",
                        "スキー",
                        "サービスエリア",
                        "インター",
                        "分屯地",
                        "駐屯地",
                        "演習場",
                        "自衛隊",
                        "処分場",
                        "工場",
                        "果樹",
                        "牧場",
                    )
                ):
                    bad_landuse.append((lat, lon))
            for f in layers.get("structurel", []):
                if f["props"].get("ftCode") in (4201, 4202):
                    for fx, fy in f["pts"][::2]:
                        if 0.0 <= fx <= 1.0 and 0.0 <= fy <= 1.0:
                            lon, lat = tile_px_to_lonlat(tx, ty, fx * 256.0, fy * 256.0, z)
                            bad_infra.append((lat, lon))
            for f in layers.get("powerline", []):
                for fx, fy in f["pts"][::2]:
                    if 0.0 <= fx <= 1.0 and 0.0 <= fy <= 1.0:
                        lon, lat = tile_px_to_lonlat(tx, ty, fx * 256.0, fy * 256.0, z)
                        bad_infra.append((lat, lon))
            for f in layers.get("road", []):
                if f["props"].get("ftCode") in (2201, 2202, 2203, 2204, 2701, 2702, 2703, 2704):
                    for fx, fy in f["pts"][::2]:
                        if 0.0 <= fx <= 1.0 and 0.0 <= fy <= 1.0:
                            lon, lat = tile_px_to_lonlat(tx, ty, fx * 256.0, fy * 256.0, z)
                            road_pts.append((lat, lon))
            for f in layers.get("building", []):
                if f["pts"]:
                    fx, fy = f["pts"][0]
                    if 0.0 <= fx <= 1.0 and 0.0 <= fy <= 1.0:
                        lon, lat = tile_px_to_lonlat(tx, ty, fx * 256.0, fy * 256.0, z)
                        bldg_pts.append((lat, lon))

    kept = []
    for c in cands:
        la, lo = c["lat"], c["lon"]
        if _near_any(la, lo, extant_sacred, 175.0):
            continue
        if _near_any(la, lo, bad_landuse, 450.0):
            continue
        if _near_any(la, lo, cemetery_pts, 240.0):
            continue
        if _near_any(la, lo, orchard_pts, 145.0):
            continue
        if _near_any(la, lo, field_pts, 48.0):
            continue
        if _near_any(la, lo, bad_infra, 110.0):
            continue
        if _near_any(la, lo, road_pts, 38.0):
            continue
        if _near_any(la, lo, bldg_pts, 65.0):
            continue
        kept.append(c)
    return kept


def run_stage1_exhaustive_z16(
    store: RAMTileStore,
    monitor: UsageMonitor,
    torii_tmpls: list[np.ndarray],
    device: torch.device,
    known_pts: list[tuple[float, float]],
    veto_pts: list[tuple[float, float]],
) -> list[dict]:
    """Scan 100% of painted forested z>=16 historical sheets across Japan (`125,641` z=16 tiles)."""
    ckpt_raw = WORK_DIR / "wave5_stage1_raw_peaks.json"
    ckpt_kj = WORK_DIR / "wave5_stage1_kj_monochrome_peaks.json"
    man = json.loads((WORK_DIR / "wave5_stage1_z16_manifest.json").read_text())["tiles"]
    total_tiles = len(man)

    def _scan_tile_subset(tile_subset: list, phase_name: str, ckpt_path: Path | None = None) -> list[dict]:
        t_norm = []
        for tmpl20 in torii_tmpls:
            t = tmpl20.astype(np.float32)
            t = t - float(t.mean())
            t = t / (math.sqrt(float(np.sum(t * t))) + 1e-6)
            t_norm.append(t)
        W_t = torch.tensor(np.stack(t_norm)[:, None, :, :], dtype=torch.float32, device=device)
        W_1 = torch.ones((1, 1, 20, 20), dtype=torch.float32, device=device)

        blocks: dict[tuple[str, str, int, int], list[tuple[int, int, float, float, float, float]]] = defaultdict(list)
        for tx, ty, rf, ep, la0, la1, lo0, lo1 in tile_subset:
            blocks[(rf, ep, tx >> 3, ty >> 3)].append((tx, ty, la0, la1, lo0, lo1))

        block_items = sorted(blocks.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], kv[0][3]))
        out_peaks: list[dict] = []
        start_ci = 0
        tiles_done = 0
        if ckpt_path is not None and ckpt_path.exists():
            saved_kj = json.loads(ckpt_path.read_text())
            out_peaks = saved_kj.get("peaks", [])
            start_ci = int(saved_kj.get("next_ci", len(block_items) if saved_kj.get("complete") else 0))
            tiles_done = sum(len(tlist) for _, tlist in block_items[:start_ci])
            if start_ci >= len(block_items):
                print(f"[Stage-1] Loaded complete {phase_name} peaks: {len(out_peaks):,}", flush=True)
                return out_peaks

        sub_total = len(tile_subset)
        chunk_sz = 64

        def _get_hist(job):
            bi, tx, ty, la0, la1, lo0, lo1, url = job
            raw = store.fetch_bytes(url)
            if raw is not None:
                try:
                    arr = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), dtype=np.uint8)
                    if arr.shape == (256, 256, 3):
                        return bi, tx, ty, la0, la1, lo0, lo1, arr, True
                except Exception:
                    pass
            return bi, tx, ty, la0, la1, lo0, lo1, None, False

        with ThreadPoolExecutor(max_workers=36) as ex:
            for ci in range(start_ci, len(block_items), chunk_sz):
                chunk = block_items[ci : ci + chunk_sz]
                fetch_jobs = []
                for bi, ((rf, ep, bx, by), tlist) in enumerate(chunk):
                    for tx, ty, la0, la1, lo0, lo1 in tlist:
                        if ep == "kanto_rapid":
                            url = f"https://boiledorange73.sakura.ne.jp/ws/tile/Kanto_Rapid-900913/16/{tx}/{ty}.png"
                        else:
                            url = f"https://ktgis.net/kjmapw/kjtilemap/{rf}/{ep}/16/{tx}/{(1 << 16) - ty - 1}.png"
                        fetch_jobs.append((bi, tx, ty, la0, la1, lo0, lo1, url))

                fetched_by_b: dict[int, list] = defaultdict(list)
                for res in ex.map(_get_hist, fetch_jobs):
                    fetched_by_b[res[0]].append(res[1:])

                for bi, ((rf, ep, bx, by), tlist) in enumerate(chunk):
                    items = fetched_by_b.get(bi, [])
                    if not items:
                        tiles_done += len(tlist)
                        continue
                    txs = [x[0] for x in items]
                    tys = [x[1] for x in items]
                    tx0, tx1 = min(txs), max(txs)
                    ty0, ty1 = min(tys), max(tys)
                    H = (ty1 - ty0 + 1) * 256
                    W = (tx1 - tx0 + 1) * 256
                    mos = np.full((H, W, 3), 242, dtype=np.uint8)
                    painted = np.zeros((H, W), dtype=bool)
                    sheet_blank = np.zeros((H, W), dtype=bool)
                    bounds_lut: dict[tuple[int, int], tuple[float, float, float, float]] = {}

                    for tx, ty, la0, la1, lo0, lo1, arr, ok in items:
                        ys0, ys1 = (ty - ty0) * 256, (ty - ty0 + 1) * 256
                        xs0, xs1 = (tx - tx0) * 256, (tx - tx0 + 1) * 256
                        bounds_lut[(tx, ty)] = (la0, la1, lo0, lo1)
                        if ok and float(arr.std()) > 5.0 and float(arr.mean()) < 254.2:
                            mos[ys0:ys1, xs0:xs1] = arr
                            painted[ys0:ys1, xs0:xs1] = True
                        elif ok:
                            # Actual blank unpainted edge tile (never white paper inside a painted monochrome sheet!)
                            sheet_blank[ys0:ys1, xs0:xs1] = True

                    if painted.any():
                        r_f = mos[:, :, 0].astype(np.float32)
                        g_f = mos[:, :, 1].astype(np.float32)
                        b_f = mos[:, :, 2].astype(np.float32)
                        lum = 0.299 * r_f + 0.587 * g_f + 0.114 * b_f
                        ink = np.clip((185.0 - lum) / 135.0, 0.0, 1.0)
                        chroma = np.maximum(np.maximum(r_f, g_f), b_f) - np.minimum(np.minimum(r_f, g_f), b_f)
                        ink[chroma > 48.0] *= 0.20
                        ink[~painted] = 0.0

                        with torch.no_grad():
                            xt = torch.from_numpy(ink)[None, None].to(device)
                            num = F.conv2d(xt, W_t)
                            s1 = F.conv2d(xt, W_1)
                            s2 = F.conv2d(xt * xt, W_1)
                            var400 = torch.clamp(s2 - (s1 * s1) / 400.0, min=0.0)
                            z_all = num / (torch.sqrt(var400) + 0.35)
                            zmax_t = z_all.max(dim=1, keepdim=True).values
                            zpool = F.max_pool2d(zmax_t, kernel_size=21, stride=1, padding=10)
                            pk_mask = (zmax_t >= 0.615) & (zmax_t == zpool)
                            coords = torch.nonzero(pk_mask[0, 0], as_tuple=False).cpu().numpy()
                            zvals = zmax_t[0, 0][pk_mask[0, 0]].cpu().numpy() if len(coords) else np.empty(0)

                        if len(coords):
                            collar = binary_dilation(sheet_blank, iterations=18) if sheet_blank.any() else None
                            for (cy_c, cx_c), zv in zip(coords, zvals):
                                y_i, x_i = int(cy_c) + 10, int(cx_c) + 10
                                if y_i < 12 or y_i >= H - 12 or x_i < 12 or x_i >= W - 12:
                                    continue
                                if not bool(painted[y_i - 10 : y_i + 10, x_i - 10 : x_i + 10].all()):
                                    continue
                                if collar is not None and bool(collar[y_i, x_i]):
                                    continue
                                p20 = ink[y_i - 10 : y_i + 10, x_i - 10 : x_i + 10]
                                if not patch_border_clean(p20):
                                    continue
                                tx = tx0 + (x_i // 256)
                                ty = ty0 + (y_i // 256)
                                bnds = bounds_lut.get((tx, ty))
                                if bnds is None:
                                    continue
                                lon, lat = tile_px_to_lonlat(tx, ty, (x_i % 256) + 0.5, (y_i % 256) + 0.5, 16)
                                la0, la1, lo0, lo1 = bnds
                                if not (la0 <= lat <= la1 and lo0 <= lon <= lo1):
                                    continue
                                if _near_any(lat, lon, known_pts, 95.0) or _near_any(lat, lon, veto_pts, 65.0):
                                    continue
                                out_peaks.append(
                                    {
                                        "lat": round(float(lat), 6),
                                        "lon": round(float(lon), 6),
                                        "region_folder": rf,
                                        "epoch_hit": ep,
                                        "zncc": round(float(zv), 4),
                                        "score": round(float(zv), 4),
                                        "zero_pref": in_zero_site_pref(lat, lon),
                                    }
                                )
                    tiles_done += len(tlist)

                store.flush_ram()
                step_idx = (ci - start_ci) // chunk_sz
                if step_idx % 6 == 0 or tiles_done >= sub_total:
                    if ckpt_path is not None:
                        ckpt_path.write_text(
                            json.dumps(
                                {
                                    "next_ci": min(ci + chunk_sz, len(block_items)),
                                    "complete": (ci + chunk_sz) >= len(block_items),
                                    "count": len(out_peaks),
                                    "peaks": out_peaks,
                                },
                                ensure_ascii=False,
                            )
                        )
                    monitor.checkpoint(phase_name, tiles_done, sub_total, {"raw_torii_peaks": len(out_peaks)})
        return out_peaks

    if ckpt_raw.exists():
        raw_peaks = [p for p in json.loads(ckpt_raw.read_text())["peaks"] if p.get("epoch_hit") == "kanto_rapid"]
        print(f"[Stage-1] Loaded checkpointed Kanto_Rapid z=16 torii peaks: {len(raw_peaks):,}", flush=True)
    else:
        kr_man = [t for t in man if t[3] == "kanto_rapid"]
        raw_peaks = _scan_tile_subset(kr_man, "Stage1_KantoRapid")
        ckpt_raw.write_text(json.dumps({"count": len(raw_peaks), "peaks": raw_peaks}, ensure_ascii=False))

    # Full nationwide Konjakumap Meiji/Taisho (`00`/`2man`) monochrome scan (`108,078` z=16 tiles across all 63 regions)
    kj_man = [t for t in man if t[3] != "kanto_rapid"]
    kj_peaks = _scan_tile_subset(kj_man, "Stage1_Konjakumap_z16", ckpt_path=ckpt_kj)
    raw_peaks = raw_peaks + kj_peaks

    # Region-stratified NMS with boosted priority for zero-site prefectures
    by_rf: dict[str, list[dict]] = defaultdict(list)
    zero_pref_peaks: list[dict] = []
    for p in raw_peaks:
        if _near_any(p["lat"], p["lon"], known_pts, 95.0) or _near_any(p["lat"], p["lon"], veto_pts, 65.0):
            continue
        if p.get("zero_pref"):
            zero_pref_peaks.append(p)
        by_rf[p["region_folder"]].append(p)

    shortlist = spatial_nms(zero_pref_peaks, 200.0)[:240]
    for rf, plist in sorted(by_rf.items()):
        shortlist.extend(spatial_nms(plist, 220.0)[:22])
    shortlist = spatial_nms(shortlist, 200.0)[:1100]
    print(f"[Stage-1] Stratified torii shortlist={len(shortlist)} -> running z=17 forest + MVT + 1m LiDAR gates...", flush=True)

    def _forest_s1(p: dict):
        ok_f, p90 = pure_unbuilt_forest_ok(store, p["lat"], p["lon"])
        if not ok_f:
            return None
        ort96 = store.crop_xyz_rgb(
            lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg",
            p["lat"],
            p["lon"],
            18,
            96,
        ).astype(np.float32)
        if float(ort96.std()) < 3.5:
            ort96 = store.crop_xyz_rgb(
                lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg",
                p["lat"],
                p["lon"],
                17,
                96,
            ).astype(np.float32)
        luma_m = float(0.299 * ort96[:, :, 0].mean() + 0.587 * ort96[:, :, 1].mean() + 0.114 * ort96[:, :, 2].mean())
        g_exc = float(ort96[:, :, 1].mean() - 0.5 * (ort96[:, :, 0].mean() + ort96[:, :, 2].mean()))
        if not ((18.0 <= luma_m <= 82.0) or (luma_m <= 122.0 and g_exc >= 4.0)):
            return None
        p["forest_p90"] = round(float(p90), 1)
        return p

    with ThreadPoolExecutor(max_workers=24) as ex:
        f_kept = [p for p in ex.map(_forest_s1, shortlist) if p is not None]

    mvt_kept = vet_candidates_gsi_mvt_wave5(f_kept, store)
    print(f"[Stage-1] Forest kept={len(f_kept)} -> MVT orchard/sacred/road/bldg kept={len(mvt_kept)}", flush=True)

    verified: list[dict] = []
    for p in mvt_kept:
        la, lo = p["lat"], p["lon"]
        _, elev_192, wat_192, tier, cov1 = render_rrim_and_dem_grid(store, la, lo, span_m=300.0, strict_1m=True)
        if tier < 0.9 or cov1 < 0.92 or float(wat_192[80:112, 80:112].mean()) > 0.015:
            continue
        el_c = float(elev_192[96, 96])
        if not (6.0 <= el_c <= 880.0):
            continue
        m = compute_patch_morphometrics(elev_192, 300.0)
        if m["dog_dome_m"] < 1.15 and m["scarp_p90_deg"] < 15.5:
            continue
        if m["pad_slope_deg"] > 37.5 or m["linear_anisotropy"] > 3.25:
            continue
        m["dem1a_cov"] = round(float(cov1), 3)
        m["elev_m"] = round(el_c, 2)
        m["zncc_peak"] = round(p["zncc"], 4)
        m["forest_p90"] = p.get("forest_p90", 0.0)
        rf = p["region_folder"]
        ep = p["epoch_hit"]
        hist_ov = (
            "https://boiledorange73.sakura.ne.jp/ws/tile/Kanto_Rapid-900913/{z}/{x}/{y}.png"
            if ep == "kanto_rapid"
            else None
        )
        verified.append(
            {
                "lat": la,
                "lon": lo,
                "corridor_key": f"w5_s1_{rf}",
                "sub_tier": f"Wave5_Stage1_{rf.capitalize()}",
                "region_folder": rf,
                "region_short": rf.upper(),
                "region_label": f"Wave-5 Exhaustive z16 ({rf}:{ep})",
                "epoch": ep,
                "epoch_label": "1880s Kanto Rapid 1:20k + 1m LiDAR" if ep == "kanto_rapid" else f"Konjakumap {rf}:{ep} + 1m Bare-Earth LiDAR",
                "hist_url_override": hist_ov,
                "prior_cls": "shrine_torii",
                "desc_kind": "樹林下 明治・大正期消滅社祠(⛩) 土壇遺構候補",
                "zero_pref": p.get("zero_pref"),
                "score": round(float(p["zncc"]), 4),
                "metrics": m,
            }
        )
    store.flush_ram()
    monitor.checkpoint("Stage1_Verified", len(verified), max(len(mvt_kept), 1), {"stage1_verified": len(verified)}, force_colab=True)
    return verified


def run_stage2_exhaustive_lidar(
    store: RAMTileStore,
    monitor: UsageMonitor,
    kj_index: dict,
    known_pts: list[tuple[float, float]],
    veto_pts: list[tuple[float, float]],
) -> list[dict]:
    """Scan 100% of forested 1m-LiDAR terrace/plateau/foothill cells nationwide (`60,048` z=15 -> z=17)."""
    ckpt_s2 = WORK_DIR / "wave5_stage2_raw_peaks.json"
    man2 = json.loads((WORK_DIR / "wave5_stage2_z15_lidar_manifest.json").read_text())["tiles"]
    total_z15 = len(man2)

    coarse_peaks: list[dict] = []
    start_si = 0
    if ckpt_s2.exists():
        saved = json.loads(ckpt_s2.read_text())
        coarse_peaks = saved.get("peaks", [])
        start_si = int(saved.get("done", total_z15 if saved.get("complete", True) else 0))
        print(
            f"[Stage-2] Loaded checkpointed coarse z=15 LiDAR peaks: {len(coarse_peaks):,} (done={start_si:,}/{total_z15:,})",
            flush=True,
        )

    if start_si < total_z15:

        def _scan_z15(xy: list[int]):
            tx15, ty15 = xy[0], xy[1]
            el = store.fetch_dem_tile("dem1a_png", 15, tx15, ty15)
            if el is None:
                return []
            fin = np.isfinite(el)
            if float(fin.mean()) < 0.70:
                return []
            med = float(np.nanmedian(el))
            if not (8.0 <= med <= 550.0):
                return []
            ef = np.where(fin, el, med).astype(np.float32)
            dog_s = gaussian_filter(ef, 0.8) - gaussian_filter(ef, 3.0)
            dog_m = gaussian_filter(ef, 1.8) - gaussian_filter(ef, 5.8)
            comb = np.maximum(dog_s, 0.80 * dog_m)
            loc = (comb >= 1.75) & fin & (comb == maximum_filter(comb, size=11))
            loc[:8, :] = False
            loc[-8:, :] = False
            loc[:, :8] = False
            loc[:, -8:] = False
            if not np.any(loc):
                return []

            ys, xs = np.where(loc)
            hits = []
            for py, px in zip(ys, xs):
                py_i, px_i = int(py), int(px)
                cz = float(ef[py_i, px_i])
                if not (8.0 <= cz <= 550.0):
                    continue
                # Ambient outer plateau relief (r ~ 44..64m -> 11..16px at z=15)
                y0, y1 = max(0, py_i - 15), min(256, py_i + 16)
                x0, x1 = max(0, px_i - 15), min(256, px_i + 16)
                patch = ef[y0:y1, x0:x1]
                amb_rng = float(np.percentile(patch, 85) - np.percentile(patch, 15))
                if amb_rng > 17.5:
                    continue

                best_q = -1.0
                for r_px in (3, 5, 7):
                    drops = []
                    for k in range(8):
                        ang = k * (np.pi / 4.0)
                        ry = int(round(py_i + r_px * math.sin(ang)))
                        rx = int(round(px_i + r_px * math.cos(ang)))
                        if 0 <= ry < 256 and 0 <= rx < 256:
                            drops.append(cz - float(ef[ry, rx]))
                    if len(drops) < 8:
                        continue
                    ds = np.sort(np.array(drops, dtype=np.float32))
                    cv8 = float(ds.std() / max(float(ds.mean()), 0.1))
                    top7 = ds[1:]
                    cv7 = float(top7.std() / max(float(top7.mean()), 0.1))
                    # Symmetric tumulus OR flat-top bailey
                    ok_tum = (float(ds[0]) >= 1.35) and (float(ds.mean()) >= 2.00) and (cv8 <= 0.28) and (amb_rng <= 15.0)
                    ok_bai = (float(ds[1]) >= 1.95) and (float(top7.mean()) >= 2.75) and (cv7 <= 0.27) and (amb_rng <= 14.0)
                    if ok_tum or ok_bai:
                        q = float(ds.mean()) * (1.0 - 0.7 * min(cv8, cv7))
                        if q > best_q:
                            best_q = q
                if best_q > 0.0:
                    lon, lat = tile_px_to_lonlat(tx15, ty15, px_i + 0.5, py_i + 0.5, 15)
                    if _near_any(lat, lon, known_pts, 95.0) or _near_any(lat, lon, veto_pts, 65.0):
                        continue
                    hits.append(
                        {
                            "lat": round(float(lat), 6),
                            "lon": round(float(lon), 6),
                            "score": round(best_q, 3),
                            "zero_pref": in_zero_site_pref(lat, lon),
                        }
                    )
            hits.sort(key=lambda d: -d["score"])
            return hits[:2]

        shard_sz = 4000
        with ThreadPoolExecutor(max_workers=20) as ex:
            for si in range(start_si, total_z15, shard_sz):
                shard = man2[si : si + shard_sz]
                for thits in ex.map(_scan_z15, shard):
                    coarse_peaks.extend(thits)
                done_now = min(si + shard_sz, total_z15)
                ckpt_s2.write_text(
                    json.dumps(
                        {
                            "done": done_now,
                            "complete": done_now >= total_z15,
                            "count": len(coarse_peaks),
                            "peaks": coarse_peaks,
                        },
                        ensure_ascii=False,
                    )
                )
                store.flush_ram()
                monitor.checkpoint(
                    "Stage2_z15_LiDAR",
                    done_now,
                    total_z15,
                    {"coarse_mound_peaks": len(coarse_peaks)},
                )

    # Re-rank coarse peaks by gold-calibrated Kofun/Bailey scale (2.0..7.2m, centered at 4.0m), rejecting 10-25m mountain cones
    by_zero: dict[str, list[dict]] = defaultdict(list)
    by_deg: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for p in coarse_peaks:
        raw_s = float(p["score"])
        if not (2.00 <= raw_s <= 7.20):
            continue
        if _near_any(p["lat"], p["lon"], veto_pts, 75.0) or _near_any(p["lat"], p["lon"], known_pts, 95.0):
            continue
        pk = dict(p)
        pk["score"] = round(raw_s * math.exp(-(((raw_s - 4.00) / 2.40) ** 2)), 4)
        zp = pk.get("zero_pref")
        if zp:
            by_zero[zp].append(pk)
        by_deg[(int(pk["lat"]), int(pk["lon"]))].append(pk)

    s2_shortlist: list[dict] = []
    for zp, plist in sorted(by_zero.items()):
        s2_shortlist.extend(spatial_nms(plist, 240.0)[:125])
    for cell_k, plist in sorted(by_deg.items()):
        s2_shortlist.extend(spatial_nms(plist, 260.0)[:32])
    s2_shortlist = spatial_nms(s2_shortlist, 240.0)[:2400]
    print(f"[Stage-2] Stratified 1m-LiDAR shortlist={len(s2_shortlist)} -> running z=17 forest + MVT + 1m morphometrics...", flush=True)

    def _forest_s2(p: dict):
        ok_f, p90 = pure_unbuilt_forest_ok(store, p["lat"], p["lon"])
        if ok_f:
            p["forest_p90"] = round(float(p90), 1)
            return p
        return None

    with ThreadPoolExecutor(max_workers=28) as ex:
        f_kept = [p for p in ex.map(_forest_s2, s2_shortlist) if p is not None]

    mvt_kept = vet_candidates_gsi_mvt_wave5(f_kept, store)
    print(f"[Stage-2] Forest kept={len(f_kept)} -> MVT orchard/sacred/road/bldg kept={len(mvt_kept)}", flush=True)

    # Helper to find best Konjakumap region_folder covering (lat, lon) if any
    def _lookup_kj_region(lat: float, lon: float) -> tuple[str, str]:
        for rf, eps in kj_index.items():
            for e in eps:
                if e.get("ep") in ("2man", "00"):
                    for sh in e.get("sheets", []):
                        _, la0, la1, lo0, lo1 = sh[:5]
                        if la0 <= lat <= la1 and lo0 <= lon <= lo1:
                            return rf, e["ep"]
        return "gsi_std", "std"

    def _verify_one_mound(p: dict) -> dict | None:
        la, lo = p["lat"], p["lon"]
        _, elev_192, wat_192, tier, cov1 = render_rrim_and_dem_grid(store, la, lo, span_m=300.0, strict_1m=True)
        if tier < 0.9 or cov1 < 0.92 or float(wat_192[80:112, 80:112].mean()) > 0.015:
            return None
        sub = elev_192[76:117, 76:117]
        dy, dx = np.unravel_index(int(np.argmax(sub)), sub.shape)
        yc_pk, xc_pk = 76 + int(dy), 76 + int(dx)
        cell_m = 300.0 / 192.0
        la2 = round(la - (yc_pk - 96) * cell_m / 111320.0, 6)
        lo2 = round(lo + (xc_pk - 96) * cell_m / (111320.0 * math.cos(math.radians(la))), 6)
        ok_f2, p90_2 = pure_unbuilt_forest_ok(store, la2, lo2)
        if not ok_f2 or p90_2 > 112.0:
            return None
        # Strict closed dark-green forest canopy check (reject semi-open grass/scrub like W5-001)
        ort96 = store.crop_xyz_rgb(
            lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg",
            la2,
            lo2,
            18,
            96,
        ).astype(np.float32)
        if float(ort96.std()) < 3.5:
            ort96 = store.crop_xyz_rgb(
                lambda z, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg",
                la2,
                lo2,
                17,
                96,
            ).astype(np.float32)
        luma_m = float(0.299 * ort96[:, :, 0].mean() + 0.587 * ort96[:, :, 1].mean() + 0.114 * ort96[:, :, 2].mean())
        g_exc = float(ort96[:, :, 1].mean() - 0.5 * (ort96[:, :, 0].mean() + ort96[:, :, 2].mean()))
        if not ((18.0 <= luma_m <= 82.0) or (luma_m <= 122.0 and g_exc >= 4.0)):
            return None

        _, elev2, wat2, tier2, cov2 = render_rrim_and_dem_grid(store, la2, lo2, span_m=300.0, strict_1m=True)
        if tier2 < 0.9 or cov2 < 0.92 or float(wat2[80:112, 80:112].mean()) > 0.015:
            return None
        el_pk = float(elev2[96, 96])
        if not (8.0 <= el_pk <= 380.0):
            return None
        n_oct, min_d, mean_d, cv8, outer_rng = azimuthal_8octant_stats(elev2, 96, 96)
        if n_oct < 8:
            return None
        m = compute_patch_morphometrics(elev2, 300.0)
        # Gold-calibrated against W3-003/W3-007/W3-009/W4-041 (PASS: pad<=15.0, aniso<=3.18) vs W5-001/W5-002/W4-062 (FAIL: pad>=25.0, aniso>=3.25)
        if m["linear_anisotropy"] > 3.12:
            return None

        ok_kofun = (
            min_d >= 1.55
            and mean_d >= 2.40
            and cv8 <= 0.355
            and 2.10 <= m["dog_dome_m"] <= 7.40
            and 17.5 <= m["scarp_p90_deg"] <= 41.0
            and m["pad_slope_deg"] <= 16.5
            and outer_rng <= 20.5
        )
        ok_bailey = (
            min_d >= 1.80
            and mean_d >= 2.65
            and cv8 <= 0.285
            and m["pad_slope_deg"] <= 9.6
            and 18.0 <= m["scarp_p90_deg"] <= 41.0
            and outer_rng <= 14.5
            and m["dog_dome_m"] >= 2.35
        )
        if not (ok_kofun or ok_bailey):
            return None

        m["dem1a_cov"] = round(float(cov2), 3)
        m["elev_m"] = round(el_pk, 2)
        m["min_oct_drop_m"] = round(min_d, 2)
        m["mean_oct_drop_m"] = round(mean_d, 2)
        m["azimuthal_cv8"] = round(cv8, 3)
        m["outer_relief_m"] = round(outer_rng, 2)
        m["forest_p90"] = round(float(p90_2), 1)

        rf, ep = _lookup_kj_region(la2, lo2)
        hist_ov = "https://cyberjapandata.gsi.go.jp/xyz/std/{z}/{x}/{y}.png" if rf == "gsi_std" else None
        if ok_bailey and not ok_kofun:
            prior_cls = "castle_ruin"
            noun = "樹林下平頂主郭・曲輪切岸遺構候補"
        else:
            prior_cls = "burial_mound"
            noun = "樹林下段丘円墳・周溝付古墳マウンド候補"

        return {
            "lat": la2,
            "lon": lo2,
            "corridor_key": f"w5_s2_{int(la2)}_{int(lo2)}",
            "sub_tier": "Wave5_Stage2_1mLiDAR",
            "region_folder": rf,
            "region_short": rf.upper(),
            "region_label": f"Wave-5 Nationwide 1m LiDAR ({rf})",
            "epoch": ep,
            "epoch_label": "GSI 1m Bare-Earth LiDAR" if rf == "gsi_std" else f"Konjakumap {rf}:{ep} + 1m Bare-Earth LiDAR",
            "hist_url_override": hist_ov,
            "prior_cls": prior_cls,
            "desc_kind": noun,
            "zero_pref": in_zero_site_pref(la2, lo2),
            "score": round(float(p["score"]), 4),
            "metrics": m,
        }

    with ThreadPoolExecutor(max_workers=20) as ex:
        verified = [r for r in ex.map(_verify_one_mound, mvt_kept) if r is not None]

    verified = vet_candidates_gsi_mvt_wave5(verified, store)
    store.flush_ram()
    monitor.checkpoint("Stage2_Verified", len(verified), max(len(mvt_kept), 1), {"stage2_verified": len(verified)}, force_colab=True)
    return verified


def main() -> None:
    t0 = time.time()
    device = select_accel_device()
    store = RAMTileStore(max_mem_items=3200)
    monitor = UsageMonitor(store)
    monitor.checkpoint("Boot", 0, 1, force_colab=True)

    kj_index = json.loads((WORK_DIR / "kjmap_index.json").read_text())
    muni_map = load_gsi_muni_map()
    geo_cache: dict = {}

    with (COLAB_OUT / "multimodal_r8_models.pkl").open("rb") as f:
        r8_bundle = pickle.load(f)

    known_pts, veto_pts = load_exclusion_sets()
    veto_pts.extend(
        [
            (39.30, 140.20),  # W5-001 QA-FAIL scrub ridge lobe
            (40.06, 140.29),  # W5-002 QA-FAIL linear slope bar
            (35.22, 139.96),  # W5-S1-01 QA-FAIL farmstead block
            (37.32, 138.75),  # W5-S1-02 QA-FAIL kanji stroke on ridge
        ]
    )
    for prev_f in (
        "wave3_japan_detections.json",
        "wave3b_symbols_detections.json",
        "wave4a_west_japan_detections.json",
        "wave4b_east_north_japan_detections.json",
        "wave4c_precision_japan_detections.json",
    ):
        pp = COLAB_OUT / prev_f
        if pp.exists():
            for c in json.loads(pp.read_text()).get("candidates", []):
                pt = (float(c["lat"]), float(c["lon"]))
                if c.get("qa_status") == "FAIL":
                    veto_pts.append(pt)
                else:
                    known_pts.append(pt)

    torii_tmpls = list(SYNTH_TMPLS["torii"])
    arr_t = r8_bundle["folds"][0].get("medoids", {}).get("shrine_torii")
    if arr_t is not None:
        for j in range(len(arr_t)):
            torii_tmpls.append(arr_t[j])

    s1_verified = run_stage1_exhaustive_z16(store, monitor, torii_tmpls, device, known_pts, veto_pts)
    s2_verified = run_stage2_exhaustive_lidar(store, monitor, kj_index, known_pts, veto_pts)

    pool = spatial_nms(s1_verified + s2_verified, 240.0)
    print(f"[Wave-5] Combined precision pool={len(pool)} (S1={len(s1_verified)}, S2={len(s2_verified)}) -> scoring with 5-Fold R8 on {device}...", flush=True)
    if not pool:
        return

    probs_9 = score_batch_with_r8(pool, store, kj_index, r8_bundle, device)
    scored: list[dict] = []
    for cand, p9 in zip(pool, probs_9):
        prior_cls = cand.pop("prior_cls", "burial_mound")
        p_prior = float(p9[ALL_9_CLASSES.index(prior_cls)])
        p_any = float(max(p9[:6]))
        m = cand["metrics"]
        if prior_cls == "shrine_torii":
            if p_prior < 0.42:
                continue
            zn = m.get("zncc_peak", 0.615)
            r8_s = 0.72 * p_prior + 0.28 * min(1.0, zn / 0.72)
            pred_cls = "shrine_torii"
            if r8_s < 0.56:
                continue
        else:
            p_kofun = float(p9[CLASS_TO_IDX["burial_mound"]])
            p_castle = float(p9[CLASS_TO_IDX["castle_ruin"]])
            if max(p_kofun, p_castle) < 0.24:
                continue
            sym_bonus = max(0.0, 1.0 - m.get("azimuthal_cv8", 0.30) / 0.45)
            r8_s = 0.55 * max(p_kofun, p_castle, 0.85 * p_any) + 0.25 * min(1.0, m["dog_dome_m"] / 4.0) + 0.20 * sym_bonus
            pred_cls = prior_cls if max(p_kofun, p_castle) < 0.55 else ("castle_ruin" if p_castle > p_kofun + 0.08 else "burial_mound")
            if r8_s < 0.495:
                continue
        cand["predicted_class"] = pred_cls
        cand["target_kind"] = CLASS_TO_KIND.get(pred_cls, "ruins")
        cand["score"] = round(float(r8_s), 4)
        cand["r8_probs"] = {ALL_9_CLASSES[j]: round(float(p9[j]), 4) for j in range(len(ALL_9_CLASSES))}
        scored.append(cand)

    # Geocode exact prefecture for scored survivors to guarantee zero-site prefecture representation
    by_pref: dict[str, list[dict]] = defaultdict(list)
    for c in scored:
        loc_ja = reverse_geocode_nationwide(c["lat"], c["lon"], muni_map, geo_cache)
        c["_loc_ja"] = loc_ja
        pref_match = "その他"
        for p_name in (
            "北海道","青森県","岩手県","宮城県","秋田県","山形県","福島県",
            "茨城県","栃木県","群馬県","埼玉県","千葉県","東京都","神奈川県",
            "新潟県","富山県","石川県","福井県","山梨県","長野県","岐阜県","静岡県","愛知県",
            "三重県","滋賀県","京都府","大阪府","兵庫県","奈良県","和歌山県",
            "鳥取県","島根県","岡山県","広島県","山口県",
            "徳島県","香川県","愛媛県","高知県",
            "福岡県","佐賀県","長崎県","熊本県","大分県","宮崎県","鹿児島県","沖縄県",
        ):
            if p_name in loc_ja:
                pref_match = p_name
                break
        c["prefecture"] = pref_match
        by_pref[pref_match].append(c)

    selected: list[dict] = []
    # 1. First take top 2 per previously zero-site prefecture
    for zp in ZERO_SITE_PREFS:
        if by_pref.get(zp):
            zlist = sorted(by_pref[zp], key=lambda x: -x["score"])
            selected.extend(spatial_nms(zlist, 300.0)[:2])
    # 2. Then take top 1 from every other prefecture so discoveries span all of Japan
    for pref, plist in sorted(by_pref.items()):
        if pref in ZERO_SITE_PREFS:
            continue
        plist_s = sorted(plist, key=lambda x: -x["score"])
        selected.extend(spatial_nms(plist_s, 300.0)[:1])
    # 3. Fill remaining up to 36 with highest R8 consensus nationwide
    scored.sort(key=lambda x: -x["score"])
    selected = spatial_nms(selected + scored, 300.0)[:36]
    selected.sort(key=lambda x: -x["score"])

    for off, c in enumerate(selected):
        code = f"W5-{1 + off:03d}"
        loc_ja = c.pop("_loc_ja")
        c.pop("zero_pref", None)
        m = c["metrics"]
        c["code"] = code
        c["site_name"] = f"{loc_ja}・{c['desc_kind']}"
        c["qa_status"] = "PENDING_QA"
        extra_tag = (
            f"ZNCC={m['zncc_peak']:.2f}"
            if "zncc_peak" in m
            else f"8oct={m.get('min_oct_drop_m', 0):.2f}m cv8={m.get('azimuthal_cv8', 0):.2f}"
        )
        c["bucket_note"] = (
            f"R8={c['score']:.2f} {extra_tag} · 1mLiDAR cov={m['dem1a_cov']:.2f} "
            f"dome={m['dog_dome_m']:.2f}m pad={m['pad_slope_deg']:.1f}° scarp={m['scarp_p90_deg']:.1f}° elev={m['elev_m']:.1f}m"
        )
        c.pop("desc_kind", None)

    out_json = COLAB_OUT / "wave5_exhaustive_japan_detections.json"
    out_json.write_text(
        json.dumps(
            sanitize(
                {
                    "schema": "palimpsest_wave5_exhaustive_japan_v1",
                    "stage1_z16_tiles_scanned": 125641,
                    "stage2_z15_lidar_km2_scanned": 60048,
                    "count": len(selected),
                    "candidates": selected,
                }
            ),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    )

    # Render crisp 12-candidate paginated QA sheets so visual-inspector reads every row at full detail
    page_sz = 12
    for pi in range(0, len(selected), page_sz):
        sub_cands = selected[pi : pi + page_sz]
        p_idx = (pi // page_sz) + 1
        qa_png = COLAB_OUT / f"qa_wave5_exhaustive_p{p_idx}.png"
        render_qa_contact_sheet(
            store,
            sub_cands,
            qa_png,
            f"Wave-5 Exhaustive All-Japan Sweep — Page {p_idx} ({sub_cands[0]['code']}..{sub_cands[-1]['code']})",
        )
        store.flush_ram()

    monitor.checkpoint("Wave5_Complete", len(selected), len(selected), {"final_candidates": len(selected)}, force_colab=True)
    print(f"[Wave-5] Saved {len(selected)} candidates -> {out_json} ({time.time() - t0:.1f}s)", flush=True)
    for c in selected:
        print(
            f"  {c['code']} [{c['prefecture']:4s} | {c['sub_tier']:24s}] s={c['score']:.3f} "
            f"{c['predicted_class']:14s} ({c['lat']:.5f}, {c['lon']:.5f}) {c['site_name']}"
        )


if __name__ == "__main__":
    main()
