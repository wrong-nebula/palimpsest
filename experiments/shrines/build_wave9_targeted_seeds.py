"""Self-contained high-precision targeted seed builder for Wave-9 (`build_wave9_targeted_seeds.py`).

Populates in `WORK_DIR` (`/private/var/folders/.../palim_r6_work`, <4 MB total JSON, 0 B tile cache):
  - `wave5_stage1_raw_peaks.json` (`Kanto_Rapid` 1880s `⛩` peaks in forested Ibaraki/Tochigi/Chiba)
  - `wave5_stage1_kj_monochrome_peaks.json` (Konjakumap pre-war `⛩` peaks at true sheet zoom `z=15/16`)
  - `wave6_stage1_manji_mine_peaks.json` (Konjakumap pre-war `卍` & `⚒` peaks at true sheet zoom `z=15/16`)
  - `wave9_haison_seeds.json` (Meiji/Taisho multi-building mountain hamlets `4..22` pitch-black rectangular blocks)
  - `wave5_stage2_raw_peaks.json` (`z=15` `dem1a_png` + pure `0.01m` `0.5m` Open LiDAR 8-octant isolated tumuli,
    promontory baileys, plateau linear earthworks, and 8-octant isolated iwakura tors across ALL 23 missing prefectures)
"""
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

from concurrent.futures import ThreadPoolExecutor
import gc
import io
import json
import math
import time

import numpy as np
from PIL import Image
from scipy.ndimage import (
    gaussian_filter,
    label,
    maximum_filter,
    uniform_filter,
)
import torch
import torch.nn.functional as F

torch.set_num_threads(1)

from lidar_submeter_05m import SUBMETER_05M_SOURCES, _decode_dem_rgb
from sweep_r6_multiregion import lonlat_to_tile, tile_px_to_lonlat
from sweep_wave2_blind import WORK_DIR, load_exclusion_sets
from sweep_wave4c_precision_japan import _near_any
import sweep_wave5_exhaustive_japan as sw5
from sweep_wave5_exhaustive_japan import RAMTileStore
from sweep_wave7_zero_regions_japan import build_wave6_kanji_veto_stamps
from sweep_wave8_omnibus_japan import lookup_kj_sheet
from sweep_wave8c_high_precision_omnibus import (
    has_anatomical_torii_glyph,
    passes_achromatic_kanji_and_stamp_gate,
)
from sweep_wave9_omnibus import MISSING_23_PREFS, _guess_missing_pref, spatial_nms
from train_multimodal_r5 import SYNTH_TMPLS

sw5.DISK_MIN_FREE_GIB = 0.6

# Lowland river-terrace, diluvial-plateau & foothill hubs across ALL 23 zero-discovery prefectures + R11 specialists:
PREF_FOREST_HUBS: list[tuple[str, float, float]] = [
    # 1. 青森県 (Hirosaki / Owani / Aomori Namioka / Hachinohe 1m LiDAR terraces)
    ("青森県", 40.59, 140.44), ("青森県", 40.72, 140.59), ("青森県", 40.52, 140.56), ("青森県", 40.48, 141.47),
    # 2. 岩手県 (Oshu Hiraizumi-Koromogawa / Maesawa / Ichinoseki / Morioka Yahaba 1m LiDAR)
    ("岩手県", 39.02, 141.12), ("岩手県", 38.92, 141.16), ("岩手県", 39.62, 141.12), ("岩手県", 39.31, 141.10),
    # 3. 秋田県 (Akita Terauchi-Takashimizu / Yurihonjo / Daisen Omagari / Yokote 1m LiDAR terraces)
    ("秋田県", 39.76, 140.09), ("秋田県", 39.66, 140.15), ("秋田県", 39.47, 140.51), ("秋田県", 39.31, 140.56), ("秋田県", 39.25, 140.06),
    # 4. 福島県 (Sukagawa / Shirakawa / Koriyama / Aizuwakamatsu / Minamisoma Nomadote 1m LiDAR)
    ("福島県", 37.30, 140.40), ("福島県", 37.12, 140.24), ("福島県", 37.48, 139.96), ("福島県", 37.62, 140.94), ("福島県", 37.05, 140.87),
    # 5. 茨城県 (Ishioka / Kasama / Tsuchiura / Ushiku / Mito 1m LiDAR + Kanto_Rapid 1880s)
    ("茨城県", 36.20, 140.25), ("茨城県", 36.12, 140.19), ("茨城県", 35.98, 140.18), ("茨城県", 36.38, 140.41),
    # 6. 栃木県 (Mibu / Tochigi Ohira / Utsunomiya / Oyama / Nasu-Ogawa kofun terraces 1m LiDAR + Kanto_Rapid)
    ("栃木県", 36.44, 139.81), ("栃木県", 36.38, 139.72), ("栃木県", 36.59, 139.85), ("栃木県", 36.76, 140.13),
    # 7. 富山県 (Toyama Kureha-Fuchu kofun hills / Takaoka Futagami / Himi 0.5m & 1m LiDAR)
    ("富山県", 36.69, 137.16), ("富山県", 36.63, 137.12), ("富山県", 36.78, 137.00), ("富山県", 36.85, 136.97),
    # 8. 石川県 (Nanao / Kashima / Hakui / Kahoku 0.5m Open LiDAR + Kanazawa / Nomi / Komatsu 1m LiDAR)
    ("石川県", 37.03, 136.94), ("石川県", 36.92, 136.82), ("石川県", 36.76, 136.75), ("石川県", 36.44, 136.53), ("石川県", 36.53, 136.69),
    # 9. 山梨県 (Kofu Sone-kyuryo Choshizuka terrace / Fuefuki / Kai / Nirasaki 1m LiDAR)
    ("山梨県", 35.59, 138.58), ("山梨県", 35.62, 138.66), ("山梨県", 35.70, 138.50), ("山梨県", 35.73, 138.44),
    # 10. 岐阜県 (Gifu Nagara-Yanagitsu / Kakamigahara / Kani / Ogaki Akasaka / Ena granite 1m LiDAR)
    ("岐阜県", 35.45, 136.81), ("岐阜県", 35.41, 136.91), ("岐阜県", 35.44, 137.06), ("岐阜県", 35.40, 136.59), ("岐阜県", 35.48, 137.41),
    # 11. 三重県 (Tsu / Matsusaka Takarazuka hills / Meiwa / Ise / Kuwana Tado 1m LiDAR)
    ("三重県", 34.73, 136.47), ("三重県", 34.55, 136.50), ("三重県", 34.52, 136.62), ("35.115" and "三重県", 35.12, 136.65),
    # 12. 滋賀県 (Otsu / Ritto-Yasu Mukaiyama / Higashiomi Azuchi-Gokasho / Hikone / Koka Tanakami granite 1m LiDAR)
    ("滋賀県", 35.06, 136.04), ("滋賀県", 35.16, 136.15), ("滋賀県", 35.24, 136.26), ("滋賀県", 34.94, 135.99),
    # 13. 京都府 (Joyo-Uji / Yawata-Otokoyama / Nagaokakyo / Kameoka / Kizugawa 1m LiDAR)
    ("京都府", 34.85, 135.79), ("京都府", 34.88, 135.71), ("京都府", 34.94, 135.68), ("京都府", 35.02, 135.56),
    # 14. 奈良県 (Nara Saki-Ikoma / Tenri / Sakurai-Kashihara / Katsuragi-Gose / Takatori / Kasagi granite 1m LiDAR)
    ("奈良県", 34.70, 135.78), ("奈良県", 34.59, 135.85), ("34.505" and "奈良県", 34.51, 135.84), ("奈良県", 34.45, 135.75), ("奈良県", 34.73, 135.96),
    # 15. 和歌山県 (Wakayama Iwase-Senzoku / Kinokawa / Kainan / Gobō / Tanabe 1m LiDAR)
    ("和歌山県", 34.23, 135.25), ("和歌山県", 34.26, 135.34), ("和歌山県", 34.16, 135.22), ("和歌山県", 33.90, 135.16),
    # 16. 鳥取県 (Tottori Kokufu / Kurayoshi Hokuei kofun hills / Yonago Yodoe / Misasa granite 0.5m Open LiDAR)
    ("鳥取県", 35.48, 134.26), ("鳥取県", 35.45, 133.82), ("鳥取県", 35.45, 133.43), ("鳥取県", 35.40, 133.91),
    # 17. 徳島県 (Tokushima Kokufu-Bizan / Naruto Otani / Itano / Komatsushima / Anan 1m LiDAR)
    ("徳島県", 34.05, 134.49), ("徳島県", 34.16, 134.56), ("徳島県", 34.13, 134.46), ("徳島県", 33.98, 134.59),
    # 18. 愛媛県 (Imabari Asakura 0.5m / Ozu-Seiyo 0.5m / Matsuyama Dogo / Saijo / Iyo 1m & 0.5m LiDAR)
    ("愛媛県", 34.02, 132.99), ("愛媛県", 33.52, 132.56), ("愛媛県", 33.84, 132.81), ("愛媛県", 33.88, 133.12),
    # 19. 高知県 (Nankoku Ok豊 / Konan / Kochi Asakura-Koda / Ino / Susaki 1m LiDAR)
    ("高知県", 33.59, 133.63), ("高知県", 33.55, 133.49), ("高知県", 33.58, 133.71), ("高知県", 33.41, 133.29),
    # 20. 佐賀県 (Saga Kinryu-Kuboizumi kofun belt / Kanzaki Yoshinogari hills / Tosu / Karatsu 1m LiDAR)
    ("佐賀県", 33.33, 130.31), ("佐賀県", 33.34, 130.38), ("佐賀県", 33.38, 130.49), ("佐賀県", 33.41, 130.00),
    # 21. 熊本県 (Yamaga Chibusan / Kikuchi / Kumamoto Tatsuda 1m + Hitoyoshi / Asagiri / Mashiki 0.5m Open LiDAR)
    ("熊本県", 33.02, 130.68), ("熊本県", 32.83, 130.81), ("熊本県", 32.23, 130.76), ("熊本県", 32.24, 130.90),
    # 22. 宮崎県 (Saito-Takanabe kofun plateau / Miyazaki Ikime / Miyakonojo / Nichinan Obi 1m LiDAR)
    ("宮崎県", 32.12, 131.40), ("宮崎県", 31.95, 131.40), ("宮崎県", 31.75, 131.10), ("宮崎県", 31.62, 131.35),
    # 23. 鹿児島県 (Hioki Ijuin / Kagoshima Yoshino / Kirishima Kokubu / Shibushi / Ibusuki 1m LiDAR)
    ("鹿児島県", 31.62, 130.40), ("鹿児島県", 31.64, 130.59), ("鹿児島県", 31.75, 130.78), ("鹿児島県", 31.48, 131.06), ("鹿児島県", 31.23, 130.62),
    # Track-2 & Track-3 Specialist Hubs:
    # A. Kanto Nomadote Warhorse Earthen Ramparts (`千葉県` Kashiwa/Shiroi/Kamagaya/Sakura/Tomisato plateaus)
    ("千葉県", 35.84, 139.96), ("千葉県", 35.80, 140.03), ("千葉県", 35.77, 140.00), ("千葉県", 35.73, 140.24), ("千葉県", 35.73, 140.34),
    # B. Pure 0.5m Open LiDAR Granite Iwakura / Holloway / Kofun / Haison Belts
    ("愛知県", 34.97, 137.22), ("愛知県", 35.09, 137.19), ("愛知県", 35.20, 137.16), ("愛知県", 35.18, 137.49),
    ("石川県", 37.38, 136.92), ("石川県", 37.16, 136.88), ("富山県", 36.90, 136.97),
    ("鳥取県", 35.53, 134.28), ("鳥取県", 35.47, 133.76), ("鳥取県", 35.42, 133.37),
    ("熊本県", 32.81, 130.87), ("熊本県", 32.77, 130.81), ("熊本県", 32.22, 130.78),
    ("愛媛県", 33.52, 132.58), ("愛媛県", 33.99, 132.97),
    ("岡山県", 34.67, 133.76), ("広島県", 34.44, 132.75),
    ("滋賀県", 34.95, 135.97), ("京都府", 34.77, 135.94), ("茨城県", 36.23, 140.12),
]
PREF_FOREST_HUBS = [(str(pf), float(la), float(lo)) for pf, la, lo in PREF_FOREST_HUBS]


def _build_zncc_kernels() -> tuple[torch.Tensor, list[str]]:
    t_list = []
    cls_list = []
    for k, cls_nm in (
        ("torii", "shrine_torii"),
        ("manji", "temple_manji"),
        ("manji_mirror", "temple_manji"),
        ("mine", "mine_quarry"),
    ):
        for tmpl in SYNTH_TMPLS[k]:
            t = tmpl.astype(np.float32)
            t = t - float(t.mean())
            t = t / (math.sqrt(float(np.sum(t * t))) + 1e-6)
            t_list.append(t)
            cls_list.append(cls_nm)
    return torch.tensor(np.stack(t_list)[:, None, :, :], dtype=torch.float32), cls_list


def _forest_mask_from_ortho_tile(ort_rgb: np.ndarray) -> np.ndarray:
    """Fast 0-HTTP-overhead 256x256 closed-canopy forest mask matching `pure_unbuilt_forest_ok`."""
    r = ort_rgb[:, :, 0].astype(np.float32)
    g = ort_rgb[:, :, 1].astype(np.float32)
    b = ort_rgb[:, :, 2].astype(np.float32)
    gray = (r + g + b) / 3.0
    exg = (2.0 * g - r - b) / (2.0 * g + r + b + 1.0)
    glare = (r > 170.0) & (b > 156.0)
    forest_px = ((gray >= 20.0) & (gray <= 136.0) & (exg >= 0.006) & (~glare)).astype(np.float32)
    return uniform_filter(forest_px, size=9) >= 0.66


def _fetch_z15_dem_with_05m_fallback(store: RAMTileStore, tx: int, ty: int) -> np.ndarray | None:
    el = store.fetch_dem_tile("dem1a_png", 15, tx, ty)
    if el is not None and float(np.isfinite(el).mean()) >= 0.40:
        return el
    lo_c, la_c = tile_px_to_lonlat(tx, ty, 128, 128, 15)
    for la0, la1, lo0, lo1, _, enc, tmpl in SUBMETER_05M_SOURCES:
        if la0 <= la_c <= la1 and lo0 <= lo_c <= lo1:
            raw = store.fetch_bytes(tmpl.format(z=15, x=tx, y=ty))
            if not raw or len(raw) < 220:
                continue
            try:
                im = np.array(Image.open(io.BytesIO(raw)).convert("RGB"))
                el05 = _decode_dem_rgb(im, enc)
                if float(np.isfinite(el05).mean()) >= 0.40:
                    return el05
            except Exception:
                continue
    return None


def _kj_zoom(kj_index: dict, rf: str, ep: str) -> int:
    for rec in kj_index.get(rf, []):
        if rec.get("ep") == ep:
            return int(rec.get("z", 16))
    return 16 if ep == "2man" else 15


def main() -> None:
    t0 = time.time()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    excl_pts, _ = load_exclusion_sets()
    hn_p = sw5.COLAB_OUT / "wave9_hard_negatives_r1.json"
    if hn_p.exists():
        for c in json.loads(hn_p.read_text()).get("hard_negatives", []):
            excl_pts.append((float(c["lat"]), float(c["lon"])))
    kj_index = json.loads((WORK_DIR / "kjmap_index.json").read_text())
    store = RAMTileStore(max_mem_items=24)
    veto_stamps = build_wave6_kanji_veto_stamps(store)

    # ------------------------------------------------------------------
    # 1. Targeted z=15 Bare-Earth LiDAR Scan (Wave-5 8-Octant Tumuli/Baileys + Plateau Linear + 8-Octant Iwakura)
    # ------------------------------------------------------------------
    z15_jobs: list[tuple[str, int, int]] = []
    seen_z15: set[tuple[int, int]] = set()
    for pref, la, lo in PREF_FOREST_HUBS:
        tx, ty = lonlat_to_tile(la, lo, 15)
        for dy in (-2, -1, 0, 1, 2):
            for dx in (-2, -1, 0, 1, 2):
                key = (tx + dx, ty + dy)
                if key not in seen_z15:
                    seen_z15.add(key)
                    z15_jobs.append((pref, key[0], key[1]))

    def _scan_z15_tile(job: tuple[str, int, int]) -> list[dict]:
        pref, tx, ty = job
        el = _fetch_z15_dem_with_05m_fallback(store, tx, ty)
        if el is None:
            return []
        fin = np.isfinite(el)
        if float(fin.mean()) < 0.45:
            return []
        med = float(np.nanmedian(el))
        if not (4.0 <= med <= 720.0):
            return []

        ort_15, ok_ort = store.fetch_rgb_tile(
            f"https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/15/{tx}/{ty}.jpg"
        )
        if not ok_ort:
            return []
        fmask = _forest_mask_from_ortho_tile(ort_15)
        if float(np.mean(fmask)) < 0.06:
            return []

        ef = np.where(fin, el, med).astype(np.float32)
        hp_iso = ef[16:240, 16:240] - gaussian_filter(ef[16:240, 16:240], sigma=1.1)
        hy_i = float(np.mean(np.abs(np.diff(hp_iso, axis=0))))
        hx_i = float(np.mean(np.abs(np.diff(hp_iso, axis=1))))
        if hx_i < 1e-4 or hy_i < 1e-4 or not (0.74 <= (hy_i / hx_i) <= 1.35):
            return []
        dog_s = gaussian_filter(ef, sigma=0.8) - gaussian_filter(ef, sigma=3.0)
        dog_m = gaussian_filter(ef, sigma=1.8) - gaussian_filter(ef, sigma=5.8)
        comb = np.maximum(dog_s, 0.82 * dog_m)
        mx_c = maximum_filter(comb, size=11)

        out: list[dict] = []

        # A. Wave-5 8-Octant Symmetric Tumulus (`kofun`) & Single-Neck Bailey (`yamajiro`) with Ridge-Arm Veto
        loc = (comb == mx_c) & (comb >= 1.95) & (comb <= 11.2) & fin & fmask
        loc[:16, :] = False
        loc[-16:, :] = False
        loc[:, :16] = False
        loc[:, -16:] = False
        ys, xs = np.where(loc)
        mon_hits: list[dict] = []
        for py_i, px_i in zip(ys.tolist(), xs.tolist()):
            cz = float(ef[py_i, px_i])
            if not (5.0 <= cz <= 620.0):
                continue
            if float(np.mean(fmask[py_i - 6 : py_i + 7, px_i - 6 : px_i + 7])) < 0.85:
                continue
            # Veto central borrow pits and 2+/3-way Y-ridge junctions right at z=15 (`r = 10 px ~ 40m`)
            if float(np.min(ef[py_i - 1 : py_i + 2, px_i - 1 : px_i + 2])) < cz - 1.4:
                continue
            haz = [
                1 if float(ef[int(round(py_i + 10 * math.sin(math.radians(a)))), int(round(px_i + 10 * math.cos(math.radians(a))))]) >= cz - 3.2 else 0
                for a in range(0, 360, 15)
            ]
            n_arms = 0 if sum(haz) == 0 else (4 if sum(haz) == 24 else sum(1 for i in range(24) if haz[i] == 1 and haz[(i - 1) % 24] == 0))
            if n_arms > 1:
                continue
            patch = ef[py_i - 14 : py_i + 15, px_i - 14 : px_i + 15]
            amb_rng = float(np.percentile(patch, 85) - np.percentile(patch, 15))
            if amb_rng > 14.5:
                continue
            best_q = -1.0
            for r_px in (3, 5, 7):
                drops = []
                for k in range(8):
                    ang = k * (math.pi / 4.0)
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
                ok_tum = (n_arms == 0) and (float(ds[0]) >= 1.40) and (float(ds.mean()) >= 2.10) and (cv8 <= 0.26) and (amb_rng <= 11.8)
                ok_bai = (n_arms <= 1) and (float(ds[1]) >= 2.15) and (float(top7.mean()) >= 2.95) and (cv7 <= 0.28) and (amb_rng <= 14.5)
                if ok_tum or ok_bai:
                    q = float(ds.mean()) * (1.0 - 0.65 * min(cv8, cv7)) + (55.0 if ok_tum else 0.0)
                    if q > best_q:
                        best_q = q
            if best_q > 0.0:
                lo_p, la_p = tile_px_to_lonlat(tx, ty, px_i + 0.5, py_i + 0.5, 15)
                if not _near_any(la_p, lo_p, excl_pts, 230.0):
                    mon_hits.append(
                        {
                            "lat": round(la_p, 6),
                            "lon": round(lo_p, 6),
                            "score": round(best_q, 3),
                            "zero_pref": pref,
                            "kind_hint": "hann_clean_monument" if best_q >= 50.0 else "mvt_clean_monument",
                        }
                    )
        mon_hits.sort(key=lambda d: -d["score"])
        out.extend(mon_hits[:5])

        # B. Isolated 3D Rock-Tor *Iwakura* Pinnacles (`n_arms == 0` 360-deg isolated — NEVER a ridge spine!)
        mx_s = maximum_filter(dog_s, size=11)
        ys2, xs2 = np.where((dog_s == mx_s) & (dog_s >= 3.8) & (dog_s <= 14.0) & fin & fmask)
        iwa_hits: list[dict] = []
        for py_i, px_i in zip(ys2.tolist(), xs2.tolist()):
            if not (14 <= py_i <= 241 and 14 <= px_i <= 241):
                continue
            if float(np.mean(fmask[py_i - 6 : py_i + 7, px_i - 6 : px_i + 7])) < 0.90:
                continue
            cz = float(ef[py_i, px_i])
            haz_i = [
                1 if float(ef[int(round(py_i + 10 * math.sin(math.radians(a)))), int(round(px_i + 10 * math.cos(math.radians(a))))]) >= cz - 3.4 else 0
                for a in range(0, 360, 15)
            ]
            if sum(haz_i) > 0:
                continue
            drops3 = [
                cz - float(ef[int(round(py_i + 3 * math.sin(k * math.pi / 4.0))), int(round(px_i + 3 * math.cos(k * math.pi / 4.0)))])
                for k in range(8)
            ]
            ds3 = np.sort(np.array(drops3, dtype=np.float32))
            if float(ds3[0]) >= 2.00 and float(ds3.mean()) >= 3.40:
                lo_p, la_p = tile_px_to_lonlat(tx, ty, px_i + 0.5, py_i + 0.5, 15)
                if not _near_any(la_p, lo_p, excl_pts, 230.0):
                    iwa_hits.append(
                        {
                            "lat": round(la_p, 6),
                            "lon": round(lo_p, 6),
                            "score": round(float(dog_s[py_i, px_i]) + 2.5, 3),
                            "zero_pref": pref,
                            "kind_hint": "iwakura_clean",
                        }
                    )
        iwa_hits.sort(key=lambda d: -d["score"])
        out.extend(iwa_hits[:3])

        # C. Dead-Straight Plateau Linear Earthworks (`野馬土手` ramparts & `堀割道` holloways on planar `slp_bg <= 5.5` plateaus)
        gy, gx = np.gradient(gaussian_filter(ef, sigma=3.2), 4.0)
        slp_bg = np.degrees(np.arctan(np.hypot(gx, gy)))
        lin_h = uniform_filter(dog_s, size=(1, 13))
        lin_v = uniform_filter(dog_s, size=(13, 1))
        lin_resp = np.maximum(np.abs(lin_h), np.abs(lin_v))
        mx_lin = maximum_filter(lin_resp, size=17)
        ys3, xs3 = np.where(
            (lin_resp == mx_lin) & (lin_resp >= 0.78) & (lin_resp <= 3.5) & (slp_bg <= 5.5) & fin & fmask
        )
        lin_hits: list[dict] = []
        for py_i, px_i in zip(ys3.tolist(), xs3.tolist()):
            if not (18 <= py_i <= 237 and 18 <= px_i <= 237):
                continue
            if float(np.mean(fmask[py_i - 7 : py_i + 8, px_i - 7 : px_i + 8])) < 0.86:
                continue
            patch_l = ef[py_i - 14 : py_i + 15, px_i - 14 : px_i + 15]
            if float(np.percentile(patch_l, 85) - np.percentile(patch_l, 15)) > 9.2:
                continue
            lo_p, la_p = tile_px_to_lonlat(tx, ty, px_i + 0.5, py_i + 0.5, 15)
            if not _near_any(la_p, lo_p, excl_pts, 230.0):
                lin_hits.append(
                    {
                        "lat": round(la_p, 6),
                        "lon": round(lo_p, 6),
                        "score": round(float(lin_resp[py_i, px_i]) + 52.0, 3),
                        "zero_pref": pref,
                        "kind_hint": "plateau_linear_clean",
                    }
                )
        lin_hits.sort(key=lambda d: -d["score"])
        out.extend(lin_hits[:4])
        return out

    s2_peaks: list[dict] = []
    with ThreadPoolExecutor(max_workers=2) as ex:
        for lst in ex.map(_scan_z15_tile, z15_jobs):
            s2_peaks.extend(lst)
    store.flush_ram()
    gc.collect()
    print(
        f"[Seeds] Scanned {len(z15_jobs)} z=15 LiDAR tiles -> {len(s2_peaks)} filtered 8-octant/specialist Stage-2 peaks ({time.time()-t0:.1f}s)",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 2. Targeted Pre-War Map Scan at True Sheet Zoom (`z=15` or `z=16`) + `Kanto_Rapid` + Meiji Hamlets
    # ------------------------------------------------------------------
    W_t, _ = _build_zncc_kernels()
    ones_k = torch.ones((1, 1, 20, 20), dtype=torch.float32)

    hist_jobs: list[tuple[str, str, str, int, int, int]] = []
    seen_hist: set[tuple[str, int, int, int]] = set()
    rf_pref_hint = {
        "aomori": "青森県", "hirosaki": "青森県",
        "morioka": "岩手県", "iwatekennan": "岩手県",
        "akita": "秋田県", "aizu": "福島県", "fukushima": "福島県",
        "omi": "滋賀県", "wakayama": "和歌山県", "tottori": "鳥取県",
        "tokushima": "徳島県", "matsuyama": "愛媛県", "toyo": "愛媛県",
        "kochi": "高知県", "saga": "佐賀県", "kumamoto": "熊本県", "yatsushiro": "熊本県",
        "miyazaki": "宮崎県", "miyakonojyou": "宮崎県", "nobeoka": "宮崎県", "kagoshima": "鹿児島県",
    }
    by_pref_hist: dict[str, list[tuple[str, str, str, int, int, int]]] = {pf: [] for pf in MISSING_23_PREFS}
    for rf, epochs in kj_index.items():
        if rf == "okinawas" or not epochs:
            continue
        ep_rec = sorted(epochs, key=lambda r: (0 if r.get("ep") == "2man" else (1 if r.get("ep") == "00" else 2), r.get("start", 9999)))[0]
        ep_h = ep_rec["ep"]
        hz = int(ep_rec.get("z", 16))
        for sh in ep_rec.get("sheets", []):
            s_l, n_l, w_l, e_l = float(sh[1]), float(sh[2]), float(sh[3]), float(sh[4])
            pf_s = rf_pref_hint.get(rf) or _guess_missing_pref(0.5 * (s_l + n_l), 0.5 * (w_l + e_l))
            if pf_s not in MISSING_23_PREFS:
                continue
            x0_s, y1_s = lonlat_to_tile(s_l + 0.005, w_l + 0.006, hz)
            x1_s, y0_s = lonlat_to_tile(n_l - 0.005, e_l - 0.006, hz)
            xs_s = list(range(x0_s, x1_s + 1, max(1, (x1_s - x0_s + 1) // 3)))
            ys_s = list(range(y0_s, y1_s + 1, max(1, (y1_s - y0_s + 1) // 3)))
            for ty_s in ys_s:
                for tx_s in xs_s:
                    if (rf, hz, tx_s, ty_s) not in seen_hist:
                        seen_hist.add((rf, hz, tx_s, ty_s))
                        by_pref_hist[pf_s].append((pf_s, rf, ep_h, hz, tx_s, ty_s))
    for pf_s, lst_s in sorted(by_pref_hist.items()):
        step_s = max(1, len(lst_s) // 24)
        hist_jobs.extend(lst_s[::step_s][:24])

    for pref, la, lo in PREF_FOREST_HUBS:
        rf_hit, ep_hit = lookup_kj_sheet(la, lo, kj_index)
        if rf_hit:
            hz = _kj_zoom(kj_index, rf_hit, ep_hit)
            tx, ty = lonlat_to_tile(la, lo, hz)
            rad = 2 if hz == 16 else 1
            for dy in range(-rad, rad + 1):
                for dx in range(-rad, rad + 1):
                    xh, yh = tx + dx, ty + dy
                    if (rf_hit, hz, xh, yh) not in seen_hist:
                        seen_hist.add((rf_hit, hz, xh, yh))
                        hist_jobs.append((pref, rf_hit, ep_hit, hz, xh, yh))
        if pref in ("茨城県", "栃木県", "千葉県"):
            tx16, ty16 = lonlat_to_tile(la, lo, 16)
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    x16, y16 = tx16 + dx, ty16 + dy
                    if ("kanto_rapid", 16, x16, y16) not in seen_hist:
                        seen_hist.add(("kanto_rapid", 16, x16, y16))
                        hist_jobs.append((pref, "kanto_rapid", "kanto_rapid", 16, x16, y16))

    def _in_ram_ink60(ink_tile: np.ndarray, cy_p: int, cx_p: int, hz_p: int) -> np.ndarray | None:
        r_box = 30 if hz_p == 16 else 15
        if not (r_box <= cy_p <= 256 - r_box and r_box <= cx_p <= 256 - r_box):
            return None
        sub = ink_tile[cy_p - r_box : cy_p + r_box, cx_p - r_box : cx_p + r_box]
        if hz_p == 15:
            return np.array(Image.fromarray((sub * 255.0).astype(np.uint8)).resize((60, 60), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        return sub.astype(np.float32)

    def _scan_hist(job: tuple[str, str, str, int, int, int]) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
        pref, rf, ep, hz, tx, ty = job
        ort, ok_ort = store.fetch_rgb_tile(
            f"https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{hz}/{tx}/{ty}.jpg"
        )
        if not ok_ort:
            return [], [], [], []
        fmask = _forest_mask_from_ortho_tile(ort)
        if float(np.mean(fmask)) < 0.08:
            return [], [], [], []

        if ep == "kanto_rapid":
            url = f"https://boiledorange73.sakura.ne.jp/ws/tile/Kanto_Rapid-900913/{hz}/{tx}/{ty}.png"
        else:
            url = f"https://ktgis.net/kjmapw/kjtilemap/{rf}/{ep}/{hz}/{tx}/{(1 << hz) - 1 - ty}.png"
        rgb, ok = store.fetch_rgb_tile(url)
        if not ok or float(rgb.std()) < 5.0 or float(rgb.mean()) > 252.5:
            return [], [], [], []

        r_f = rgb[:, :, 0].astype(np.float32)
        g_f = rgb[:, :, 1].astype(np.float32)
        b_f = rgb[:, :, 2].astype(np.float32)
        lum = 0.299 * r_f + 0.587 * g_f + 0.114 * b_f
        ink = np.clip((180.0 - lum) / 128.0, 0.0, 1.0)
        chroma = np.maximum(np.maximum(r_f, g_f), b_f) - np.minimum(np.minimum(r_f, g_f), b_f)
        chroma_cap = 36.0 if ep == "kanto_rapid" else 44.0
        ink[chroma > chroma_cap] *= 0.10

        x_t = torch.tensor(ink[None, None, :, :], dtype=torch.float32)
        num = F.conv2d(x_t, W_t)
        s1 = F.conv2d(x_t, ones_k)
        s2 = F.conv2d(x_t * x_t, ones_k)
        var = torch.clamp(s2 - (s1 * s1) / 400.0, min=0.0)
        zncc = torch.where(var > 0.45, num / (torch.sqrt(var) + 1e-6), torch.zeros_like(num))[0].numpy()

        raw_out, mono_out, mm_out, haison_out = [], [], [], []
        torii_z = np.max(zncc[:4], axis=0)
        mx_t = maximum_filter(torii_z, size=15)
        thr_t = 0.585 if ep == "kanto_rapid" else 0.592
        ys, xs = np.where((torii_z == mx_t) & (torii_z >= thr_t))
        for py, px in zip(ys.tolist(), xs.tolist()):
            cy_p, cx_p = py + 10, px + 10
            if float(np.mean(fmask[max(0, cy_p - 10) : min(256, cy_p + 11), max(0, cx_p - 10) : min(256, cx_p + 11)])) < 0.82:
                continue
            ink60 = _in_ram_ink60(ink, cy_p, cx_p, hz)
            if ink60 is None or not passes_achromatic_kanji_and_stamp_gate(ink60, veto_stamps) or not has_anatomical_torii_glyph(ink60, veto_stamps):
                continue
            lo_p, la_p = tile_px_to_lonlat(tx, ty, cx_p, cy_p, hz)
            if _near_any(la_p, lo_p, excl_pts, 230.0):
                continue
            rec = {
                "lat": round(la_p, 6),
                "lon": round(lo_p, 6),
                "zncc": round(float(torii_z[py, px]), 4),
                "score": round(float(torii_z[py, px]), 4),
                "region_folder": rf,
                "epoch_hit": ep,
                "hist_z": hz,
                "zero_pref": pref,
            }
            if ep == "kanto_rapid":
                raw_out.append(rec)
            else:
                mono_out.append(rec)

        for idx_k, sym_cls, thr in ((4, "temple_manji", 0.598), (5, "temple_manji", 0.598), (6, "mine_quarry", 0.578)):
            z_map = zncc[idx_k]
            mx_m = maximum_filter(z_map, size=15)
            ys_m, xs_m = np.where((z_map == mx_m) & (z_map >= thr))
            for py, px in zip(ys_m.tolist(), xs_m.tolist()):
                cy_p, cx_p = py + 10, px + 10
                if sym_cls != "mine_quarry" and float(np.mean(fmask[max(0, cy_p - 10) : min(256, cy_p + 11), max(0, cx_p - 10) : min(256, cx_p + 11)])) < 0.82:
                    continue
                if sym_cls != "mine_quarry":
                    ink60 = _in_ram_ink60(ink, cy_p, cx_p, hz)
                    if ink60 is None or not passes_achromatic_kanji_and_stamp_gate(ink60, veto_stamps):
                        continue
                lo_p, la_p = tile_px_to_lonlat(tx, ty, cx_p, cy_p, hz)
                if _near_any(la_p, lo_p, excl_pts, 230.0):
                    continue
                mm_out.append(
                    {
                        "lat": round(la_p, 6),
                        "lon": round(lo_p, 6),
                        "zncc": round(float(z_map[py, px]), 4),
                        "score": round(float(z_map[py, px]), 4),
                        "sym_cls": sym_cls,
                        "region_folder": rf,
                        "epoch_hit": ep,
                        "hist_z": hz,
                        "zero_pref": pref,
                    }
                )

        # Wave-8C Pitch-Black Rectangular Meiji House Cluster (`4..22` solid blocks, hachure-vetoed!)
        if ep != "kanto_rapid" and float(np.mean(fmask)) >= 0.42:
            blk = (lum < 82.0) & (chroma < 32.0)
            if float(blk.mean()) <= 0.11:
                lbl, n_cc = label(blk & fmask)
                bldg_pts: list[tuple[float, float]] = []
                a_min = 12 if hz == 16 else 8
                s_min = 4 if hz == 16 else 3
                for cc_i in range(1, n_cc + 1):
                    yb, xb = np.where(lbl == cc_i)
                    area = int(yb.size)
                    if not (a_min <= area <= 78):
                        continue
                    hb = int(yb.max() - yb.min() + 1)
                    wb = int(xb.max() - xb.min() + 1)
                    if s_min <= hb <= 12 and s_min <= wb <= 12 and max(hb, wb) / float(min(hb, wb)) <= 2.0 and area / float(hb * wb) >= 0.64:
                        bldg_pts.append((float(yb.mean()), float(xb.mean())))
                if 4 <= len(bldg_pts) <= 28:
                    best_cnt = 0
                    best_yx = (128.0, 128.0)
                    for yc_b, xc_b in bldg_pts:
                        if not (28 <= yc_b <= 227 and 28 <= xc_b <= 227):
                            continue
                        if float(np.mean(fmask[int(yc_b) - 22 : int(yc_b) + 22, int(xc_b) - 22 : int(xc_b) + 22])) < 0.88:
                            continue
                        cnt = sum(1 for y2, x2 in bldg_pts if abs(y2 - yc_b) <= 28 and abs(x2 - xc_b) <= 28)
                        if cnt > best_cnt:
                            best_cnt = cnt
                            best_yx = (yc_b, xc_b)
                    if 4 <= best_cnt <= 22:
                        lo_h, la_h = tile_px_to_lonlat(tx, ty, best_yx[1], best_yx[0], hz)
                        if not _near_any(la_h, lo_h, excl_pts, 240.0):
                            haison_out.append(
                                {
                                    "lat": round(la_h, 6),
                                    "lon": round(lo_h, 6),
                                    "bldg_cnt": best_cnt,
                                    "score": round(0.72 + min(0.22, best_cnt * 0.02), 4),
                                    "region_folder": rf,
                                    "epoch_hit": ep,
                                    "hist_z": hz,
                                    "zero_pref": pref,
                                }
                            )

        return raw_out, mono_out, mm_out, haison_out

    s1_raw, s1_mono, s1_mm, haison_seeds = [], [], [], []
    with ThreadPoolExecutor(max_workers=2) as ex:
        for r_l, m_l, mm_l, h_l in ex.map(_scan_hist, hist_jobs):
            s1_raw.extend(r_l)
            s1_mono.extend(m_l)
            s1_mm.extend(mm_l)
            haison_seeds.extend(h_l)
    store.flush_ram()
    gc.collect()

    (WORK_DIR / "wave5_stage2_raw_peaks.json").write_text(json.dumps({"peaks": s2_peaks}))
    (WORK_DIR / "wave5_stage1_raw_peaks.json").write_text(json.dumps({"peaks": spatial_nms(s1_raw, 120.0)}))
    (WORK_DIR / "wave5_stage1_kj_monochrome_peaks.json").write_text(json.dumps({"peaks": spatial_nms(s1_mono, 120.0)}))
    (WORK_DIR / "wave6_stage1_manji_mine_peaks.json").write_text(json.dumps({"peaks": spatial_nms(s1_mm, 120.0)}))
    (WORK_DIR / "wave9_haison_seeds.json").write_text(json.dumps({"peaks": spatial_nms(haison_seeds, 180.0)}))
    print(
        f"[Seeds Complete] s2={len(s2_peaks)}, s1_raw={len(s1_raw)}, s1_mono={len(s1_mono)}, "
        f"s1_mm={len(s1_mm)}, haison={len(haison_seeds)} in {time.time()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
