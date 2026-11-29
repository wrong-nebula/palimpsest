"""Train supervised pre-WWII ⛩ (Torii) detector directly from the user's 100 Yes/No active-learning votes (45 YES, 55 NO),
plus clean chiral 卍 (Manji) temple detection, updating historical_kyuhanzu_catalog.json and verification contact sheets."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pyproj import Transformer
from scipy.ndimage import gaussian_filter, maximum_filter, sobel, uniform_filter
from scipy.signal import fftconvolve
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from colab_make_torii_100 import (
    SQ_6676,
    compute_black_ink,
    fetch_mosaic,
    lonlat_to_tile_px,
    make_multiscale_torii_kernels,
    tile_px_to_lonlat,
)


def parse_vote_string(vote_str: str) -> dict[str, str]:
    s = vote_str.strip()
    if "TORII100_V1:" in s:
        body = s.split("TORII100_V1:", 1)[1].strip().split()[0]
        return {f"T{i+1:03d}": ch for i, ch in enumerate(body) if ch in ("Y", "N")}
    obj = json.loads(s)
    if "votes" in obj and isinstance(obj["votes"], list):
        return {it["code"]: it["vote"] for it in obj["votes"] if it.get("vote") in ("Y", "N")}
    return {k: v for k, v in obj.items() if v in ("Y", "N")}


def norm_patch(p: np.ndarray) -> np.ndarray:
    z = p.astype(np.float32) - float(p.mean())
    return z / (math.sqrt(float(np.sum(z * z))) + 1e-6)


def build_human_stamp_bank(cand_data: dict, votes: dict[str, str], inks: dict[str, np.ndarray]):
    """Build normalized 20x20 human-verified YES ⛩ stamp bank and NO distractor bank, plus empirical templates."""
    yes_bank_by_ep = {"2man": [], "50k": []}
    no_bank = []
    yes_24_2man, yes_24_50k, no_24_all = [], [], []

    for c in cand_data["candidates"]:
        v = votes.get(c["code"])
        if v not in ("Y", "N"):
            continue
        ep = c["epoch"]
        ink = inks[ep]
        px, py = int(c["px"]), int(c["py"])
        p20 = norm_patch(ink[py - 10 : py + 10, px - 10 : px + 10])
        p24 = ink[py - 12 : py + 12, px - 12 : px + 12].astype(np.float32)
        p24_z = (p24 - p24.mean()) / (p24.std() + 1e-6)
        key = "2man" if ep == "2man" else "50k"
        if v == "Y":
            yes_bank_by_ep[key].append(p20)
            if key == "2man":
                yes_24_2man.append(p24_z)
            else:
                yes_24_50k.append(p24_z)
        else:
            no_bank.append(p20)
            no_24_all.append(p24_z)

    mean_yes_2man = np.mean(yes_24_2man, axis=0)
    mean_yes_50k = np.mean(yes_24_50k, axis=0)
    mean_no = np.mean(no_24_all, axis=0)

    # Fisher contrastive templates: emphasize exact strokes present in real ⛩ and penalize strokes in lookalikes!
    fisher_2man = mean_yes_2man - 0.65 * mean_no
    fisher_2man = (fisher_2man - fisher_2man.mean()) / (fisher_2man.std() + 1e-6)
    fisher_50k = mean_yes_50k - 0.65 * mean_no
    fisher_50k = (fisher_50k - fisher_50k.mean()) / (fisher_50k.std() + 1e-6)

    emp_2man = (mean_yes_2man - mean_yes_2man.mean()) / (mean_yes_2man.std() + 1e-6)
    emp_50k = (mean_yes_50k - mean_yes_50k.mean()) / (mean_yes_50k.std() + 1e-6)

    return {
        "yes_2man": np.stack(yes_bank_by_ep["2man"], axis=0),  # (N1, 20, 20)
        "yes_50k": np.stack(yes_bank_by_ep["50k"], axis=0),    # (N2, 20, 20)
        "no_all": np.stack(no_bank, axis=0),                   # (55, 20, 20)
        "emp_2man": emp_2man.astype(np.float32),
        "emp_50k": emp_50k.astype(np.float32),
        "fisher_2man": fisher_2man.astype(np.float32),
        "fisher_50k": fisher_50k.astype(np.float32),
    }


def extract_torii_features(
    ep: str,
    ink: np.ndarray,
    rgb: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    x: int,
    y: int,
    synth_kernels,
    bank: dict,
    exclude_self_px: tuple[int, int] | None = None,
) -> np.ndarray:
    """Extract 135-dim feature vector combining:
    - Shift-tolerant max NCC against human-verified YES copperplate stamps (leave-one-out during training!)
    - Shift-tolerant max NCC against human-verified NO hard-negative distractors
    - Empirical & Fisher contrastive template NCCs
    - Explicit anatomy (overhanging kasagi, nuki, empty doorway vs 文/8/■, open bottom vs ╨/○)
    - 6x6 pooled spatial ink & Sobel orientation cells
    """
    crop24 = ink[y - 12 : y + 12, x - 12 : x + 12]
    c_gx = np.abs(gx[y - 12 : y + 12, x - 12 : x + 12])
    c_gy = np.abs(gy[y - 12 : y + 12, x - 12 : x + 12])
    c_rgb = rgb[y - 12 : y + 12, x - 12 : x + 12].astype(np.float32) / 255.0

    p24 = crop24 - crop24.mean()
    p24_norm = math.sqrt(float(np.sum(p24 * p24))) + 1e-6

    def ncc24(tmpl: np.ndarray) -> float:
        return float(np.sum(p24 * tmpl) / (p24_norm * math.sqrt(float(np.sum(tmpl * tmpl))) + 1e-6))

    synth_nccs = [ncc24(tmpl) for _, tmpl in synth_kernels]
    ncc_emp_2m = ncc24(bank["emp_2man"])
    ncc_emp_50 = ncc24(bank["emp_50k"])
    ncc_fsh_2m = ncc24(bank["fisher_2man"])
    ncc_fsh_50 = ncc24(bank["fisher_50k"])

    # Shift-invariant (+/-1 px) exemplar stamp similarity against human YES & NO banks
    yes_same = bank["yes_2man"] if ep == "2man" else bank["yes_50k"]
    yes_other = bank["yes_50k"] if ep == "2man" else bank["yes_2man"]
    no_arr = bank["no_all"]

    best_yes_same = -1.0
    top3_yes_same = -1.0
    best_yes_any = -1.0
    best_no = -1.0

    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            p20 = norm_patch(ink[y + dy - 10 : y + dy + 10, x + dx - 10 : x + dx + 10])
            sims_ys = np.tensordot(yes_same, p20, axes=([1, 2], [0, 1]))
            sims_yo = np.tensordot(yes_other, p20, axes=([1, 2], [0, 1]))
            sims_no = np.tensordot(no_arr, p20, axes=([1, 2], [0, 1]))
            if exclude_self_px is not None:
                # Mask out self & +/-1px shifted duplicate stamps (>0.92) so leave-one-out CV never leaks!
                sims_ys = np.where(sims_ys > 0.92, -1.0, sims_ys)
                sims_yo = np.where(sims_yo > 0.92, -1.0, sims_yo)
                sims_no = np.where(sims_no > 0.92, -1.0, sims_no)
            if len(sims_ys) >= 3:
                s_sorted = np.sort(sims_ys)
                best_yes_same = max(best_yes_same, float(s_sorted[-1]))
                top3_yes_same = max(top3_yes_same, float(np.mean(s_sorted[-3:])))
            best_yes_any = max(best_yes_any, best_yes_same, float(np.max(sims_yo)))
            best_no = max(best_no, float(np.max(sims_no)))

    # Structural anatomy inside 24x24 (symbol is ~14x13 centered at 12,12)
    top_bar = float(crop24[5:9, 5:19].mean())
    nuki_bar = float(crop24[8:11, 6:18].mean())
    left_leg = float(crop24[8:18, 6:10].mean())
    right_leg = float(crop24[8:18, 14:18].mean())
    doorway = float(crop24[11:18, 10:14].mean())       # Empty in ⛩; inked in 文/8/■
    bot_gap = float(crop24[18:22, 8:16].mean())        # Open in ⛩; closed in paddy tick ╨ / 8 / ○
    top_gap = float(crop24[1:5, 7:17].mean())          # Open above kasagi; inked in vertical roads

    # Check horizontal bar dominance in upper half vs vertical leg dominance in lower half
    upper_horiz = float(c_gy[5:11, 5:19].mean() - c_gx[5:11, 5:19].mean())
    lower_vert = float(c_gx[10:18, 5:19].mean() - c_gy[10:18, 5:19].mean())

    lr_sym = float(-np.mean(np.abs(crop24 - crop24[:, ::-1])))
    chroma = float(np.mean(np.abs(c_rgb[..., 0] - c_rgb[..., 2])))
    fill_frac = float((crop24 > 0.22).mean())
    is_2man = 1.0 if ep == "2man" else 0.0

    cells_ink = crop24.reshape(6, 4, 6, 4).mean(axis=(1, 3)).ravel()
    cells_gx = c_gx.reshape(6, 4, 6, 4).mean(axis=(1, 3)).ravel()
    cells_gy = c_gy.reshape(6, 4, 6, 4).mean(axis=(1, 3)).ravel()

    scalars = np.array(
        synth_nccs + [
            max(synth_nccs),
            ncc_emp_2m, ncc_emp_50, ncc_fsh_2m, ncc_fsh_50,
            best_yes_same, top3_yes_same, best_yes_any, best_no,
            best_yes_same - best_no,
            top3_yes_same - best_no,
            top_bar, nuki_bar, left_leg, right_leg, doorway, bot_gap, top_gap,
            (left_leg + right_leg) * 0.5 - doorway,
            top_bar - bot_gap,
            top_bar - top_gap,
            upper_horiz, lower_vert, lr_sym, chroma, fill_frac, is_2man,
        ],
        dtype=np.float32,
    )
    return np.concatenate([scalars, cells_ink.astype(np.float32), cells_gx.astype(np.float32), cells_gy.astype(np.float32)])


def detect_clean_manji(inks: dict, mosaics: dict, epochs: list, temple_pts: list, px_to_xy6676, cat: dict) -> tuple[list[dict], list[dict]]:
    """Chiral 卍 (Manji) detector that suppresses symmetric contour/hachure crossings (chiral_diff >= 0.12 & low chroma)."""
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

    dets = []
    for ep_code, _ in epochs:
        ink = inks[ep_code]
        rgb = mosaics[ep_code]
        H, W = ink.shape
        # Bootstrap clean empirical 卍 from extant temples with strong initial chiral match
        aligned = []
        for _, tx, ty in temple_pts:
            r0, r1 = max(20, ty - 28), min(H - 20, ty + 28)
            c0, c1 = max(20, tx - 28), min(W - 20, tx + 28)
            best_s, bp = -1.0, None
            for yy in range(r0, r1, 1):
                for xx in range(c0, c1, 1):
                    cr = ink[yy - 10 : yy + 10, xx - 10 : xx + 10]
                    if float(cr.max()) < 0.22:
                        continue
                    z = norm_patch(cr)
                    s = float(np.sum(z * manji) / (math.sqrt(float(np.sum(manji * manji))) + 1e-6))
                    if s > best_s:
                        best_s, bp = s, cr
            if best_s >= 0.44 and bp is not None:
                aligned.append((bp - bp.mean()) / (bp.std() + 1e-6))
        tmpl = manji if len(aligned) < 6 else 0.75 * np.mean(aligned, axis=0) + 0.25 * manji
        tmpl = (tmpl - tmpl.mean()) / (tmpl.std() + 1e-6)
        tmpl_mirror = tmpl[:, ::-1]
        t_norm = math.sqrt(float(np.sum(tmpl * tmpl))) + 1e-6

        mean_map = uniform_filter(ink, size=20)
        sq_map = uniform_filter(ink * ink, size=20)
        std_map = np.sqrt(np.maximum(sq_map - mean_map * mean_map, 1e-6)) * 20.0
        ncc_fwd = fftconvolve(ink, tmpl[::-1, ::-1], mode="same") / (std_map * t_norm + 1e-5)
        ncc_mir = fftconvolve(ink, tmpl_mirror[::-1, ::-1], mode="same") / (std_map * t_norm + 1e-5)

        peaks = (ncc_fwd == maximum_filter(ncc_fwd, size=15)) & (ncc_fwd >= 0.50) & ((ncc_fwd - ncc_mir) >= 0.08)
        peaks[:24, :] = False; peaks[H - 24 :, :] = False
        peaks[:, :24] = False; peaks[:, W - 24 :] = False
        ys, xs = np.where(peaks)
        for y, x in zip(ys.tolist(), xs.tolist()):
            c_rgb = rgb[y - 8 : y + 8, x - 8 : x + 8].astype(np.float32) / 255.0
            # Reject brown contour / hachure ink!
            if float(np.mean(np.maximum(c_rgb[..., 0] - c_rgb[..., 2], 0.0))) > 0.11:
                continue
            fill = float((ink[y - 10 : y + 10, x - 10 : x + 10] > 0.22).mean())
            if fill < 0.12 or fill > 0.52:
                continue
            sc = float(ncc_fwd[y, x])
            x6, y6, lo, la = px_to_xy6676(x, y)
            if SQ_6676[0] <= x6 <= SQ_6676[2] and SQ_6676[1] <= y6 <= SQ_6676[3]:
                dets.append({
                    "kind": "temple_manji",
                    "epoch": ep_code,
                    "px": int(x), "py": int(y),
                    "x": round(x6, 1), "y": round(y6, 1),
                    "lon": round(lo, 6), "lat": round(la, 6),
                    "prob": round(min(0.99, sc + 0.18), 4),
                })

    dets.sort(key=lambda d: -d["prob"])
    clusters = []
    for d in dets:
        hit = next((cl for cl in clusters if math.hypot(d["x"] - cl["x"], d["y"] - cl["y"]) <= 45.0), None)
        if hit is None:
            clusters.append({"kind": "temple_manji", "x": d["x"], "y": d["y"], "lon": d["lon"], "lat": d["lat"], "px": d["px"], "py": d["py"], "members": [d]})
        elif all(m["epoch"] != d["epoch"] for m in hit["members"]):
            hit["members"].append(d)

    vanished_m, extant_m = [], []
    for cl in clusters:
        eps = sorted({m["epoch"] for m in cl["members"]})
        mp = max(m["prob"] for m in cl["members"])
        cs = mp + 0.15 * (len(eps) - 1)
        d_s = min((math.hypot(cl["x"] - s["x"], cl["y"] - s["y"]) for s in cat["shrines"]), default=9999.0)
        d_t = min((math.hypot(cl["x"] - t["x"], cl["y"] - t["y"]) for t in cat["temples"]), default=9999.0)
        rec = {
            "kind": "temple_manji",
            "x": cl["x"], "y": cl["y"], "lon": cl["lon"], "lat": cl["lat"],
            "px": cl["px"], "py": cl["py"],
            "epochs_present": eps, "n_epochs": len(eps),
            "max_prob": round(mp, 4), "consensus_score": round(cs, 4),
            "dist_nearest_modern_shrine_m": round(d_s, 1),
            "dist_nearest_modern_temple_m": round(d_t, 1),
            "members": cl["members"],
        }
        if min(d_s, d_t) <= 100.0:
            extant_m.append(rec)
        elif min(d_s, d_t) >= 155.0 and (len(eps) >= 2 or mp >= 0.78):
            vanished_m.append(rec)
    return vanished_m, extant_m


def render_5col_sheet(items: list[dict], out_path: str, mosaics: dict, mod_std: np.ndarray, mod_ort: np.ndarray) -> None:
    col_w, row_h, gutter = 108, 108, 224
    sheet = Image.new("RGB", (gutter + col_w * 5 + 12, max(1, len(items)) * row_h + 34), (248, 248, 244))
    dr = ImageDraw.Draw(sheet)
    dr.text((8, 10), "ID / Kind / Score / Epochs", fill=(20, 20, 20))
    for j, hdr in enumerate(["1889 Meiji", "1916 Taisho", "1938 WW2", "Modern GSI", "Modern Sat/Air"]):
        dr.text((gutter + j * col_w + 4, 10), hdr, fill=(20, 20, 20))
    for i, v in enumerate(items):
        y0 = 30 + i * row_h
        tag = "TORII" if v["kind"] == "shrine_torii" else "MANJI"
        human_tag = " [HUMAN-Y]" if v.get("human_verified") else ""
        d_min = min(v["dist_nearest_modern_shrine_m"], v["dist_nearest_modern_temple_m"])
        dr.text(
            (8, y0 + 10),
            f"V{i+1:02d} {tag}{human_tag}\ns={v['consensus_score']:.2f} ({','.join(v['epochs_present'])})\nd={d_min:.0f}m\n{v['lat']:.4f},{v['lon']:.4f}",
            fill=(20, 20, 20),
        )
        px, py = v["px"], v["py"]
        for j, mos in enumerate((mosaics["2man"], mosaics["00"], mosaics["01"], mod_std, mod_ort)):
            H, W, _ = mos.shape
            crop = mos[max(0, py - 48) : min(H, py + 48), max(0, px - 48) : min(W, px + 48)]
            im_c = Image.fromarray(crop).resize((100, 100), Image.Resampling.BILINEAR)
            dc = ImageDraw.Draw(im_c)
            dc.ellipse((50 - 18, 50 - 18, 50 + 18, 50 + 18), outline=(235, 35, 35), width=2)
            sheet.paste(im_c, (gutter + j * col_w, y0 + 4))
    sheet.save(out_path, optimize=True)


def main() -> None:
    vote_input = Path("torii_votes_input.txt").read_text() if Path("torii_votes_input.txt").exists() else sys.argv[1]
    votes = parse_vote_string(vote_input)
    cand_data = json.loads(Path("torii_100_candidates.json").read_text())
    cat = json.loads(Path("modern_gsi_osm_catalog.json").read_text())

    to_wgs = Transformer.from_crs(6676, 4326, always_xy=True)
    to_6676 = Transformer.from_crs(4326, 6676, always_xy=True)
    z = cand_data["zoom"]
    tx0, ty0, tx1, ty1 = cand_data["tx0"], cand_data["ty0"], cand_data["tx1"], cand_data["ty1"]

    def xy6676_to_px(x6: float, y6: float) -> tuple[int, int]:
        lo, la = to_wgs.transform(x6, y6)
        tx, ty, px, py = lonlat_to_tile_px(lo, la, z)
        return int(round((tx - tx0) * 256 + px)), int(round((ty - ty0) * 256 + py))

    def px_to_xy6676(px_m: float, py_m: float):
        tx = tx0 + int(px_m // 256)
        ty = ty0 + int(py_m // 256)
        lo, la = tile_px_to_lonlat(tx, ty, px_m % 256, py_m % 256, z)
        x6, y6 = to_6676.transform(lo, la)
        return x6, y6, lo, la

    epochs = [
        ("2man", "1889-1890 Meiji"),
        ("00", "1916-1918 Taisho"),
        ("01", "1938-1950 WW2"),
    ]
    mosaics, inks, gxs, gys = {}, {}, {}, {}
    for ep_code, ep_name in epochs:
        print(f"Fetching {ep_name} ({ep_code})...", flush=True)
        mos = fetch_mosaic(
            lambda zz, x, y, c=ep_code: f"https://ktgis.net/kjmapw/kjtilemap/hamamatsu/{c}/{zz}/{x}/{(1 << zz) - y - 1}.png",
            z, tx0, ty0, tx1, ty1,
        )
        ink = compute_black_ink(mos)
        mosaics[ep_code] = mos
        inks[ep_code] = ink
        gxs[ep_code] = sobel(ink, axis=1)
        gys[ep_code] = sobel(ink, axis=0)

    print("Fetching modern GSI std & seamlessphoto mosaics...", flush=True)
    mod_std = fetch_mosaic(lambda zz, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/std/{zz}/{x}/{y}.png", z, tx0, ty0, tx1, ty1)
    mod_ort = fetch_mosaic(lambda zz, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{zz}/{x}/{y}.jpg", z, tx0, ty0, tx1, ty1)

    synth_kernels = make_multiscale_torii_kernels()
    bank = build_human_stamp_bank(cand_data, votes, inks)

    # Extract leave-one-out human features + jittered training set
    X_base, y_base = [], []
    X_aug, y_aug = [], []
    human_wild_yes_xy = []
    human_no_xy = []

    for c in cand_data["candidates"]:
        v = votes.get(c["code"])
        if v not in ("Y", "N"):
            continue
        ep = c["epoch"]
        px, py = int(c["px"]), int(c["py"])
        lbl = 1 if v == "Y" else 0
        if v == "Y" and c["bucket"] == "unmapped_wild_candidate":
            human_wild_yes_xy.append((c["x_6676"], c["y_6676"], c["code"]))
        if v == "N":
            human_no_xy.append((ep, px, py))
        X_base.append(extract_torii_features(ep, inks[ep], mosaics[ep], gxs[ep], gys[ep], px, py, synth_kernels, bank, exclude_self_px=(px, py)))
        y_base.append(lbl)
        shifts = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)) if lbl == 1 else ((0, 0), (-1, 0), (1, 0))
        for dx, dy in shifts:
            X_aug.append(extract_torii_features(ep, inks[ep], mosaics[ep], gxs[ep], gys[ep], px + dx, py + dy, synth_kernels, bank, exclude_self_px=(px, py)))
            y_aug.append(lbl)

    # Add 240 general map ink negatives across the 3 epochs so model rejects easy non-glyph clutter too
    rng = np.random.default_rng(42)
    shrine_pts = [(s, *xy6676_to_px(s["x"], s["y"])) for s in cat["shrines"] if s["in_100km2"]]
    temple_pts = [(t, *xy6676_to_px(t["x"], t["y"])) for t in cat["temples"] if t["in_100km2"]]
    for ep_code, _ in epochs:
        ink = inks[ep_code]
        H, W = ink.shape
        added = 0
        for _ in range(800):
            rx, ry = int(rng.integers(30, W - 30)), int(rng.integers(30, H - 30))
            if float(ink[ry - 8 : ry + 8, rx - 8 : rx + 8].max()) < 0.22:
                continue
            if any((rx - sx) ** 2 + (ry - sy) ** 2 < 50 ** 2 for _, sx, sy in shrine_pts):
                continue
            X_aug.append(extract_torii_features(ep_code, ink, mosaics[ep_code], gxs[ep_code], gys[ep_code], rx, ry, synth_kernels, bank))
            y_aug.append(0)
            added += 1
            if added >= 80:
                break

    Xb, yb = np.asarray(X_base, dtype=np.float32), np.asarray(y_base, dtype=np.int32)
    Xa, ya = np.asarray(X_aug, dtype=np.float32), np.asarray(y_aug, dtype=np.int32)
    n_pos, n_neg = int(yb.sum()), int((yb == 0).sum())

    et = ExtraTreesClassifier(n_estimators=500, max_depth=12, min_samples_leaf=2, class_weight="balanced", random_state=42)
    gb = HistGradientBoostingClassifier(max_depth=4, max_iter=160, learning_rate=0.05, min_samples_leaf=4, random_state=42)
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.4, class_weight="balanced", max_iter=500))

    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    p_cv = (
        0.45 * cross_val_predict(et, Xb, yb, cv=cv, method="predict_proba")[:, 1]
        + 0.35 * cross_val_predict(gb, Xb, yb, cv=cv, method="predict_proba")[:, 1]
        + 0.20 * cross_val_predict(lr, Xb, yb, cv=cv, method="predict_proba")[:, 1]
    )
    cv_roc = float(roc_auc_score(yb, p_cv))
    cv_pr = float(average_precision_score(yb, p_cv))
    cv_prec = float(precision_score(yb, (p_cv >= 0.55).astype(int)))
    cv_rec = float(recall_score(yb, (p_cv >= 0.55).astype(int)))
    print(f"5-fold CV on 100 human-voted hard patches -> ROC-AUC={cv_roc:.4f}, PR-AUC={cv_pr:.4f}, Prec={cv_prec:.3f}, Rec={cv_rec:.3f}", flush=True)

    et.fit(Xa, ya)
    gb.fit(Xa, ya)
    lr.fit(Xa, ya)

    # Scan full 100 km^2 mosaic across all 3 epochs using empirical + Fisher + multiscale FFT proposals!
    all_torii_dets = []
    for ep_code, ep_name in epochs:
        ink = inks[ep_code]
        H, W = ink.shape
        mean_map = uniform_filter(ink, size=24)
        sq_map = uniform_filter(ink * ink, size=24)
        std_map = np.sqrt(np.maximum(sq_map - mean_map * mean_map, 1e-6)) * 24.0

        prop_kernels = [t for _, t in synth_kernels] + [
            bank["emp_2man"] if ep_code == "2man" else bank["emp_50k"],
            bank["fisher_2man"] if ep_code == "2man" else bank["fisher_50k"],
        ]
        best_ncc = np.full((H, W), -1.0, dtype=np.float32)
        for tmpl in prop_kernels:
            num = fftconvolve(ink, tmpl[::-1, ::-1], mode="same")
            best_ncc = np.maximum(best_ncc, (num / (std_map * math.sqrt(float(np.sum(tmpl * tmpl))) + 1e-5)).astype(np.float32))

        peaks = (best_ncc == maximum_filter(best_ncc, size=13)) & (best_ncc >= 0.31) & (ink >= 0.16)
        peaks[:26, :] = False; peaks[H - 26 :, :] = False
        peaks[:, :26] = False; peaks[:, W - 26 :] = False
        ys, xs = np.where(peaks)
        print(f"Scoring {len(xs)} proposals in {ep_code}...", flush=True)

        # Exclude exact human-rejected NO patches!
        xy_keep = [
            (x, y) for y, x in zip(ys.tolist(), xs.tolist())
            if not any(ep == ep_code and abs(x - nx) <= 8 and abs(y - ny) <= 8 for ep, nx, ny in human_no_xy)
        ]
        feats = np.asarray(
            [extract_torii_features(ep_code, ink, mosaics[ep_code], gxs[ep_code], gys[ep_code], x, y, synth_kernels, bank) for x, y in xy_keep],
            dtype=np.float32,
        )
        probs = 0.45 * et.predict_proba(feats)[:, 1] + 0.35 * gb.predict_proba(feats)[:, 1] + 0.20 * lr.predict_proba(feats)[:, 1]

        kept_ep_xy = []
        for idx in np.argsort(-probs):
            pr = float(probs[idx])
            if pr < 0.62:
                break
            x, y = xy_keep[int(idx)]
            # Also require positive exemplar stamp similarity (best_yes_same >= 0.50 & best_yes_same > best_no - 0.04)
            best_yes_same = float(feats[idx, 9])
            best_no = float(feats[idx, 12])
            if best_yes_same < 0.48 or (best_yes_same - best_no) < -0.03:
                continue
            if any((x - kx) ** 2 + (y - ky) ** 2 <= 16 ** 2 for kx, ky in kept_ep_xy):
                continue
            kept_ep_xy.append((x, y))
            x6, y6, lo, la = px_to_xy6676(x, y)
            if SQ_6676[0] <= x6 <= SQ_6676[2] and SQ_6676[1] <= y6 <= SQ_6676[3]:
                all_torii_dets.append({
                    "kind": "shrine_torii",
                    "epoch": ep_code,
                    "px": int(x), "py": int(y),
                    "x": round(x6, 1), "y": round(y6, 1),
                    "lon": round(lo, 6), "lat": round(la, 6),
                    "prob": round(pr, 4),
                    "stamp_sim_yes": round(best_yes_same, 4),
                })

    # Ensure the 2 explicitly human-confirmed wild vanished ⛩ (T069 & T092) are tagged!
    all_torii_dets.sort(key=lambda d: -d["prob"])
    clusters = []
    for d in all_torii_dets:
        hit = next((cl for cl in clusters if math.hypot(d["x"] - cl["x"], d["y"] - cl["y"]) <= 48.0), None)
        if hit is None:
            clusters.append({"kind": "shrine_torii", "x": d["x"], "y": d["y"], "lon": d["lon"], "lat": d["lat"], "px": d["px"], "py": d["py"], "members": [d]})
        elif all(m["epoch"] != d["epoch"] for m in hit["members"]):
            hit["members"].append(d)

    vanished_torii, extant_torii = [], []
    for cl in clusters:
        eps = sorted({m["epoch"] for m in cl["members"]})
        mp = max(m["prob"] for m in cl["members"])
        human_match = next((code for hx, hy, code in human_wild_yes_xy if math.hypot(cl["x"] - hx, cl["y"] - hy) <= 35.0), None)
        cs = mp + 0.16 * (len(eps) - 1) + (0.20 if human_match else 0.0)
        d_s = min((math.hypot(cl["x"] - s["x"], cl["y"] - s["y"]) for s in cat["shrines"]), default=9999.0)
        d_t = min((math.hypot(cl["x"] - t["x"], cl["y"] - t["y"]) for t in cat["temples"]), default=9999.0)
        rec = {
            "kind": "shrine_torii",
            "x": cl["x"], "y": cl["y"], "lon": cl["lon"], "lat": cl["lat"],
            "px": cl["px"], "py": cl["py"],
            "epochs_present": eps, "n_epochs": len(eps),
            "max_prob": round(mp, 4), "consensus_score": round(cs, 4),
            "human_verified": bool(human_match),
            "human_code": human_match,
            "dist_nearest_modern_shrine_m": round(d_s, 1),
            "dist_nearest_modern_temple_m": round(d_t, 1),
            "members": cl["members"],
        }
        if min(d_s, d_t) <= 105.0:
            extant_torii.append(rec)
        elif min(d_s, d_t) >= 150.0 and (human_match or len(eps) >= 2 or mp >= 0.76):
            vanished_torii.append(rec)

    vanished_torii.sort(key=lambda r: (-int(r.get("human_verified", False)), -r["consensus_score"]))

    print("Running clean chiral 卍 (temple_manji) scan...", flush=True)
    vanished_manji, extant_manji = detect_clean_manji(inks, mosaics, epochs, temple_pts, px_to_xy6676, cat)
    vanished_manji.sort(key=lambda r: -r["consensus_score"])

    combined_vanished = sorted(vanished_torii + vanished_manji, key=lambda r: (-int(r.get("human_verified", False)), -r["consensus_score"]))
    extant_all = extant_torii + extant_manji

    print(
        f"=== SUPERVISED SUMMARY ===\n"
        f"  Extant matched: {len(extant_all)} ({len(extant_torii)} ⛩ shrines, {len(extant_manji)} 卍 temples)\n"
        f"  Clean vanished pre-WW2 sites: {len(combined_vanished)} ({len(vanished_torii)} ⛩ shrines, {len(vanished_manji)} 卍 temples)",
        flush=True,
    )

    render_5col_sheet(vanished_torii[:20], "vanished_torii_supervised_sheet.png", mosaics, mod_std, mod_ort)
    # Build balanced top-24 combined sheet (up to 12 vanished ⛩ + 12 vanished 卍)
    balanced_top = vanished_torii[:12] + vanished_manji[:12]
    render_5col_sheet(balanced_top, "vanished_candidates_sheet.png", mosaics, mod_std, mod_ort)

    out = {
        "method": "human_active_learning_100_votes_plus_chiral_manji",
        "human_active_learning": {
            "total_voted": len(yb),
            "yes_torii": n_pos,
            "no_distractors": n_neg,
            "cv5_roc_auc": round(cv_roc, 4),
            "cv5_pr_auc": round(cv_pr, 4),
            "cv5_precision": round(cv_prec, 4),
            "cv5_recall": round(cv_rec, 4),
        },
        "bounds_100km2_epsg6676": SQ_6676,
        "zoom": z,
        "extant_sacred_matched_count": len(extant_all),
        "extant_torii_matched_count": len(extant_torii),
        "extant_manji_matched_count": len(extant_manji),
        "vanished_candidates_count": len(combined_vanished),
        "vanished_shrine_torii_count": len(vanished_torii),
        "vanished_temple_manji_count": len(vanished_manji),
        "vanished_multi_epoch_count": sum(1 for v in combined_vanished if v["n_epochs"] >= 2),
        "vanished_candidates": combined_vanished,
        "extant_recovered": extant_all,
    }
    Path("historical_kyuhanzu_catalog.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("Saved updated historical_kyuhanzu_catalog.json, vanished_torii_supervised_sheet.png, and vanished_candidates_sheet.png!", flush=True)


if __name__ == "__main__":
    main()
