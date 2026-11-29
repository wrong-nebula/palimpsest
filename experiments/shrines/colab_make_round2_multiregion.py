"""Generate Round-2 Multi-Symbol & Multi-Region Active-Learning Deck (160 patches: ⛩ Torii, 卍 Temple, 文 School, ⛏ Mine).

Uses the Round-1 human-supervised ⛩ classifier + empirical templates to mine high-value post-Round-1 boundary & wild discovery
patches across FOUR diverse Japanese regions:
  1. Hamamatsu / Enshu Mountains (Shizuoka 400 km^2 LiDAR belt: 2man, 00, 01)
  2. Ina / Southern Alps Mountain Valleys (Nagano `ina`: 00, 01 — classic 廃村 & mountain shrine terrain)
  3. Kyoto Higashiyama / Fushimi Mountains (`keihansin`: 2man, 00, 01 — dense historic shrines & temples)
  4. Toyo / Besshi Copper Mine Mountains (Ehime `toyo`: 00, 01 — classic 鉱山 ⛏ + 鉱山神社 ⛩ + 廃村 文!)
"""
from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, maximum_filter, sobel, uniform_filter
from scipy.signal import fftconvolve
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier

from colab_make_torii_100 import (
    compute_black_ink,
    fetch_mosaic,
    lonlat_to_tile_px,
    make_multiscale_torii_kernels,
    png_b64,
    tile_px_to_lonlat,
)
from colab_train_from_votes import build_human_stamp_bank, extract_torii_features, norm_patch, parse_vote_string


def make_extra_symbol_templates() -> dict[str, np.ndarray]:
    """Synthetic 20x20 templates at Zoom 16 for 卍 (Temple), 文 (Pre-war School), and ⛏ (Imperial Mine crossed picks)."""
    ps = 20
    # 1. 卍 (Temple)
    manji = np.zeros((ps, ps), dtype=np.float32)
    manji[4:16, 9:11] = 1.0
    manji[9:11, 4:16] = 1.0
    manji[4:6, 4:10] = 0.95
    manji[14:16, 10:16] = 0.95
    manji[10:16, 4:6] = 0.95
    manji[4:10, 14:16] = 0.95
    manji = gaussian_filter(manji, 0.6)
    manji = (manji - manji.mean()) / (manji.std() + 1e-6)

    # 2. 文 (School / 学校): top vertical dot + horizontal bar + diagonal X cross in lower body
    bun = np.zeros((ps, ps), dtype=np.float32)
    bun[3:6, 9:11] = 1.0
    bun[6:8, 4:16] = 1.1
    for i in range(9):
        r = 7 + i
        c1 = 13 - i
        c2 = 6 + i
        bun[r : r + 2, max(2, c1 - 1) : min(18, c1 + 1)] = 1.0
        bun[r : r + 2, max(2, c2) : min(18, c2 + 2)] = 1.0
    bun = gaussian_filter(bun, 0.6)
    # Penalize parallel outer pillars so ⛩ doesn't score as 文
    bun[10:16, 4:6] -= 0.45
    bun[10:16, 14:16] -= 0.45
    bun = (bun - bun.mean()) / (bun.std() + 1e-6)

    # 3. ⛏ / ⚒ (Mine / 鉱山 crossed picks): two diagonal crossed handles + curved pick heads at upper-left & upper-right
    mine = np.zeros((ps, ps), dtype=np.float32)
    for i in range(12):
        r = 4 + i
        c1 = 4 + i
        c2 = 15 - i
        mine[r : r + 2, c1 : c1 + 2] = 1.0
        mine[r : r + 2, max(2, c2 - 1) : c2 + 1] = 1.0
    # Upper pick-head hooks at top-left (4..8, 3..7) and top-right (4..8, 13..17)
    mine[4:8, 3:6] = 1.05
    mine[3:6, 5:8] = 0.95
    mine[4:8, 14:17] = 1.05
    mine[3:6, 12:15] = 0.95
    mine = gaussian_filter(mine, 0.6)
    # Penalize horizontal top bar at center (separates ⛏ from 文 and ⛩!)
    mine[5:8, 8:12] -= 0.65
    mine = (mine - mine.mean()) / (mine.std() + 1e-6)

    return {"manji": manji, "bun": bun, "mine": mine}


def fft_ncc_20(ink: np.ndarray, tmpl: np.ndarray) -> np.ndarray:
    mean_map = uniform_filter(ink, size=20)
    sq_map = uniform_filter(ink * ink, size=20)
    std_map = np.sqrt(np.maximum(sq_map - mean_map * mean_map, 1e-6)) * 20.0
    t_norm = math.sqrt(float(np.sum(tmpl * tmpl))) + 1e-6
    return (fftconvolve(ink, tmpl[::-1, ::-1], mode="same") / (std_map * t_norm + 1e-5)).astype(np.float32)


def make_card(c_meta: dict, mos: np.ndarray, mod_std: np.ndarray) -> dict:
    H, W, _ = mos.shape
    px, py = c_meta["px"], c_meta["py"]
    g_half = 22
    glyph_rgb = mos[max(0, py - g_half) : min(H, py + g_half), max(0, px - g_half) : min(W, px + g_half)]
    im_glyph = Image.fromarray(glyph_rgb).resize((132, 132), Image.Resampling.NEAREST)
    dg = ImageDraw.Draw(im_glyph)
    dg.line((66, 0, 66, 12), fill=(235, 45, 45), width=2)
    dg.line((66, 120, 66, 132), fill=(235, 45, 45), width=2)
    dg.line((0, 66, 12, 66), fill=(235, 45, 45), width=2)
    dg.line((120, 66, 132, 66), fill=(235, 45, 45), width=2)

    c_half = 68
    ctx_rgb = mos[max(0, py - c_half) : min(H, py + c_half), max(0, px - c_half) : min(W, px + c_half)]
    im_ctx = Image.fromarray(ctx_rgb)
    ImageDraw.Draw(im_ctx).ellipse((c_half - 22, c_half - 22, c_half + 22, c_half + 22), outline=(235, 40, 40), width=2)

    mod_rgb = mod_std[max(0, py - c_half) : min(H, py + c_half), max(0, px - c_half) : min(W, px + c_half)]
    im_mod = Image.fromarray(mod_rgb)
    ImageDraw.Draw(im_mod).ellipse((c_half - 22, c_half - 22, c_half + 22, c_half + 22), outline=(30, 120, 240), width=2)

    out = dict(c_meta)
    out.pop("px_local", None)
    out.pop("py_local", None)
    out["glyph_b64"] = png_b64(im_glyph)
    out["ctx_b64"] = png_b64(im_ctx)
    out["mod_b64"] = png_b64(im_mod)
    return out


def main() -> None:
    votes = parse_vote_string(Path("torii_votes_input.txt").read_text())
    r1_cands = json.loads(Path("torii_100_candidates.json").read_text())
    already_voted_ll = [(c["lat"], c["lon"], c["epoch"]) for c in r1_cands["candidates"]]

    # Train Round-1 ⛩ ensemble quickly on the 100 human-voted patches
    z = 16
    tx0_h, ty0_h, tx1_h, ty1_h = r1_cands["tx0"], r1_cands["ty0"], r1_cands["tx1"], r1_cands["ty1"]
    synth_kernels = make_multiscale_torii_kernels()
    extra_tmpls = make_extra_symbol_templates()

    r1_inks, r1_mos, r1_gx, r1_gy = {}, {}, {}, {}
    for ep in ("2man", "00", "01"):
        mos = fetch_mosaic(
            lambda zz, x, y, c=ep: f"https://ktgis.net/kjmapw/kjtilemap/hamamatsu/{c}/{zz}/{x}/{(1 << zz) - y - 1}.png",
            z, tx0_h, ty0_h, tx1_h, ty1_h,
        )
        ink = compute_black_ink(mos)
        r1_mos[ep], r1_inks[ep] = mos, ink
        r1_gx[ep], r1_gy[ep] = sobel(ink, axis=1), sobel(ink, axis=0)

    bank = build_human_stamp_bank(r1_cands, votes, r1_inks)
    X_tr, y_tr = [], []
    for c in r1_cands["candidates"]:
        v = votes.get(c["code"])
        if v not in ("Y", "N"):
            continue
        ep, px, py = c["epoch"], int(c["px"]), int(c["py"])
        lbl = 1 if v == "Y" else 0
        for dx, dy in (((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)) if lbl == 1 else ((0, 0),)):
            X_tr.append(extract_torii_features(ep, r1_inks[ep], r1_mos[ep], r1_gx[ep], r1_gy[ep], px + dx, py + dy, synth_kernels, bank, exclude_self_px=(px, py)))
            y_tr.append(lbl)

    et = ExtraTreesClassifier(n_estimators=400, max_depth=12, min_samples_leaf=2, class_weight="balanced", random_state=42).fit(np.asarray(X_tr), np.asarray(y_tr))
    gb = HistGradientBoostingClassifier(max_depth=4, max_iter=150, learning_rate=0.05, min_samples_leaf=4, random_state=42).fit(np.asarray(X_tr), np.asarray(y_tr))

    # Define 4 diverse multi-region scan windows (~6x6 to 10x10 tiles each at z=16 -> ~140 km^2 total multi-region coverage!)
    #   1. Shizuoka Outer Mountain Ring North (Mori-machi / Haruno forested mountains, outside inner 100km2!)
    #   2. Ina / Southern Alps foothills (Nagano `ina`)
    #   3. Kyoto Fushimi-Inari & Higashiyama (`keihansin`)
    #   4. Besshi Copper Mine & Toyo Mountains (Ehime `toyo` — rich in ⛏ mines + mountain ⛩/卍/文!)
    cat = json.loads(Path("modern_gsi_osm_catalog.json").read_text())
    to_wgs_6676 = None
    try:
        from pyproj import Transformer
        to_wgs_6676 = Transformer.from_crs(6676, 4326, always_xy=True)
    except Exception:
        pass
    outer_shrines_ll = []
    if to_wgs_6676 is not None:
        for s in cat.get("shrines", []):
            if not s.get("in_100km2", False):
                slo, sla = to_wgs_6676.transform(s["x"], s["y"])
                outer_shrines_ll.append((sla, slo))
    # Plus classic Kyoto Higashiyama/Fushimi & Tokyo Ome & Chikuho shrine coordinates for multi-region positive anchors
    known_extra_shrines_ll = outer_shrines_ll + [
        (34.97, 135.77), (34.98, 135.78), (34.99, 135.77), (35.00, 135.78),
        (35.01, 135.78), (34.99, 135.78), (34.96, 135.77), (35.79, 139.26),
        (35.79, 139.24), (35.80, 139.27), (33.66, 130.70), (33.67, 130.72),
    ]

    windows = [
        {"folder": "hamamatsu", "short": "Shizuoka-Mt", "label": "Shizuoka Mori/Kakegawa Mtns", "epochs": [("01", "1938 WW2"), ("00", "1916 Taisho"), ("2man", "1889 Meiji")], "lat_c": 34.84, "lon_c": 137.96, "half_tiles": 5},
        {"folder": "hamamatsu", "short": "Shizuoka-Core", "label": "Shizuoka Survey Square", "epochs": [("01", "1938 WW2"), ("2man", "1889 Meiji")], "lat_c": 34.77, "lon_c": 137.96, "half_tiles": 4},
        {"folder": "tokyo50", "short": "Tokyo-Ome", "label": "Tokyo Ome / Okutama Foothills", "epochs": [("00", "1921 Taisho"), ("01", "1944 WW2")], "lat_c": 35.79, "lon_c": 139.26, "half_tiles": 3},
        {"folder": "keihansin", "short": "Kyoto-East", "label": "Kyoto Fushimi / Higashiyama", "epochs": [("2man", "1889 Meiji 1:20k"), ("00", "1922 Taisho"), ("01", "1937 Showa")], "lat_c": 34.98, "lon_c": 135.78, "half_tiles": 3},
        {"folder": "fukuoka", "short": "Fukuoka-Chikuho", "label": "Fukuoka Chikuho Coal Basin (筑豊炭田)", "epochs": [("01", "1936 Showa")], "lat_c": 33.66, "lon_c": 130.71, "half_tiles": 4},
    ]

    pools = {"torii": [], "manji": [], "bun": [], "mine": []}
    rendered_cards = []

    for win in windows:
        tx_c, ty_c, _, _ = lonlat_to_tile_px(win["lon_c"], win["lat_c"], z)
        ht = win["half_tiles"]
        tx0, tx1 = tx_c - ht, tx_c + ht
        ty0, ty1 = ty_c - ht, ty_c + ht
        print(f"Scanning {win['label']} ({win['folder']} {tx1-tx0+1}x{ty1-ty0+1} tiles)...", flush=True)
        mod_std = fetch_mosaic(lambda zz, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/std/{zz}/{x}/{y}.png", z, tx0, ty0, tx1, ty1)

        for ep_code, ep_lbl in win["epochs"]:
            mos = fetch_mosaic(
                lambda zz, x, y, fd=win["folder"], c=ep_code: f"https://ktgis.net/kjmapw/kjtilemap/{fd}/{c}/{zz}/{x}/{(1 << zz) - y - 1}.png",
                z, tx0, ty0, tx1, ty1,
            )
            # Skip if this region/epoch tile sheet is mostly blank white (>92% >242)
            if float((mos > 242).mean()) > 0.90:
                print(f"  [skip] {win['folder']}/{ep_code} blank coverage", flush=True)
                continue
            ink = compute_black_ink(mos)
            gx, gy = sobel(ink, axis=1), sobel(ink, axis=0)
            H, W = ink.shape

            def px_to_ll(px_m: int, py_m: int) -> tuple[float, float]:
                tx = tx0 + (px_m // 256)
                ty = ty0 + (py_m // 256)
                return tile_px_to_lonlat(tx, ty, px_m % 256, py_m % 256, z)

            # 1. Post-Round-1 ⛩ proposals (both high-confidence wild discoveries & active-learning uncertainty margin 0.42..0.72!)
            mean_map = uniform_filter(ink, size=24)
            sq_map = uniform_filter(ink * ink, size=24)
            std_map = np.sqrt(np.maximum(sq_map - mean_map * mean_map, 1e-6)) * 24.0
            emp_k = bank["emp_2man"] if ep_code == "2man" else bank["emp_50k"]
            fsh_k = bank["fisher_2man"] if ep_code == "2man" else bank["fisher_50k"]
            best_ncc = np.full((H, W), -1.0, dtype=np.float32)
            for tmpl in [emp_k, fsh_k] + [t for _, t in synth_kernels]:
                num = fftconvolve(ink, tmpl[::-1, ::-1], mode="same")
                best_ncc = np.maximum(best_ncc, (num / (std_map * math.sqrt(float(np.sum(tmpl * tmpl))) + 1e-5)).astype(np.float32))
            peaks = (best_ncc == maximum_filter(best_ncc, size=15)) & (best_ncc >= 0.32) & (ink >= 0.16)
            peaks[:30, :] = False; peaks[H - 30 :, :] = False; peaks[:, :30] = False; peaks[:, W - 30 :] = False
            ys, xs = np.where(peaks)
            if len(xs) > 0:
                feats = np.asarray([extract_torii_features(ep_code, ink, mos, gx, gy, x, y, synth_kernels, bank) for y, x in zip(ys.tolist(), xs.tolist())], dtype=np.float32)
                probs = 0.55 * et.predict_proba(feats)[:, 1] + 0.45 * gb.predict_proba(feats)[:, 1]
                adj_scores = probs.copy()
                near_shrine_mask = np.zeros(len(xs), dtype=bool)
                for ii_p, (yy_p, xx_p) in enumerate(zip(ys.tolist(), xs.tolist())):
                    cr24 = ink[yy_p - 12 : yy_p + 12, xx_p - 12 : xx_p + 12]
                    l_leg = float(cr24[9:18, 6:10].max(axis=1).mean())
                    r_leg = float(cr24[9:18, 14:18].max(axis=1).mean())
                    stem_below_nuki = float(cr24[12:19, 11:13].mean())
                    if min(l_leg, r_leg) >= 0.25 and stem_below_nuki <= 0.50 * min(l_leg, r_leg):
                        adj_scores[ii_p] += 0.24
                    elif stem_below_nuki > 0.78 * max(min(l_leg, r_leg), 0.1):
                        adj_scores[ii_p] -= 0.25  # Demote obvious center-spine Kanji (里, 墓, 福)
                    lo_p, la_p = px_to_ll(int(xx_p), int(yy_p))
                    if any(abs(la_p - sla) < 0.0011 and abs(lo_p - slo) < 0.0013 for sla, slo in known_extra_shrines_ll):
                        near_shrine_mask[ii_p] = True
                        adj_scores[ii_p] += 0.28
                # Balanced selection: up to 8 near-extant multi-region ⛩ positives + up to 8 wild post-R1 candidates/boundary negatives
                pos_idx = [i for i in np.argsort(-adj_scores).tolist() if near_shrine_mask[i] and probs[i] >= 0.42][:9]
                wild_idx = [i for i in np.argsort(-adj_scores).tolist() if (not near_shrine_mask[i]) and probs[i] >= 0.56][:8]
                for idx in pos_idx + wild_idx:
                    x, y = int(xs[idx]), int(ys[idx])
                    lo, la = px_to_ll(x, y)
                    if any(ep == ep_code and math.hypot(la - a_la, lo - a_lo) < 0.0004 for a_la, a_lo, ep in already_voted_ll):
                        continue
                    pools["torii"].append(make_card({
                        "target_kind": "torii",
                        "region_folder": win["folder"],
                        "region_short": win["short"],
                        "region_label": win["label"],
                        "epoch": ep_code,
                        "epoch_label": ep_lbl,
                        "px": x, "py": y,
                        "lon": round(lo, 6), "lat": round(la, 6),
                        "score": round(float(adj_scores[idx]), 4),
                        "bucket_note": "MultiReg-Anchor" if near_shrine_mask[idx] else "Wild-Discovery/HardNeg",
                    }, mos, mod_std))

            # 2. 卍 (Manji), 文 (School), and ⛏ (Mine) proposals!
            ncc_bun_map = fft_ncc_20(ink, extra_tmpls["bun"])
            for kind_k, thr, max_per_ep in (("manji", 0.44, 7), ("bun", 0.41, 6), ("mine", 0.36, 8)):
                ncc_m = ncc_bun_map if kind_k == "bun" else fft_ncc_20(ink, extra_tmpls[kind_k])
                if kind_k == "mine":
                    ncc_m = ncc_m - 0.55 * np.maximum(ncc_bun_map, 0.0)
                pk = (ncc_m == maximum_filter(ncc_m, size=17)) & (ncc_m >= thr) & (ink >= 0.18)
                pk[:30, :] = False; pk[H - 30 :, :] = False; pk[:, :30] = False; pk[:, W - 30 :] = False
                pys, pxs = np.where(pk)
                sc_vals = ncc_m[pys, pxs]
                kept = 0
                for ii in np.argsort(-sc_vals).tolist():
                    x, y = int(pxs[ii]), int(pys[ii])
                    c_rgb = mos[y - 8 : y + 8, x - 8 : x + 8].astype(np.float32) / 255.0
                    if float(np.mean(np.maximum(c_rgb[..., 0] - c_rgb[..., 2], 0.0))) > 0.10:
                        continue
                    sub16 = ink[y - 8 : y + 8, x - 8 : x + 8] > 0.24
                    core_px = int(sub16.sum())
                    if core_px < 26 or core_px > 115:
                        continue
                    # Enforce minimum 9x9 glyph span (eliminates 3px dot specks + peripheral border noise!)
                    ry_idx, rx_idx = np.where(sub16)
                    if (ry_idx.max() - ry_idx.min()) < 8 or (rx_idx.max() - rx_idx.min()) < 8:
                        continue
                    # Reject isolated border clutter where center 8x8 is empty
                    if int(sub16[4:12, 4:12].sum()) < 10:
                        continue
                    if kind_k == "mine":
                        # Crossed picks ⛏ has strong X-crossing at center (6..10, 6..10), pick hooks at upper corners,
                        # and NO horizontal roof bar across top center (2..5, 6..10) or bottom box!
                        if float(ink[y - 6 : y - 3, x - 2 : x + 3].mean()) > 0.28:
                            continue
                        if float(ink[y + 4 : y + 7, x - 3 : x + 3].mean()) > 0.28:
                            continue
                        # Must sit in isolated white halo (not a continuous contour or road crossing!)
                        halo = float(np.concatenate([ink[y - 11 : y - 9, x - 8 : x + 8].ravel(), ink[y + 9 : y + 11, x - 8 : x + 8].ravel()]).mean())
                        if halo > 0.16:
                            continue
                    lo, la = px_to_ll(x, y)
                    pools[kind_k].append(make_card({
                        "target_kind": kind_k,
                        "region_folder": win["folder"],
                        "region_short": win["short"],
                        "region_label": win["label"],
                        "epoch": ep_code,
                        "epoch_label": ep_lbl,
                        "px": x, "py": y,
                        "lon": round(lo, 6), "lat": round(la, 6),
                        "score": round(float(sc_vals[ii]), 4),
                        "bucket_note": f"{kind_k}-cand",
                    }, mos, mod_std))
                    kept += 1
                    if kept >= max_per_ep:
                        break

    # Deduplicate spatially & select balanced 150-card Round-2 deck: 80 ⛩ + 35 卍 + 25 文 + 10 ⛏
    quotas = [("torii", 80), ("manji", 35), ("bun", 25), ("mine", 10)]
    final_cards = []
    rng = np.random.default_rng(20261126)
    for kind_k, q in quotas:
        arr = pools[kind_k]
        # Interleave across regions & sort by score within region so every region is represented!
        by_reg = {}
        for item in arr:
            by_reg.setdefault(item["region_short"], []).append(item)
        for rlist in by_reg.values():
            rlist.sort(key=lambda d: -d["score"])
        merged = []
        if kind_k == "mine":
            merged = sorted(arr, key=lambda d: (-int("Mine" in d["region_label"] or "Coal" in d["region_label"]), -d["score"]))
        else:
            for step in range(max((len(v) for v in by_reg.values()), default=0)):
                for rshort in sorted(by_reg.keys()):
                    if step < len(by_reg[rshort]):
                        merged.append(by_reg[rshort][step])
        dedup = []
        for item in merged:
            if any(math.hypot(item["lat"] - d["lat"], item["lon"] - d["lon"]) < 0.0008 and item["epoch"] == d["epoch"] for d in dedup):
                continue
            dedup.append(item)
            if len(dedup) >= q:
                break
        print(f"Selected {len(dedup)}/{q} for {kind_k} across {len(by_reg)} regions", flush=True)
        final_cards.extend(dedup)

    # Shuffle deterministically within target_kind blocks or overall? Keep grouped OR slightly interleaved?
    # Grouping by target_kind (all ⛩ together, then 卍, then 文, then ⛏) is WAY faster for human brain Y/N rhythm!!
    for idx, card in enumerate(final_cards, start=1):
        card["id"] = idx
        card["code"] = f"R{idx:03d}"

    out = {"count": len(final_cards), "candidates": final_cards}
    Path("symbol_r2_candidates.json").write_text(json.dumps(out, ensure_ascii=False))
    print(f"Saved symbol_r2_candidates.json ({len(final_cards)} multi-region candidates)!", flush=True)


if __name__ == "__main__":
    main()
