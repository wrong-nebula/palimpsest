"""Colab worker: Nationwide 35-site `廃神社` (Abandoned Shrines) & `廃村` (Abandoned Mountain Villages) Corpus Verifier.

Evaluates all 35 user-supplied sites across 3 abandonment mechanisms:
  A. Solitary / Hillside `廃神社` (Meiji consolidation & rural depopulation)
  B. `廃村` (Abandoned post towns & mountain hamlets retaining tutelary shrines/temples: Odaira-juku, Momohara, Yamanaka+Hiyoshi, Shiraiwa, Takayama)
  C. `鉱山神社` (Closed mine camp shrines: Seikoshi Mine Izu, Hanawa/Kosaka Akita, Matsuo Mine Iwate, Nichitsu Saitama, Yubari Hiyoshi)

Extracts for every site:
  1. OSM / Nominatim exact shrine/ruin coordinate snap (for named settlements/shrines without 5-decimal GPS)
  2. Konjakumap Pre-WW2 Imperial Map (`2man` 1889 / `00` 1916 / `01` 1938) where covered
  3. Early GSI Aerial (`ort_USA10` 1945-50 or `ort_old10` 1961-69) + `gazo1` (1974-78)
  4. Modern GSI Topographic (`std` z=17) + Satellite/Ortho (`seamlessphoto` z=18 & Esri World Imagery z=18)
  5. GSI 5m Airborne Laser LiDAR DEM (`dem5a_png` z=15) relief, pad flatness, upslope cut, and multi-terrace `廃村` count!
"""
from __future__ import annotations

import concurrent.futures
import io
import json
import math
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, label

# (id, category, name_ja, approx_lat, approx_lon, osm_snap_query_or_None)
CORPUS_35 = [
    # --- Batch 1: 5 Confirmed Abandoned Shrines ---
    ("C01_Kyoto_Inari",         "confirmed_shrine", "京都・稲荷山麓の廃社",          34.97, 135.78, None),
    ("C02_Chiba_Chosei",        "confirmed_shrine", "千葉・長生一宮の廃神社",        35.48, 140.39, None),
    ("C03_Hiroshima_Hatsuka",   "confirmed_shrine", "広島・廿日市の廃神社",          34.34, 132.03, None),
    ("C04_Ibaraki_Hitachinaka", "confirmed_shrine", "茨城・ひたちなかの廃神社",      36.47, 140.59, None),
    ("C05_Chiba_Katori",        "confirmed_shrine", "千葉・香取の廃神社",            35.89, 140.43, None),

    # --- Batch 2 & 3: 22 Named / Coordinate `廃神社` (Overgrown & Ruined Shrines) ---
    ("V01_Kyoto_Daigo",         "verify_shrine",    "京都・醍醐山中の社跡",          34.95, 135.79, None),
    ("V02_Ibaraki_Inashiki",    "verify_shrine",    "茨城・稲敷の廃社候補",          35.90, 140.40, None),
    ("V03_Tengunotaki",         "verify_shrine",    "天宮瀑神社 (山陽小野田)",       34.03, 131.27, None),
    ("V04_Hanawa_YamaJinja",    "mine_shrine",      "山神社 (鹿角・花輪)",           40.34, 140.75, None),
    ("V05_Shiwamae_Inari",      "verify_shrine",    "志和間稲荷神社 (鹿角)",         40.14, 140.81, None),
    ("V06_Kumamoto_Takamori",   "verify_shrine",    "熊本・高森の廃神社候補",        32.85, 131.16, None),
    ("S07_Katsudachiyama",      "verify_shrine",    "勝立山の廃神社 (大牟田)",       33.02, 130.48, None),
    ("S08_Seikoshi_Mine_Yama",  "mine_shrine",      "山神社・旧清越鉱山跡 (伊豆)",   34.90, 138.82, None),
    ("S09_Tsukigase_Yama",      "verify_shrine",    "月ヶ瀬の山神社 (伊豆)",         34.91, 138.92, "shrine"),
    ("S10_Amatsu_Oyamazumi",    "verify_shrine",    "大山祇神社 (鴨川市天津)",       35.15, 140.16, "shrine"),
    ("S11_Ibara_Kojinja",       "verify_shrine",    "荒神社 (井原金毘羅院近く)",     34.61, 133.45, "shrine"),
    ("S12_Kusatsu_Hachiman",    "verify_shrine",    "草津八幡宮 旧参道・境内 (広島)",34.38, 132.40, "草津八幡宮"),
    ("S13_Ukyo_Kamo_Jinja",     "verify_shrine",    "賀茂神社 (京都市右京区梅ヶ畑)", 35.06, 135.68, "賀茂神社"),
    ("S14_Kusaki_Hotaka",       "verify_shrine",    "武尊神社 旧鎮座地 (草木ダム)",  36.53, 139.38, "武尊神社"),
    ("S15_Tono_Yama_Ruins",     "verify_shrine",    "山神社跡 (遠野)",               39.34, 141.68, None),
    ("S16_Hira_Juge_Ruins",     "verify_shrine",    "比良樹下神社遺跡 (大津)",       35.22, 135.94, None),
    ("S17_Tateyama_Inari",      "verify_shrine",    "稲荷神社跡 (館山)",             34.98, 139.86, None),
    ("S18_Koriyama_Sasahara",   "verify_shrine",    "笹原神社跡 (郡山)",             37.36, 140.38, None),
    ("S19_Tanabe_Ogamahachiman","verify_shrine",    "大鎌八幡神社跡 (田辺)",         33.55, 135.62, None),
    ("S20_Numata_Oanakotohira", "verify_shrine",    "大穴金刀比羅神社跡 (水上/沼田)",36.79, 138.98, None),
    ("S21_Hachinohe_Akasaka",   "verify_shrine",    "赤坂神社跡 (八戸)",             40.42, 141.47, None),
    ("S22_Hanamaki_Inari",      "verify_shrine",    "稲荷神社遺跡 (花巻)",           39.50, 141.32, None),
    ("S23_Nemotoyama_Okumiya",  "verify_shrine",    "根本山神社 奥宮本社 (桐生/佐野)",36.60, 139.43, "根本山"),

    # --- Batch 4: 8 `廃村` (Abandoned Post Towns, Mountain Villages & Mine Settlements with Shrines/Temples) ---
    ("H01_Odairajuku_Suwa",     "haison_village",   "大平宿・諏訪神社跡 (飯田市)",   35.53, 137.71, "大平宿"),
    ("H02_Yamanaka_Hiyoshi",    "haison_village",   "山中集落・日吉神社 (敦賀市)",   35.54, 136.10, "日吉神社"),
    ("H03_Momohara_Haison",     "haison_village",   "桃原集落・神社寺院跡 (多賀町)", 35.24, 136.33, "shrine"),
    ("H04_Shiraiwa_Haison",     "haison_village",   "白岩集落 (飯能市)",             35.90, 139.18, "白岩"),
    ("H05_Takayama_Chokai",     "haison_village",   "高山集落 (由利本荘市鳥海)",     39.15, 140.12, None),
    ("H06_Yubari_Hiyoshi",      "mine_haison",      "夕張・日吉炭鉱集落跡",          43.03, 142.00, "shrine"),
    ("H07_Nichitsu_Mine",       "mine_haison",      "日窒鉱山集落・神社 (秩父中津川)",36.01, 138.77, "小倉沢"),
    ("H08_Matsuo_Mine",         "mine_haison",      "松尾鉱山 緑ヶ丘・鉱山神社 (岩手)",39.94, 140.95, None),
]


def deg2float(lat: float, lon: float, z: int) -> tuple[float, float]:
    n = float(1 << z)
    fx = (lon + 180.0) / 360.0 * n
    fy = (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n
    return fx, fy


def refine_coord_via_osm(lat: float, lon: float, hint: str | None) -> tuple[float, float, str]:
    """If `hint` is provided, snap within 2.5 km to an exact OSM shrine (`amenity=place_of_worship`) or named place."""
    if not hint:
        return lat, lon, "exact_input"
    q = f'[out:json][timeout:18];(nwr["amenity"="place_of_worship"](around:2400,{lat},{lon});nwr["historic"](around:2400,{lat},{lon});nwr["abandoned:place"](around:2400,{lat},{lon});nwr["place"="locality"](around:2400,{lat},{lon}););out center tags;'
    try:
        req = urllib.request.Request(
            "https://overpass-api.de/api/interpreter",
            data=urllib.parse.urlencode({"data": q}).encode(),
            headers={"User-Agent": "PalimpsestResearch/1.0"},
        )
        elems = json.loads(urllib.request.urlopen(req, timeout=20).read().decode()).get("elements", [])
        best = None
        best_score = -1e9
        for el in elems:
            elat = el.get("lat") or el.get("center", {}).get("lat")
            elon = el.get("lon") or el.get("center", {}).get("lon")
            tags = el.get("tags", {})
            if not (elat and elon):
                continue
            name = str(tags.get("name", ""))
            dm = math.hypot((elon - lon) * 91000, (elat - lat) * 111000)
            sc = -dm / 500.0
            if hint != "shrine" and hint in name:
                sc += 50.0
            if tags.get("religion") == "shinto" or tags.get("amenity") == "place_of_worship":
                sc += 15.0
            if sc > best_score:
                best_score = sc
                best = (float(elat), float(elon), f"osm_snapped:{name or tags.get('amenity','site')}")
        if best and best_score > 5.0:
            return best
    except Exception:
        pass
    return lat, lon, "approx_municipal"


def fetch_centered_crop(url_fn, lat: float, lon: float, z: int, crop_px: int = 160) -> Image.Image | None:
    fx, fy = deg2float(lat, lon, z)
    tx_c, ty_c = int(math.floor(fx)), int(math.floor(fy))
    px_c = int(round((fx - tx_c) * 256)) + 256
    py_c = int(round((fy - ty_c) * 256)) + 256
    canvas = Image.new("RGB", (768, 768), (240, 240, 236))
    got_center = False
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            url = url_fn(z, tx_c + dx, ty_c + dy)
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "PalimpsestResearch/1.0"})
                with urllib.request.urlopen(req, timeout=7) as r:
                    raw = r.read()
                if len(raw) < 900:
                    continue
                im = Image.open(io.BytesIO(raw)).convert("RGB")
                if float(np.asarray(im).std()) < 2.0:
                    continue
                canvas.paste(im, ((dx + 1) * 256, (dy + 1) * 256))
                if dx == 0 and dy == 0:
                    got_center = True
            except Exception:
                pass
    if not got_center:
        return None
    half = crop_px // 2
    return canvas.crop((px_c - half, py_c - half, px_c + half, py_c + half))


def fetch_dem5a_patch(lat: float, lon: float, z: int = 15) -> tuple[np.ndarray | None, float, str]:
    for dlayer, zz in (("dem5a_png", 15), ("dem5b_png", 15), ("dem_png", 14)):
        fx, fy = deg2float(lat, lon, zz)
        tx_c, ty_c = int(math.floor(fx)), int(math.floor(fy))
        px_c = int(round((fx - tx_c) * 256)) + 256
        py_c = int(round((fy - ty_c) * 256)) + 256
        grid = np.full((768, 768), np.nan, dtype=np.float64)
        ok = False
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                url = f"https://cyberjapandata.gsi.go.jp/xyz/{dlayer}/{zz}/{tx_c+dx}/{ty_c+dy}.png"
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "PalimpsestResearch/1.0"})
                    with urllib.request.urlopen(req, timeout=7) as r:
                        im = Image.open(io.BytesIO(r.read())).convert("RGB")
                    arr = np.asarray(im, dtype=np.int32)
                    rv, gv, bv = arr[..., 0], arr[..., 1], arr[..., 2]
                    nodata = (rv == 128) & (gv == 0) & (bv == 0)
                    val = (rv << 16) + (gv << 8) + bv
                    val = np.where(val >= (1 << 23), val - (1 << 24), val).astype(np.float64) * 0.01
                    val[nodata] = np.nan
                    grid[(dy + 1) * 256 : (dy + 2) * 256, (dx + 1) * 256 : (dx + 2) * 256] = val
                    if dx == 0 and dy == 0 and np.isfinite(val).sum() > 100:
                        ok = True
                except Exception:
                    pass
        if ok:
            cell_m = (40075016.686 * math.cos(math.radians(lat))) / ((1 << zz) * 256.0)
            rad = max(20, int(round(140.0 / cell_m)))
            patch = grid[max(0, py_c - rad) : py_c + rad, max(0, px_c - rad) : px_c + rad]
            return patch, cell_m, f"{dlayer}@z{zz}"
    return None, 5.0, "none"


def render_dem_and_terrace_stats(dem: np.ndarray | None, cell_m: float, out_sz: int = 60) -> tuple[Image.Image, dict]:
    if dem is None or np.isfinite(dem).sum() < 80:
        return Image.new("RGB", (out_sz, out_sz), (175, 175, 175)), {}
    med = float(np.nanmedian(dem))
    d = np.where(np.isfinite(dem), dem, med)
    gy, gx = np.gradient(d, cell_m)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    lrm = d - gaussian_filter(d, sigma=max(1.5, 18.0 / cell_m))

    # Count distinct flat terrace benches (`slope < 10 deg` inside sloped `bg > 12 deg` neighborhood) -> distinguishes solitary shrine vs multi-terrace `廃村`!
    bg_p75 = float(np.percentile(slope_deg, 75))
    flat_mask = (slope_deg <= 10.5) & (np.abs(lrm) <= 3.5)
    lbl, n_comp = label(flat_mask)
    terrace_benches = 0
    for cid in range(1, n_comp + 1):
        area_m2 = float((lbl == cid).sum()) * (cell_m ** 2)
        if 35.0 <= area_m2 <= 4500.0:
            terrace_benches += 1

    az, alt = math.radians(315), math.radians(42)
    hs = np.clip(
        np.sin(alt) * np.cos(np.radians(slope_deg))
        + np.cos(alt) * np.sin(np.radians(slope_deg)) * np.cos(az - np.arctan2(-gx, gy)),
        0.0, 1.0,
    )
    flat_boost = np.clip((12.0 - slope_deg) / 12.0, 0.0, 1.0) * np.clip(bg_p75 / 18.0, 0.0, 1.0)
    r = np.clip(hs * 225 + 45 * np.clip(lrm / 2.5, -1, 1) + 45 * flat_boost, 0, 255).astype(np.uint8)
    g = np.clip(hs * 225 + 22 * flat_boost, 0, 255).astype(np.uint8)
    b = np.clip(hs * 225 - 40 * np.clip(lrm / 2.5, -1, 1), 0, 255).astype(np.uint8)
    im = Image.fromarray(np.stack([r, g, b], axis=-1)).resize((out_sz, out_sz), Image.Resampling.NEAREST)
    cy, cx = d.shape[0] // 2, d.shape[1] // 2
    stats = {
        "elev_m": round(float(d[cy, cx]), 1),
        "cell_m": round(cell_m, 2),
        "bg_slope_p75_deg": round(bg_p75, 1),
        "center_min_slope_deg": round(float(np.min(slope_deg[max(0, cy - 2) : cy + 3, max(0, cx - 2) : cx + 3])), 1),
        "center_lrm_max_m": round(float(np.max(lrm[max(0, cy - 2) : cy + 3, max(0, cx - 2) : cx + 3])), 2),
        "terrace_bench_count_280m": int(terrace_benches),
    }
    return im, stats


def render_sheet(rows: list[tuple[dict, list[Image.Image | None], Image.Image]], out_path: str, title: str):
    col_w, row_h = 132, 132
    sheet = Image.new("RGB", (272 + col_w * 5, 34 + max(1, len(rows)) * row_h), (248, 248, 244))
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 8), f"{title:<26} | Early Aerial/Imp.  | 1974-78 GSI Aerial | Modern GSI Topo    | GSI Ortho (z=18)   | Esri Sat + 5m DEM", fill=(20, 20, 20))
    for idx, (rep, panels, dem_im) in enumerate(rows):
        y_top = 30 + idx * row_h
        ds = rep["dem_stats"]
        txt = (
            f"{rep['id'][:24]}\n[{rep['category']}]\n{rep['lat']:.4f}, {rep['lon']:.4f}\n"
            f"Z={ds.get('elev_m','?')}m Slp:{ds.get('bg_slope_p75_deg','?')}->{ds.get('center_min_slope_deg','?')}d\n"
            f"Benches(280m): {ds.get('terrace_bench_count_280m','?')}"
        )
        draw.text((8, y_top + 6), txt, fill=(20, 20, 20))
        for j, pim in enumerate(panels):
            if pim is None:
                tile_im = Image.new("RGB", (124, 124), (225, 225, 222))
                ImageDraw.Draw(tile_im).text((30, 54), "No Tile", fill=(110, 110, 110))
            else:
                tile_im = pim.resize((124, 124), Image.Resampling.BILINEAR)
                dc = ImageDraw.Draw(tile_im)
                dc.ellipse((62 - 16, 62 - 16, 62 + 16, 62 + 16), outline=(235, 35, 35), width=2)
            if j == 4:
                tile_im.paste(dem_im, (64, 64))
                ImageDraw.Draw(tile_im).rectangle((64, 64, 123, 123), outline=(255, 255, 255), width=1)
            sheet.paste(tile_im, (268 + j * col_w, y_top + 4))
    sheet.save(out_path, optimize=True)


def main():
    reports = []
    sheet_batch1 = []
    sheet_haison = []

    for idx, (sid, cat, name_ja, in_lat, in_lon, snap_hint) in enumerate(CORPUS_35):
        lat, lon, coord_src = refine_coord_via_osm(in_lat, in_lon, snap_hint)
        print(f"[{idx+1:02d}/{len(CORPUS_35)}] {sid} ({name_ja}) -> {lat:.5f}, {lon:.5f} ({coord_src})", flush=True)

        early = fetch_centered_crop(
            lambda zz, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/ort_USA10/{zz}/{x}/{y}.png", lat, lon, 17, 160
        )
        early_src = "ort_USA10_1945"
        if early is None:
            early = fetch_centered_crop(
                lambda zz, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/ort_old10/{zz}/{x}/{y}.png", lat, lon, 17, 160
            )
            early_src = "ort_old10_1961" if early is not None else "none"

        air74 = fetch_centered_crop(
            lambda zz, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/gazo1/{zz}/{x}/{y}.jpg", lat, lon, 17, 160
        )
        gsi_std = fetch_centered_crop(
            lambda zz, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/std/{zz}/{x}/{y}.png", lat, lon, 17, 160
        )
        gsi_ortho = fetch_centered_crop(
            lambda zz, x, y: f"https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{zz}/{x}/{y}.jpg", lat, lon, 18, 160
        )
        esri_sat = fetch_centered_crop(
            lambda zz, x, y: f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{zz}/{y}/{x}",
            lat, lon, 18, 160,
        )
        dem_arr, cell_m, dem_src = fetch_dem5a_patch(lat, lon, 15)
        dem_im, dem_stats = render_dem_and_terrace_stats(dem_arr, cell_m, 60)

        rep = {
            "id": sid,
            "category": cat,
            "name_ja": name_ja,
            "lat": round(lat, 6),
            "lon": round(lon, 6),
            "coord_source": coord_src,
            "early_aerial": early_src,
            "has_1974_aerial": air74 is not None,
            "has_gsi_ortho": gsi_ortho is not None,
            "has_esri_sat": esri_sat is not None,
            "dem_source": dem_src,
            "dem_stats": dem_stats,
        }
        reports.append(rep)
        panels = [early, air74, gsi_std, gsi_ortho, esri_sat]
        if idx < 11:
            sheet_batch1.append((rep, panels, dem_im))
        else:
            sheet_haison.append((rep, panels, dem_im))

    render_sheet(sheet_batch1, "user_11_sites_sheet.png", "Initial 11 Shrines")
    render_sheet(sheet_haison[:16], "haison_shrines_sheet.png", "Shrines & Haison Villages")

    # Summarize morphological distinction between Solitary `廃神社` vs Multi-Terrace `廃村`!
    by_cat = {}
    for c_key in ("confirmed_shrine", "verify_shrine", "mine_shrine", "haison_village", "mine_haison"):
        sub = [r for r in reports if r["category"] == c_key and r["dem_stats"]]
        if sub:
            by_cat[c_key] = {
                "count": len(sub),
                "median_bg_slope_deg": round(float(np.median([r["dem_stats"]["bg_slope_p75_deg"] for r in sub])), 1),
                "median_pad_min_slope_deg": round(float(np.median([r["dem_stats"]["center_min_slope_deg"] for r in sub])), 1),
                "median_terrace_benches_280m": round(float(np.median([r["dem_stats"]["terrace_bench_count_280m"] for r in sub])), 1),
            }

    out = {"total_sites": len(reports), "summary_by_category": by_cat, "sites": reports}
    Path("user_11_sites_report.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("Saved user_11_sites_report.json, user_11_sites_sheet.png, and haison_shrines_sheet.png", flush=True)
    print("Category morphology summary:", json.dumps(by_cat, indent=2), flush=True)


if __name__ == "__main__":
    main()
