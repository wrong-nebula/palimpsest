"""Lightweight zero-disk-cache GSI `experimental_bvmap` + OSM shrine & hard-negative catalog builder.

Extracts across the 400 km^2 Shizuoka study region (20x20 km around the 10x10 km LiDAR square):
  - Modern GSI Shinto shrines (`symbol` ftCode=3231 + `label` annoCtg=661 names)
  - Modern GSI Stone staircases / ishidan (`road` ftCode in {2731,2732,2733,2734})
  - Modern GSI Buddhist temples (`symbol` ftCode=3232 + `label` annoCtg=662)
  - Modern GSI Historic / Castle ruins (`symbol` ftCode in {6341, 6342})
  - Hard-negative anchors: tea plantations (`6313`), graveyards (`6301`), high towers (`4201`, `8105`),
    monuments (`4104`), plus OSM `power=tower` and `shinto` shrines.
"""
from __future__ import annotations

import concurrent.futures
import json
import math
import struct
import urllib.request
from pathlib import Path

from pyproj import Transformer

try:
    from experiments.shrines.kokudo_tiles import tile_for_xy
except ImportError:
    from kokudo_tiles import tile_for_xy

SQ_6676 = [-55200.0, -141000.0, -45200.0, -131000.0]   # 10x10 km (100 km^2) Colab survey square
REG_6676 = [-60200.0, -146000.0, -40200.0, -126000.0]  # 20x20 km (400 km^2) regional ring


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    res, shift = 0, 0
    while True:
        b = buf[pos]
        pos += 1
        res |= (b & 0x7F) << shift
        if not (b & 0x80):
            return res, pos
        shift += 7


def _iter_fields(buf: bytes):
    pos, end = 0, len(buf)
    while pos < end:
        tag, pos = _read_varint(buf, pos)
        fn, wire = tag >> 3, tag & 7
        if wire == 0:
            val, pos = _read_varint(buf, pos)
        elif wire == 1:
            val = buf[pos : pos + 8]
            pos += 8
        elif wire == 2:
            ln, pos = _read_varint(buf, pos)
            val = buf[pos : pos + ln]
            pos += ln
        elif wire == 5:
            val = buf[pos : pos + 4]
            pos += 4
        else:
            raise ValueError(f"Unsupported wire type {wire}")
        yield fn, wire, val


def _parse_val(buf: bytes):
    for fn, _, v in _iter_fields(buf):
        if fn == 1:
            return v.decode("utf-8", "replace")
        if fn == 2:
            return struct.unpack("<f", v)[0]
        if fn == 3:
            return struct.unpack("<d", v)[0]
        if fn in (4, 5):
            return v
        if fn == 6:
            return (v >> 1) ^ -(v & 1)
        if fn == 7:
            return bool(v)
    return None


def parse_mvt(data: bytes, keep_layers: set[str]) -> dict[str, list[dict]]:
    layers: dict[str, list[dict]] = {}
    for fn, _, lbuf in _iter_fields(data):
        if fn != 3:
            continue
        name, extent, keys, vals, raw_feats = "", 4096, [], [], []
        for lfn, _, lv in _iter_fields(lbuf):
            if lfn == 1:
                name = lv.decode("utf-8", "replace")
            elif lfn == 2:
                raw_feats.append(lv)
            elif lfn == 3:
                keys.append(lv.decode("utf-8", "replace"))
            elif lfn == 4:
                vals.append(_parse_val(lv))
            elif lfn == 5:
                extent = lv
        if name not in keep_layers:
            continue
        feats = []
        for fbuf in raw_feats:
            tags, gtype, geom = [], 0, []
            for ffn, _, fv in _iter_fields(fbuf):
                if ffn == 2:
                    p = 0
                    while p < len(fv):
                        tv, p = _read_varint(fv, p)
                        tags.append(tv)
                elif ffn == 3:
                    gtype = fv
                elif ffn == 4:
                    p = 0
                    while p < len(fv):
                        gv, p = _read_varint(fv, p)
                        geom.append(gv)
            props = {keys[tags[i]]: vals[tags[i + 1]] for i in range(0, len(tags) - 1, 2)}
            pts = []
            p, cx, cy = 0, 0, 0
            while p < len(geom):
                cmd_len = geom[p]
                p += 1
                cmd, cnt = cmd_len & 7, cmd_len >> 3
                if cmd in (1, 2):
                    for _ in range(cnt):
                        dx = (geom[p] >> 1) ^ -(geom[p] & 1)
                        dy = (geom[p + 1] >> 1) ^ -(geom[p + 1] & 1)
                        p += 2
                        cx += dx
                        cy += dy
                        pts.append((cx / extent, cy / extent))
            if pts:
                feats.append({"gtype": gtype, "props": props, "pts": pts})
        layers[name] = feats
    return layers


def tile_pt_to_lonlat(z: int, tx: int, ty: int, fx: float, fy: float) -> tuple[float, float]:
    n = float(1 << z)
    lon = (tx + fx) / n * 360.0 - 180.0
    lat_rad = math.atan(math.sinh(math.pi * (1.0 - 2.0 * (ty + fy) / n)))
    return lon, math.degrees(lat_rad)


def deg2tile(lat: float, lon: float, z: int) -> tuple[int, int]:
    n = 1 << z
    tx = int((lon + 180.0) / 360.0 * n)
    ty = int((1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n)
    return tx, ty


def fetch_tile(args: tuple[int, int, int]) -> tuple[int, int, int, dict[str, list[dict]]]:
    z, tx, ty = args
    url = f"https://cyberjapandata.gsi.go.jp/xyz/experimental_bvmap/{z}/{tx}/{ty}.pbf"
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "PalimpsestResearch/1.0"})
            with urllib.request.urlopen(req, timeout=15) as r:
                raw = r.read()
            return z, tx, ty, parse_mvt(raw, {"symbol", "label", "road", "structurel"})
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return z, tx, ty, {}
        except Exception:
            if attempt == 2:
                return z, tx, ty, {}
    return z, tx, ty, {}


def dedup_points(items: list[dict], radius_m: float = 18.0) -> list[dict]:
    """Deduplicate MVT boundary-clipped repeats within `radius_m`."""
    kept: list[dict] = []
    r2 = radius_m * radius_m
    for it in items:
        x, y = it["x"], it["y"]
        dup = False
        for k in kept:
            if (x - k["x"]) ** 2 + (y - k["y"]) ** 2 <= r2:
                if it.get("name") and not k.get("name"):
                    k["name"] = it["name"]
                dup = True
                break
        if not dup:
            kept.append(it)
    return kept


def main() -> None:
    to_wgs = Transformer.from_crs(6676, 4326, always_xy=True)
    to_6676 = Transformer.from_crs(4326, 6676, always_xy=True)

    # First check z=15 vs z=16 on center tile (28940, 13004) to pick minimum zoom with 100% symbol completeness
    _, _, _, l15 = fetch_tile((15, 28940, 13004))
    s15 = sum(1 for f in l15.get("symbol", []) if f["props"].get("ftCode") == 3231 and 0 <= f["pts"][0][0] <= 1 and 0 <= f["pts"][0][1] <= 1)
    st15 = sum(1 for f in l15.get("road", []) if f["props"].get("ftCode") in (2731, 2732, 2733, 2734))
    s16, st16 = 0, 0
    for dx in (0, 1):
        for dy in (0, 1):
            _, _, _, l16 = fetch_tile((16, 28940 * 2 + dx, 13004 * 2 + dy))
            s16 += sum(1 for f in l16.get("symbol", []) if f["props"].get("ftCode") == 3231 and 0 <= f["pts"][0][0] <= 1 and 0 <= f["pts"][0][1] <= 1)
            st16 += sum(1 for f in l16.get("road", []) if f["props"].get("ftCode") in (2731, 2732, 2733, 2734))
    print(f"Zoom completeness check on sample area -> z15: shrines={s15}, stairs={st15} | z16: shrines={s16}, stairs={st16}")

    z = 16 if (s16 > s15 or st16 > st15) else 15
    # Wait: let's check tile count at z=15 vs z=16 over REG_6676 (400 km^2)
    lons, lats = [], []
    for x in (REG_6676[0], REG_6676[2]):
        for y in (REG_6676[1], REG_6676[3]):
            lo, la = to_wgs.transform(x, y)
            lons.append(lo)
            lats.append(la)
    tx0, ty0 = deg2tile(max(lats), min(lons), z)
    tx1, ty1 = deg2tile(min(lats), max(lons), z)
    jobs = [(z, tx, ty) for tx in range(tx0, tx1 + 1) for ty in range(ty0, ty1 + 1)]
    print(f"Harvesting GSI experimental_bvmap at z={z} across {len(jobs)} tiles (zero disk cache)...")

    gsi_shrines, gsi_temples, gsi_schools, gsi_ruins, gsi_towers, gsi_graves, gsi_tea, gsi_stairs = (
        [], [], [], [], [], [], [], []
    )
    shrine_labels, temple_labels, school_labels = [], [], []

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        for z_, tx, ty, layers in ex.map(fetch_tile, jobs):
            for f in layers.get("symbol", []):
                fx, fy = f["pts"][0]
                if not (-0.02 <= fx <= 1.02 and -0.02 <= fy <= 1.02):
                    continue
                lon, lat = tile_pt_to_lonlat(z_, tx, ty, fx, fy)
                x, y = to_6676.transform(lon, lat)
                if not (REG_6676[0] <= x <= REG_6676[2] and REG_6676[1] <= y <= REG_6676[3]):
                    continue
                in_100 = (SQ_6676[0] <= x <= SQ_6676[2]) and (SQ_6676[1] <= y <= SQ_6676[3])
                ft = f["props"].get("ftCode")
                rec = {"x": round(x, 2), "y": round(y, 2), "lon": round(lon, 6), "lat": round(lat, 6), "in_100km2": in_100, "ftCode": ft}
                if ft == 3231:
                    gsi_shrines.append(rec)
                elif ft == 3232:
                    gsi_temples.append(rec)
                elif ft in (3241, 3242, 3243, 3244):
                    gsi_schools.append(rec)
                elif ft in (6341, 6342, 4104):
                    gsi_ruins.append(rec)
                elif ft == 8105:
                    gsi_towers.append(rec)
                elif ft == 6301:
                    gsi_graves.append(rec)
                elif ft == 6313:
                    gsi_tea.append(rec)

            for f in layers.get("label", []):
                ctg = f["props"].get("annoCtg")
                if ctg in (661, 662, 885):
                    fx, fy = f["pts"][0]
                    if not (-0.05 <= fx <= 1.05 and -0.05 <= fy <= 1.05):
                        continue
                    lon, lat = tile_pt_to_lonlat(z_, tx, ty, fx, fy)
                    x, y = to_6676.transform(lon, lat)
                    if not (REG_6676[0] <= x <= REG_6676[2] and REG_6676[1] <= y <= REG_6676[3]):
                        continue
                    in_100 = (SQ_6676[0] <= x <= SQ_6676[2]) and (SQ_6676[1] <= y <= SQ_6676[3])
                    lrec = {
                        "x": round(x, 2), "y": round(y, 2),
                        "lon": round(lon, 6), "lat": round(lat, 6),
                        "in_100km2": in_100,
                        "name": f["props"].get("knj", ""),
                        "kana": f["props"].get("kana", ""),
                    }
                    if ctg == 661:
                        shrine_labels.append(lrec)
                    elif ctg == 662:
                        temple_labels.append(lrec)
                    elif ctg == 885:
                        school_labels.append(lrec)

            for f in layers.get("structurel", []):
                if f["props"].get("ftCode") == 4201:  # High tower
                    fx = sum(p[0] for p in f["pts"]) / len(f["pts"])
                    fy = sum(p[1] for p in f["pts"]) / len(f["pts"])
                    lon, lat = tile_pt_to_lonlat(z_, tx, ty, fx, fy)
                    x, y = to_6676.transform(lon, lat)
                    if REG_6676[0] <= x <= REG_6676[2] and REG_6676[1] <= y <= REG_6676[3]:
                        in_100 = (SQ_6676[0] <= x <= SQ_6676[2]) and (SQ_6676[1] <= y <= SQ_6676[3])
                        gsi_towers.append({"x": round(x, 2), "y": round(y, 2), "lon": round(lon, 6), "lat": round(lat, 6), "in_100km2": in_100, "ftCode": 4201})

            for f in layers.get("road", []):
                if f["props"].get("ftCode") in (2731, 2732, 2733, 2734) and len(f["pts"]) >= 2:
                    p0, p1 = f["pts"][0], f["pts"][-1]
                    lon0, lat0 = tile_pt_to_lonlat(z_, tx, ty, p0[0], p0[1])
                    lon1, lat1 = tile_pt_to_lonlat(z_, tx, ty, p1[0], p1[1])
                    x0, y0 = to_6676.transform(lon0, lat0)
                    x1, y1 = to_6676.transform(lon1, lat1)
                    xm, ym = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                    if REG_6676[0] <= xm <= REG_6676[2] and REG_6676[1] <= ym <= REG_6676[3]:
                        length_m = math.hypot(x1 - x0, y1 - y0)
                        gsi_stairs.append({
                            "x": round(xm, 2), "y": round(ym, 2),
                            "x0": round(x0, 2), "y0": round(y0, 2),
                            "x1": round(x1, 2), "y1": round(y1, 2),
                            "length_m": round(length_m, 1),
                            "in_100km2": (SQ_6676[0] <= xm <= SQ_6676[2]) and (SQ_6676[1] <= ym <= SQ_6676[3]),
                        })

    gsi_shrines = dedup_points(gsi_shrines, 20.0)
    gsi_temples = dedup_points(gsi_temples, 20.0)
    gsi_schools = dedup_points(gsi_schools, 25.0)
    gsi_ruins = dedup_points(gsi_ruins, 20.0)
    gsi_towers = dedup_points(gsi_towers, 20.0)
    gsi_graves = dedup_points(gsi_graves, 25.0)
    gsi_tea = dedup_points(gsi_tea, 60.0)  # thin dense tea symbols to >=60 m spacing
    gsi_stairs = dedup_points(gsi_stairs, 12.0)
    shrine_labels = dedup_points(shrine_labels, 25.0)
    temple_labels = dedup_points(temple_labels, 25.0)
    school_labels = dedup_points(school_labels, 25.0)

    # Attach nearest GSI shrine label within 90 m; also add standalone named GSI shrines (`annoCtg=661`)
    # where GSI omitted the generic 3231 icon (large named precincts)
    for s in gsi_shrines:
        best_lbl, best_d = "", 90.0
        for lb in shrine_labels:
            d = math.hypot(s["x"] - lb["x"], s["y"] - lb["y"])
            if d < best_d and lb["name"]:
                best_d, best_lbl = d, lb["name"]
        s["name"] = best_lbl
    for lb in shrine_labels:
        if not any(math.hypot(lb["x"] - s["x"], lb["y"] - s["y"]) <= 90.0 for s in gsi_shrines):
            gsi_shrines.append({
                "x": lb["x"], "y": lb["y"], "lon": lb["lon"], "lat": lb["lat"],
                "in_100km2": lb["in_100km2"], "ftCode": "label_661", "name": lb["name"],
            })
    for s in gsi_shrines:
        stair_dists = [math.hypot(s["x"] - st["x"], s["y"] - st["y"]) for st in gsi_stairs]
        s["has_mapped_ishidan_65m"] = bool(stair_dists and min(stair_dists) <= 65.0)
        s["kokudo_tile"] = tile_for_xy(s["x"], s["y"])["tile"]

    # Attach nearest GSI temple label within 110 m AND add standalone named GSI temples (`annoCtg=662`, e.g. 油山寺!)
    # where GSI prints the full temple name + 4104 monument halls instead of a generic 3232 卍 symbol
    for tm in gsi_temples:
        best_lbl, best_d = "", 110.0
        for lb in temple_labels:
            d = math.hypot(tm["x"] - lb["x"], tm["y"] - lb["y"])
            if d < best_d and lb["name"]:
                best_d, best_lbl = d, lb["name"]
        tm["name"] = best_lbl
        tm["source"] = "gsi_3232"
    for lb in temple_labels:
        if not any(math.hypot(lb["x"] - tm["x"], lb["y"] - tm["y"]) <= 110.0 for tm in gsi_temples):
            gsi_temples.append({
                "x": lb["x"], "y": lb["y"], "lon": lb["lon"], "lat": lb["lat"],
                "in_100km2": lb["in_100km2"], "ftCode": "label_662", "name": lb["name"], "source": "gsi_label_662",
            })
    # Also include 4104 cultural-property / pagoda monument halls within 380 m of a named temple (e.g. upper halls of 油山寺)
    named_temples_snapshot = [tm for tm in gsi_temples if tm.get("name")]
    for rn in gsi_ruins:
        if rn.get("ftCode") == 4104:
            near_named = [
                (math.hypot(rn["x"] - tm["x"], rn["y"] - tm["y"]), tm["name"])
                for tm in named_temples_snapshot
            ]
            near_named.sort()
            if near_named and near_named[0][0] <= 380.0:
                gsi_temples.append({
                    "x": rn["x"], "y": rn["y"], "lon": rn["lon"], "lat": rn["lat"],
                    "in_100km2": rn["in_100km2"], "ftCode": "precinct_4104",
                    "name": f"{near_named[0][1]} (境内文化財)", "source": "gsi_precinct_4104",
                })

    # Attach/merge GSI school symbols + school labels (`annoCtg=885`)
    for sc in gsi_schools:
        best_lbl, best_d = "", 120.0
        for lb in school_labels:
            d = math.hypot(sc["x"] - lb["x"], sc["y"] - lb["y"])
            if d < best_d and lb["name"]:
                best_d, best_lbl = d, lb["name"]
        sc["name"] = best_lbl
        sc["kokudo_tile"] = tile_for_xy(sc["x"], sc["y"])["tile"]
    for lb in school_labels:
        if not any(math.hypot(lb["x"] - sc["x"], lb["y"] - sc["y"]) <= 120.0 for sc in gsi_schools):
            gsi_schools.append({
                "x": lb["x"], "y": lb["y"], "lon": lb["lon"], "lat": lb["lat"],
                "in_100km2": lb["in_100km2"], "ftCode": "label_885", "name": lb["name"],
                "kokudo_tile": tile_for_xy(lb["x"], lb["y"])["tile"],
            })

    # Merge with OSM shrines & OSM temples (`osm_catalog.json`)
    osm_path = Path("experiments/shrines/osm_catalog.json")
    osm = json.loads(osm_path.read_text()) if osm_path.exists() else {}
    merged_shrines = [dict(s, source=s.get("source", "gsi")) for s in gsi_shrines]
    osm_only = 0
    for os_s in osm.get("shrines_400km2", []):
        dists = [math.hypot(os_s["x"] - gs["x"], os_s["y"] - gs["y"]) for gs in gsi_shrines]
        if dists and min(dists) <= 45.0:
            idx = int(min(range(len(dists)), key=dists.__getitem__))
            if not merged_shrines[idx].get("name") and os_s["tags"].get("name"):
                merged_shrines[idx]["name"] = os_s["tags"]["name"]
            merged_shrines[idx]["source"] = "gsi+osm"
        else:
            osm_only += 1
            merged_shrines.append({
                "x": os_s["x"], "y": os_s["y"], "lon": os_s["lon"], "lat": os_s["lat"],
                "in_100km2": os_s["in_100km2"], "name": os_s["tags"].get("name", ""),
                "has_mapped_ishidan_65m": any(math.hypot(os_s["x"] - st["x"], os_s["y"] - st["y"]) <= 65.0 for st in gsi_stairs),
                "kokudo_tile": tile_for_xy(os_s["x"], os_s["y"])["tile"],
                "source": "osm_only",
            })

    merged_temples = [dict(tm) for tm in gsi_temples]
    osm_temples_added = 0
    for os_t in osm.get("temples_400km2", []):
        dists = [math.hypot(os_t["x"] - gt["x"], os_t["y"] - gt["y"]) for gt in merged_temples]
        tname = (os_t.get("tags") or {}).get("name", "")
        if dists and min(dists) <= 55.0:
            idx = int(min(range(len(dists)), key=dists.__getitem__))
            if not merged_temples[idx].get("name") and tname:
                merged_temples[idx]["name"] = tname
            merged_temples[idx]["source"] = f"{merged_temples[idx].get('source','gsi')}+osm"
        else:
            osm_temples_added += 1
            merged_temples.append({
                "x": os_t["x"], "y": os_t["y"], "lon": os_t["lon"], "lat": os_t["lat"],
                "in_100km2": os_t["in_100km2"], "ftCode": "osm_temple", "name": tname,
                "source": "osm_only",
            })

    # Merge OSM power towers in 100km2 with GSI high towers
    merged_towers = [dict(t, source="gsi") for t in gsi_towers]
    for ot in osm.get("power_towers_100km2", []):
        if not any(math.hypot(ot["x"] - gt["x"], ot["y"] - gt["y"]) <= 25.0 for gt in merged_towers):
            merged_towers.append({
                "x": ot["x"], "y": ot["y"], "lon": ot["lon"], "lat": ot["lat"],
                "in_100km2": ot["in_100km2"], "ftCode": "osm_power_tower", "source": "osm",
            })
    for t in merged_towers:
        t["kokudo_tile"] = tile_for_xy(t["x"], t["y"])["tile"]
    for t in gsi_tea:
        t["kokudo_tile"] = tile_for_xy(t["x"], t["y"])["tile"]
    for g in gsi_graves:
        g["kokudo_tile"] = tile_for_xy(g["x"], g["y"])["tile"]
    for tm in merged_temples:
        tm["kokudo_tile"] = tile_for_xy(tm["x"], tm["y"])["tile"]

    in100_shrines = [s for s in merged_shrines if s["in_100km2"]]
    out100_shrines = [s for s in merged_shrines if not s["in_100km2"]]
    summary = {
        "gsi_zoom": z,
        "shrines_total_400km2": len(merged_shrines),
        "shrines_in_100km2": len(in100_shrines),
        "shrines_outer_ring_300km2": len(out100_shrines),
        "shrines_gsi_count": len(gsi_shrines),
        "shrines_osm_only_added": osm_only,
        "shrines_with_mapped_stone_stairs_400km2": sum(1 for s in merged_shrines if s["has_mapped_ishidan_65m"]),
        "stone_stairs_ishidan_400km2": len(gsi_stairs),
        "stone_stairs_ishidan_100km2": sum(1 for st in gsi_stairs if st["in_100km2"]),
        "temples_400km2": len(merged_temples),
        "temples_100km2": sum(1 for t in merged_temples if t["in_100km2"]),
        "temples_osm_only_added": osm_temples_added,
        "schools_400km2": len(gsi_schools),
        "schools_100km2": sum(1 for sc in gsi_schools if sc["in_100km2"]),
        "ruins_castles_monuments_400km2": len(gsi_ruins),
        "towers_400km2": len(merged_towers),
        "graves_400km2": len(gsi_graves),
        "tea_anchors_400km2": len(gsi_tea),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    out_data = {
        "summary": summary,
        "bounds_100km2_epsg6676": SQ_6676,
        "bounds_400km2_epsg6676": REG_6676,
        "shrines": merged_shrines,
        "stone_stairs": gsi_stairs,
        "temples": merged_temples,
        "schools": gsi_schools,
        "ruins": gsi_ruins,
        "towers": merged_towers,
        "graves": gsi_graves,
        "tea_anchors": gsi_tea,
    }
    Path("experiments/shrines/modern_gsi_osm_catalog.json").write_text(
        json.dumps(out_data, ensure_ascii=False, indent=2)
    )


if __name__ == "__main__":
    main()
