#!/usr/bin/env python3
"""Coarsen every site position in the published GitHub Pages site (docs/) to a ~1 km cell.

Run once on freshly copied pages and data, before each push of docs/:

    python3 viewer/publish/round_public_coords.py            # uses <repo>/docs
    python3 viewer/publish/round_public_coords.py --docs path/to/docs

Why: many candidates are possible unrecorded sites on private or shrine land. The public
site shows only their 0.01° cell (~1 km); exact positions stay in the local pipeline.

How positions are published:
  * Records closer than 60 m to each other are the same physical site seen by several
    datasets. Each such group keeps its internal spacing but is moved as a whole into a
    slot of its 0.01° cell. Slots are assigned by order, not by true position, so the
    published value reveals only the cell; any digits past the second decimal are layout
    offsets, not real positions.
  * Because spacing inside a group is unchanged and different groups end up >= 70 m apart,
    the map and atlas make exactly the same "same site" merges (48/50/60 m) as before.
    The script proves this before writing anything.

It also: shows rounded values with "≈", opens atlas/external map links at area zoom (<= 15),
turns off the map's live terrain profile / 3D view (it would show the wrong spot), marks
each data file with a "_coordinates" note, and rebuilds docs/ja/.

Not covered: docs/bench/ (the Shizuoka point-cloud bench needs real positions) and the
X-card images in docs/cards/, which print coordinates and must be re-rendered.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]

CELL = 0.01            # published precision (degrees)
SAME_SITE_M = 60.0     # largest "same site" distance any page uses
GAP_M = 70.0           # minimum distance kept between different sites
SLOT_STEP = 0.0012     # spiral step for slots inside a cell (degrees)
MAX_ZOOM = 15
THRESHOLDS_M = (48.0, 50.0, 60.0)  # map addSite, atlas confirmed, atlas Shizuoka leads
NOTE_KEY = "_coordinates"
NOTE = ("Approximate. True positions are withheld; each site is shown only within its "
        "0.01° (~1 km) cell. Digits past the second decimal are layout offsets, not real positions.")
HTML_MARK = "<!--coords-approx-->"

DATA_FILES = [
    "data/historical_kyuhanzu_catalog.json",
    "data/confirmed_human_dataset.json",
    "data/symbol_r6_candidates.json",
    "data/shizuoka_castle_mound_leads.json",
    "data/lidar_shrine_benchmark.json",
    "cards/manifest.json",
]
MAP_PAGES = ["index.html", "japan_map.html"]
ATLAS_PAGE = "shrine_atlas.html"
PAIR_SUFFIXES = (("lat", "lon"), ("lat", "lng"))

MAP_PATCHES = [
    ("`${site.lat.toFixed(5)}°N, ${site.lon.toFixed(5)}°E`",
     "`≈${site.lat.toFixed(2)}°N, ${site.lon.toFixed(2)}°E (±1 km)`"),
    ("site.lat.toFixed(6)", "site.lat.toFixed(2)"),
    ("site.lon.toFixed(6)", "site.lon.toFixed(2)"),
    ("shrine_atlas.html#17/${", f"shrine_atlas.html#{MAX_ZOOM}/${{"),
    ("maps.qchizu.jp/#17/${", f"maps.qchizu.jp/#{MAX_ZOOM}/${{"),
    ("&zoom=16.5", "&zoom=14"),
]
MAP_DEM_PATCHES = [  # japan_map.html only (the older index.html has no live DEM)
    ('readout.textContent = "Loading DEM…";',
     'readout.textContent = "Exact location withheld (≈1 km)";'),
    ("const loaded = await loadSiteBareEarthDem(site.lat, site.lon);",
     "const loaded = null; /* public site: positions coarsened to ~1 km, live terrain off */"),
    ('"DEM unavailable"', '"Exact location withheld (≈1 km)"'),
]
ATLAS_PATCHES = [
    ("item.lat.toFixed(6), lon = item.lon.toFixed(6)", "item.lat.toFixed(2), lon = item.lon.toFixed(2)"),
    ("${it.lat.toFixed(4)}, ${it.lon.toFixed(4)}", "≈${it.lat.toFixed(2)}, ${it.lon.toFixed(2)}"),
    ("Math.max(maps[0].getZoom(), 16)", f"Math.min(Math.max(maps[0].getZoom(), 14), {MAX_ZOOM})"),
    ("maps[0].flyTo([it.lat, it.lon], 16,", f"maps[0].flyTo([it.lat, it.lon], {MAX_ZOOM},"),
]

# Atlas site literals: { ..., lat: <lat>, lon: <lon>, note: ... }  (region centres carry a bbox)
ATLAS_LIT = re.compile(r"\blat:\s*(-?\d+\.\d+),\s*lon:\s*(-?\d+\.\d+)(?!\s*,\s*bbox)")
HASH_LINK = re.compile(r"#(\d{1,2}(?:\.\d+)?)/(-?\d{1,3}\.\d+)/(-?\d{1,3}\.\d+)")
URL_LATLNG = re.compile(r"\blat=(-?\d{1,3}\.\d+)&lng=(-?\d{1,3}\.\d+)")
DEG_TEXT = re.compile(r"(-?\d{1,3}\.\d{3,})°\s?N,\s*(-?\d{1,3}\.\d+)°\s?E")


def dist_m(a, b) -> float:
    return math.hypot((a[0] - b[0]) * 111000.0, (a[1] - b[1]) * 91000.0)


def r2(x: float) -> str:
    return f"{round(x, 2):.2f}"


# ---------------------------------------------------------------- collect points
class Pt:
    __slots__ = ("lat", "lon", "set")

    def __init__(self, lat, lon, setter):
        self.lat, self.lon, self.set = float(lat), float(lon), setter


def _precise(x: float) -> bool:
    return abs(x * 100 - round(x * 100)) > 1e-9  # more than 2 decimals


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def collect_json(o, out: list):
    if isinstance(o, dict):
        for k in list(o.keys()):
            for a, b in PAIR_SUFFIXES:
                kb = k[: -len(a)] + b
                if k.endswith(a) and _num(o[k]) and _num(o.get(kb)):
                    def setter(la, lo, d=o, ka=k, kb=kb):
                        d[ka], d[kb] = la, lo
                    out.append(Pt(o[k], o[kb], setter))
        for v in o.values():
            collect_json(v, out)
    elif isinstance(o, list):
        for v in o:
            collect_json(v, out)


# ---------------------------------------------------------------- cluster + place
def _grid(ps):
    g = defaultdict(list)
    for i, p in enumerate(ps):
        g[(int(p[0] / 0.001), int(p[1] / 0.001))].append(i)
    return g


def _neighbours(g, p):
    gx, gy = int(p[0] / 0.001), int(p[1] / 0.001)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            yield from g.get((gx + dx, gy + dy), [])


def cluster(exact: list[tuple[float, float]]) -> list[list[int]]:
    par = list(range(len(exact)))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i

    g = _grid(exact)
    for i, p in enumerate(exact):
        for j in _neighbours(g, p):
            if j > i and dist_m(p, exact[j]) < SAME_SITE_M:
                par[find(i)] = find(j)
    groups = defaultdict(list)
    for i in range(len(exact)):
        groups[find(i)].append(i)
    return sorted(groups.values(), key=min)  # order of first appearance in the data


def spiral(step: float, rings: int = 14):
    yield (0.0, 0.0)
    for r in range(1, rings + 1):
        for i in range(-r, r + 1):
            for j in (-r, r):
                yield (i * step, j * step)
                yield (j * step, i * step)


def place(exact, groups, nd: int):
    out = [None] * len(exact)
    placed = defaultdict(list)

    def free(cands):
        for c in cands:
            gx, gy = int(c[0] / 0.001), int(c[1] / 0.001)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for q in placed.get((gx + dx, gy + dy), []):
                        if dist_m(c, q) < GAP_M:
                            return False
        return True

    for grp in groups:
        a = exact[grp[0]]
        cell = (round(a[0] / CELL) * CELL, round(a[1] / CELL) * CELL)
        for oy, ox in spiral(SLOT_STEP):
            cands = [(cell[0] + oy + (exact[i][0] - a[0]), cell[1] + ox + (exact[i][1] - a[1])) for i in grp]
            reveals = any(abs(round(c[k], nd) - exact[i][k]) < 1e-9 and _precise(exact[i][k])
                          for c, i in zip(cands, grp) for k in (0, 1))
            if free(cands) and not reveals:
                break
        else:
            raise SystemExit(f"no free slot near {cell}; increase rings")
        for i, c in zip(grp, cands):
            c = (round(c[0], nd), round(c[1], nd))
            out[i] = c
            placed[(int(c[0] / 0.001), int(c[1] / 0.001))].append(c)
    return out


def prove_same_merges(exact, pub) -> int:
    """Every pair's 'within threshold' answer must be identical before and after."""
    def near(ps):
        g = _grid(ps)
        return {(i, j) for i, p in enumerate(ps) for j in _neighbours(g, p)
                if j > i and dist_m(p, ps[j]) < max(THRESHOLDS_M) + 1}

    bad = 0
    for i, j in near(exact) | near(pub):
        de, dp = dist_m(exact[i], exact[j]), dist_m(pub[i], pub[j])
        bad += sum((de < t) != (dp < t) for t in THRESHOLDS_M)
    return bad


# ---------------------------------------------------------------- pages
def coarsen_text(s: str) -> str:
    s = HASH_LINK.sub(lambda m: f"#{min(float(m[1]), MAX_ZOOM):g}/{r2(float(m[2]))}/{r2(float(m[3]))}", s)
    s = URL_LATLNG.sub(lambda m: f"lat={r2(float(m[1]))}&lng={r2(float(m[2]))}", s)
    return DEG_TEXT.sub(lambda m: f"≈{r2(float(m[1]))}°N, {r2(float(m[2]))}°E", s)


def patch(src: str, patches, page: str) -> str:
    for old, new in patches:
        if old in src:
            src = src.replace(old, new)
        elif new not in src:
            print(f"  ! {page}: pattern not found, check by hand: {old[:70]}")
    return src


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--docs", type=Path, default=REPO_ROOT / "docs")
    ap.add_argument("--skip-ja", action="store_true", help="do not rebuild docs/ja/")
    args = ap.parse_args()
    docs: Path = args.docs.resolve()

    datas = {}
    for rel in DATA_FILES:
        p = docs / rel
        if p.exists():
            raw = p.read_text(encoding="utf-8")
            datas[rel] = (raw, json.loads(raw))
    pages = {pg: (docs / pg).read_text(encoding="utf-8") for pg in MAP_PAGES + [ATLAS_PAGE]}
    done_data = [rel for rel, (_, o) in datas.items() if isinstance(o, dict) and NOTE_KEY in o]
    done_pages = [pg for pg, s in pages.items() if HTML_MARK in s]
    if done_data or done_pages:
        if len(done_data) == len(datas) and len(done_pages) == len(pages):
            print("Already coarsened (markers present); nothing to do. Copy fresh pages/data in to re-run.")
            return
        sys.exit(f"docs/ is partly coarsened ({done_data + done_pages}); copy fresh pages and data in, then re-run.")

    # 1. Positions from the data files, then the atlas's hardcoded site entries.
    pts: list[Pt] = []
    for _, (_, obj) in datas.items():
        collect_json(obj, pts)
    n_data = len(pts)
    for m in ATLAS_LIT.finditer(pages[ATLAS_PAGE]):
        pts.append(Pt(m[1], m[2], None))

    exact = [(p.lat, p.lon) for p in pts]
    groups = cluster(exact)
    for nd in (5, 6, 7, 8):  # fewest digits that keep every same-site decision identical
        pub = place(exact, groups, nd)
        bad = prove_same_merges(exact, pub)
        if not bad:
            break
    else:
        sys.exit(f"Refusing to write: {bad} same-site decisions would change.")
    shift = sorted(dist_m(e, q) for e, q in zip(exact, pub))
    print(f"{len(pts)} positions in {len(groups)} sites ({nd} decimals); same-site merges unchanged at "
          f"{'/'.join(f'{t:g}' for t in THRESHOLDS_M)} m; shift median {shift[len(shift) // 2] / 1000:.2f} km, "
          f"min {shift[0]:.0f} m, max {shift[-1] / 1000:.2f} km")

    # 2. Data files (coordinate fields, plus coordinate links stored as text).
    for i in range(n_data):
        pts[i].set(*pub[i])

    def text_links(o):
        if isinstance(o, dict):
            return {k: text_links(v) for k, v in o.items()}
        if isinstance(o, list):
            return [text_links(v) for v in o]
        if isinstance(o, str):
            return coarsen_text(o)
        return o

    for rel, (raw, obj) in list(datas.items()):
        datas[rel] = (raw, text_links(obj))
    for rel, (raw, obj) in datas.items():
        if isinstance(obj, dict):
            obj = {NOTE_KEY: NOTE, **obj}
        indent = 2 if "\n  " in raw[:400] else None
        (docs / rel).write_text(json.dumps(obj, ensure_ascii=False, indent=indent)
                                + ("\n" if raw.endswith("\n") else ""), encoding="utf-8")
        print(f"coarsened {rel}")

    # 3. Pages.
    lit_ids = iter(range(n_data, len(pts)))

    def lit_sub(_m):
        k = next(lit_ids)
        return f"lat: {pub[k][0]}, lon: {pub[k][1]}"

    for pg, src in pages.items():
        new = src
        if pg == ATLAS_PAGE:
            new = ATLAS_LIT.sub(lit_sub, new)
            new = patch(new, ATLAS_PATCHES, pg)
        else:
            new = patch(new, MAP_PATCHES, pg)
            if pg == "japan_map.html":
                new = patch(new, MAP_DEM_PATCHES, pg)
        new = coarsen_text(new)
        i = new.find("<head")
        j = new.find(">", i) + 1 if i >= 0 else 0
        new = new[:j] + HTML_MARK + new[j:]
        left = [m[0] for rx in (HASH_LINK, URL_LATLNG) for m in rx.finditer(new)
                if any(len(x.split(".")[1]) > 2 for x in m.groups()[-2:])]
        left += [m[0] for m in DEG_TEXT.finditer(new)]
        if left:
            sys.exit(f"{pg}: precise coordinates left: {left[:5]}")
        (docs / pg).write_text(new, encoding="utf-8")
        print(f"coarsened {pg}")

    if not args.skip_ja:
        subprocess.run([sys.executable, str(REPO_ROOT / "viewer" / "i18n" / "build_ja_site.py"), "--docs", str(docs)],
                       check=True, stdout=subprocess.DEVNULL)
        print("rebuilt   ja/ pages")


if __name__ == "__main__":
    main()
