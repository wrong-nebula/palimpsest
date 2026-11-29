#!/usr/bin/env python3
"""Round site coordinates hardcoded in pipeline code before it is pushed to the public repo.

    python3 viewer/publish/redact_code_coords.py            # redact in place, then verify
    python3 viewer/publish/redact_code_coords.py --check    # verify only (exit 1 on leaks)

Some pipeline scripts carry seed lists or card specs with exact site positions. The public
copies get every Japan-range latitude/longitude pair (and lat/lon-named values) rounded to
2 decimals (~1 km), the same precision as the public site. Local working copies stay exact;
run this on the repo checkout, never on the local pipeline folder.

Files listed in ALLOW hold only study-area bounds, well-known existing landmarks, or the
public Shizuoka bench area, and are left as they are.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
GLOBS = ["experiments/**/*.py", "experiments/**/*.mjs", "experiments/**/*.md", "palimpsest/**/*.py",
         "notebooks/**/*.ipynb", "viewer/publish/*.py", "*.md"]
ALLOW = {
    "experiments/shrines/sweep_r6_multiregion.py",       # study-area bounds
    "experiments/shrines/sweep_100km2_multimodal_r5.py",  # study-area bounds
    "experiments/shrines/sync_human_votes.py",            # famous existing temples/shrines
    "palimpsest/export.py",                               # Shizuoka bench bounds
    "CONTRACT.md",                                        # Shizuoka bench example
    "viewer/publish/redact_code_coords.py",
}
LAT = r"(?:2[4-9]|3\d|4[0-5])\.\d{3,}"
LON = r"(?:12[2-9]|13\d|14\d|15[0-4])\.\d{3,}"
PAIR = re.compile(rf"(?<![\d.])({LAT})(\D{{1,16}}?)({LON})(?!\d)")
KEYED = re.compile(rf"""(\b\w*(?:lat|lon|lng)\w*["']?\s*[:=]\s*)(-?(?:{LAT}|{LON}))(?!\d)""", re.I)


def r2(x: str) -> str:
    return f"{round(float(x), 2):.2f}"


def redact(text: str) -> str:
    text = PAIR.sub(lambda m: f"{r2(m[1])}{m[2]}{r2(m[3])}", text)
    return KEYED.sub(lambda m: f"{m[1]}{r2(m[2])}", text)


def leaks(text: str) -> list[str]:
    return [m[0] for rx in (PAIR, KEYED) for m in rx.finditer(text)]


def files(root: Path):
    seen = set()
    for g in GLOBS:
        for p in root.glob(g):
            rel = p.relative_to(root).as_posix()
            if p.is_file() and rel not in ALLOW and rel not in seen and "/colab_outputs/" not in rel:
                seen.add(rel)
                yield rel, p


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=REPO_ROOT)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    root = a.root.resolve()
    if not (root / ".git").exists():
        sys.exit(f"{root} is not a git checkout; run this on the public repo clone only.")
    bad = 0
    for rel, p in files(root):
        t = p.read_text(encoding="utf-8", errors="surrogateescape")
        if not a.check:
            n = redact(t)
            if n != t:
                p.write_text(n, encoding="utf-8", errors="surrogateescape")
                print(f"redacted  {rel}")
                t = n
        left = leaks(t)
        if left:
            bad += len(left)
            print(f"  ! {rel}: {left[:3]}")
    if bad:
        sys.exit(f"{bad} precise coordinates remain.")
    print("No precise site coordinates in public code.")


if __name__ == "__main__":
    main()
