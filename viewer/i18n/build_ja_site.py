#!/usr/bin/env python3
"""Build the Japanese GitHub Pages site (docs/ja/) from the English pages in docs/.

Re-run after every publish that changes docs/*.html:

    python3 viewer/i18n/build_ja_site.py            # uses <repo>/docs
    python3 viewer/i18n/build_ja_site.py --docs path/to/docs

What it does (idempotent):
  1. Adds a "日本語" language switch and hreflang links to the English pages.
  2. Writes docs/ja/<page>.html: a copy of the English page with lang="ja", a Japanese
     <title>, <base href="../"> (so data, images and scripts are shared with the English
     site) and the overlay script, with the switch pointing back to English.
  3. Compiles docs/ja/i18n-ja.js from i18n-ja.template.js + ja.json. The overlay
     translates displayed text at runtime and never changes data or page logic.
  4. Prints English strings in the static HTML that ja.json has no exact entry for.
     Some are covered by pattern rules in the template; check the rest in a browser
     with window.__i18nReport().
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]

# ja page -> English source page and the English page its "English" switch links to.
PAGES = {
    "index.html": {"src": "japan_map.html", "en": "index.html"},  # newer map as the ja landing page
    "japan_map.html": {"src": "japan_map.html", "en": "japan_map.html"},
    "shrine_atlas.html": {"src": "shrine_atlas.html", "en": "shrine_atlas.html"},
    "shizuoka_bench_notes.html": {"src": "shizuoka_bench_notes.html", "en": "shizuoka_bench_notes.html"},
}
EN_PAGES = ["index.html", "japan_map.html", "shrine_atlas.html", "shizuoka_bench_notes.html"]

SW_START, SW_END = "<!--i18n-switch-->", "<!--/i18n-switch-->"
ALT_START, ALT_END = "<!--i18n-alt-->", "<!--/i18n-alt-->"
SW_RE = re.compile(re.escape(SW_START) + r".*?" + re.escape(SW_END), re.S)
ALT_RE = re.compile(re.escape(ALT_START) + r".*?" + re.escape(ALT_END), re.S)
GITHUB_LINK_RE = re.compile(r'<a\b[^>]*href="https://github\.com/wrong-nebula/palimpsest"')
KEEP_HASH = "onclick=\"this.href=this.href.split('#')[0]+location.hash\""


def page_url(name: str, lang: str) -> str:
    """Path relative to the docs root (the ja pages set <base href="../">)."""
    if lang == "ja":
        return "./ja/" if name == "index.html" else f"./ja/{name}"
    return "./" if name == "index.html" else f"./{name}"


def switch_html(page: str, to_lang: str) -> str:
    target = PAGES[page]["en"] if to_lang == "en" else page
    href = page_url(target, to_lang)
    label = "English" if to_lang == "en" else "日本語"
    if page == "shrine_atlas.html":
        attrs = 'class="back-link"'
    elif page == "shizuoka_bench_notes.html":
        attrs = ""
    else:
        attrs = 'class="nav-item"'
    return (
        f'{SW_START}<a {attrs} href="{href}" hreflang="{to_lang}" lang="{to_lang}" '
        f'data-i18n-keep {KEEP_HASH}>{label}</a>{SW_END}'
    ).replace("<a  ", "<a ")


def alt_links(en_page: str, ja_page: str) -> str:
    return (
        f'{ALT_START}<link rel="alternate" hreflang="en" href="{page_url(en_page, "en")}">'
        f'<link rel="alternate" hreflang="ja" href="{page_url(ja_page, "ja")}">{ALT_END}'
    )


def insert_switch(src: str, page: str, block: str) -> str:
    src = SW_RE.sub("", src)
    if page == "shrine_atlas.html":
        i = src.find("← Map</a>")
        if i < 0:
            raise SystemExit(f"{page}: could not find the '← Map' link to place the language switch")
        i += len("← Map</a>")
        return src[:i] + block + src[i:]
    m = GITHUB_LINK_RE.search(src)
    if not m:
        raise SystemExit(f"{page}: could not find the GitHub nav link to place the language switch")
    return src[: m.start()] + block + src[m.start():]


def insert_alt(src: str, block: str) -> str:
    src = ALT_RE.sub("", src)
    i = src.find("</head>")
    if i < 0:
        raise SystemExit("page has no </head>")
    return src[:i] + block + src[i:]


def to_ja(en_src: str, page: str, title: str) -> str:
    out = re.sub(r'<html\b([^>]*)\blang="en"', r'<html\1lang="ja"', en_src, count=1)
    out, n = re.subn(r"<title>.*?</title>", f"<title>{html.escape(title)}</title>", out, count=1, flags=re.S)
    if not n:
        raise SystemExit(f"{page}: no <title>")
    m = re.search(r"<head\b[^>]*>", out)
    if not m:
        raise SystemExit(f"{page}: no <head>")
    head_inject = '<base href="../"><script src="ja/i18n-ja.js"></script>'
    out = out[: m.end()] + head_inject + out[m.end():]
    out = SW_RE.sub(switch_html(page, "en"), out, count=1)
    out = ALT_RE.sub(alt_links(PAGES[page]["en"], page), out, count=1)
    return out


class _Strings(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.skip = 0
        self.found: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.skip += 1
        for k, v in attrs:
            if k in ("title", "alt", "placeholder", "aria-label") and v:
                self.found.append(" ".join(v.split()))

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip:
            t = " ".join(data.split())
            if t:
                self.found.append(t)


def report_missing(docs: Path, lang: dict) -> None:
    known = set(lang["text"]) | set(lang["places"]) | set(lang["classes"])
    cjk = re.compile(r"[　-ヿ㐀-鿿＀-￯]")
    word = re.compile(r"[A-Za-z]{3,}")
    misses: dict[str, set[str]] = {}
    for page in EN_PAGES:
        p = _Strings()
        p.feed((docs / page).read_text(encoding="utf-8"))
        for s in p.found:
            if s in known or cjk.search(s) or not word.search(s) or s in ("PALIMPSEST", "GitHub", "Leaflet"):
                continue
            misses.setdefault(s, set()).add(page)
    if misses:
        print(f"\n{len(misses)} static English strings have no exact entry in ja.json "
              "(pattern rules may still cover some; check window.__i18nReport() in a browser):")
        for s in sorted(misses):
            print(f"  - {s[:110]}  [{', '.join(sorted(misses[s]))}]")
    else:
        print("\nEvery static English string has an exact entry in ja.json.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--docs", type=Path, default=REPO_ROOT / "docs")
    args = ap.parse_args()
    docs: Path = args.docs.resolve()
    lang = json.loads((HERE / "ja.json").read_text(encoding="utf-8"))

    for page in EN_PAGES:
        if not (docs / page).exists():
            sys.exit(f"missing {docs / page}")

    # 1. English pages: switch + hreflang (idempotent).
    for page in EN_PAGES:
        path = docs / page
        src = path.read_text(encoding="utf-8")
        ja_peer = page  # every English page has a ja page of the same name
        new = insert_switch(src, page, switch_html(page, "ja"))
        new = insert_alt(new, alt_links(page, ja_peer))
        if new != src:
            path.write_text(new, encoding="utf-8")
            print(f"updated   {page} (language switch + hreflang)")

    # 2. Japanese pages.
    ja_dir = docs / "ja"
    ja_dir.mkdir(exist_ok=True)
    for page, cfg in PAGES.items():
        en_src = (docs / cfg["src"]).read_text(encoding="utf-8")
        out = to_ja(en_src, page, lang["titles"][page])
        (ja_dir / page).write_text(out, encoding="utf-8")
        print(f"wrote     ja/{page}  (from {cfg['src']})")

    # 3. Overlay runtime.
    tpl = (HERE / "i18n-ja.template.js").read_text(encoding="utf-8")
    marker = "/*__JA_JSON__*/ null"
    if marker not in tpl:
        sys.exit("template is missing the /*__JA_JSON__*/ placeholder")
    runtime = tpl.replace(marker, json.dumps(lang, ensure_ascii=False, separators=(",", ":")))
    (ja_dir / "i18n-ja.js").write_text(runtime, encoding="utf-8")
    print(f"wrote     ja/i18n-ja.js ({len(runtime) // 1024} KB)")

    report_missing(docs, lang)


if __name__ == "__main__":
    main()
