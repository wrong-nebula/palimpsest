/* Palimpsest — Japanese UI overlay for the docs/ja/ pages.
 *
 * Built by viewer/i18n/build_ja_site.py from this template plus viewer/i18n/ja.json.
 * Edit those two files and re-run the build; do not edit docs/ja/i18n-ja.js by hand.
 *
 * The ja/ pages are copies of the English pages with <base href="../">, so they share
 * the same data, images and scripts. This overlay only rewrites what is displayed:
 * text nodes and the title/alt/placeholder/aria-label attributes, as the page renders
 * and whenever its scripts add content later. Data values and script logic are untouched.
 * It also keeps links between translated pages inside ja/.
 *
 * Debug: window.__i18nReport() lists English strings that were left untranslated.
 */
(function () {
  "use strict";

  var L = /*__JA_JSON__*/ null;
  var TEXT = L.text;
  var CLS = L.classes;
  var REG = L.regions;
  var PLACES = L.places;

  var CJK = /[　-ヿ㐀-鿿＀-￯]/;
  var LATIN = /[A-Za-z]{2}/;
  var ATTRS = ["title", "alt", "placeholder", "aria-label"];
  var SKIP_TAGS = { SCRIPT: 1, STYLE: 1, NOSCRIPT: 1, TEXTAREA: 1, CODE: 1, PRE: 1 };
  var JA_PAGES = {
    "": "ja/",
    "index.html": "ja/",
    "japan_map.html": "ja/japan_map.html",
    "shrine_atlas.html": "ja/shrine_atlas.html",
    "shizuoka_bench_notes.html": "ja/shizuoka_bench_notes.html"
  };

  function esc(s) {
    return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  }

  function region(name) {
    var key = name.trim().toLowerCase();
    if (REG[key]) return REG[key];
    var base = key.replace(/-w\d+$/, "").replace(/:.*$/, "");
    return REG[base] || null;
  }

  // One parenthetical: "(hamamatsu)" -> "（浜松）"; "" -> drop; unknown -> null.
  function paren(inner) {
    var t = inner.trim();
    if (!t) return "";
    if (PLACES[t]) return "（" + PLACES[t] + "）";
    var r = region(t);
    if (r) return "（" + r + "）";
    var m = /^Confirmed #(\d+)$/.exec(t);
    if (m) return "（確認済み #" + m[1] + "）";
    return null;
  }

  // " (a) (b)" trailing parenthetical chain on class phrases.
  function parenChain(chain) {
    var out = "";
    var re = /\s*\(([^()]*)\)/g;
    var m;
    while ((m = re.exec(chain))) {
      if (/^[⛩卍∴⛫⚒文]$/.test(m[1].trim())) {
        out += " (" + m[1].trim() + ")";
        continue;
      }
      var p = paren(m[1]);
      out += p === null ? " (" + m[1] + ")" : p;
    }
    return out;
  }

  var SYM = "((?:[⛩卍∴⛫⚒文]\\s*)?)";
  var CLASS_RE = new RegExp(
    "^" + SYM + "(" + Object.keys(CLS).sort(function (a, b) { return b.length - a.length; }).map(esc).join("|") +
      ")((?:\\s*\\([^()]*\\))*)(\\s*\\[[A-Z]+\\d+\\])?$"
  );

  var ALT_SUFFIX = {
    "1m LiDAR": "1m LiDAR",
    "historical map": "旧版地図",
    "pre-war map": "戦前の地図",
    "1930s map": "1930年代の地図",
    "1880s Rapid": "1880年代 迅速測図",
    "historical topo": "旧版地形図"
  };
  var COUNT_WORD = { castles: "城跡", mines: "鉱山", shrines: "神社", temples: "寺院", mounds: "古墳・塚", schools: "学校" };

  var RULES = [
    function (s) { return Object.prototype.hasOwnProperty.call(TEXT, s) ? TEXT[s] : null; },
    function (s) { return Object.prototype.hasOwnProperty.call(PLACES, s) ? PLACES[s] : null; },
    function (s) {
      var m = CLASS_RE.exec(s);
      if (!m) return null;
      return m[1] + CLS[m[2]] + parenChain(m[3] || "") + (m[4] || "");
    },
    function (s) {
      var m = /^All prefectures \((\d+\/\d+)\)$/.exec(s);
      return m ? "全都道府県 (" + m[1] + ")" : null;
    },
    function (s) {
      var m = /^0\.5 m Open LiDAR \((\d+)\)$/.exec(s);
      return m ? "0.5 m オープンLiDAR (" + m[1] + ")" : null;
    },
    function (s) {
      var m = /^Compare (\S+)$/.exec(s);
      return m ? m[1] + " を比較" : null;
    },
    function (s) {
      var m = /^(\S+) (1m LiDAR|historical map|pre-war map|1930s map|1880s Rapid|historical topo)$/.exec(s);
      return m && m[2] !== "1m LiDAR" ? m[1] + " " + ALT_SUFFIX[m[2]] : null;
    },
    function (s) {
      var m = /^Confirm as (.+?) \((\w+)\)$/.exec(s);
      return m && CLS[m[1]] ? "「" + CLS[m[1]] + "」として確定" : null;
    },
    function (s) {
      var m = /^✓ Pure Forest \/ Bare-Earth Ruin \(nearest 1:2,500 roof: (.+)\)$/.exec(s);
      return m ? "✓ 樹林下・地表に残る遺構（最寄りの1:2,500建物まで " + m[1] + "）" : null;
    },
    function (s) {
      var m = /^⚠ Unmapped Roof \/ Hall on Site \((.+) to 1:2,500 building\)$/.exec(s);
      return m ? "⚠ 地図にない屋根・堂が現地にある可能性（1:2,500建物まで " + m[1] + "）" : null;
    },
    function (s) {
      var m = /^Center: (.+)$/.exec(s);
      return m ? "中心: " + m[1] : null;
    },
    function (s) {
      var m = /^Pane ([A-D]) layer$/.exec(s);
      return m ? "ペイン" + m[1] + "のレイヤー" : null;
    },
    function (s) {
      var m = /^None \(No Overlay on Pane ([A-D])\)$/.exec(s);
      return m ? "なし（ペイン" + m[1] + "にオーバーレイなし）" : null;
    },
    function (s) {
      var m = /^(\d{4}–\d{2}) Color Aerial$/.exec(s);
      return m ? m[1] + " カラー空中写真" : null;
    },
    function (s) {
      var m = /^0\.5m LiDAR Shrine Lead (\S+) \((p=[\d.]+)\)$/.exec(s);
      return m ? "0.5m LiDAR 神社候補 " + m[1] + " (" + m[2] + ")" : null;
    },
    function (s) {
      var m = new RegExp("^" + SYM + "0\\.5m LiDAR Tumulus \\(([\\d.]+)m mound\\)(.*)$").exec(s);
      return m ? m[1] + "0.5m LiDAR 墳丘（高さ" + m[2] + " m）" + parenChain(m[3]) : null;
    },
    function (s) {
      var m = new RegExp("^" + SYM + "0\\.5m LiDAR 山城 Ridge \\((\\d+) 堀切 cuts\\)(.*)$").exec(s);
      return m ? m[1] + "0.5m LiDAR 山城の尾根（堀切" + m[2] + "本）" + parenChain(m[3]) : null;
    },
    function (s) {
      var m = /^(\d+) (castles|mines|shrines|temples|mounds|schools)$/.exec(s);
      return m ? COUNT_WORD[m[2]] + " " + m[1] : null;
    },
    // Composite labels: "Meiji · 1938 · 1 m LiDAR · Ortho", "PLMP-0001 · Red relief".
    function (s) {
      if (s.indexOf(" · ") < 0) return null;
      var parts = s.split(" · ");
      var changed = false;
      for (var i = 0; i < parts.length; i++) {
        var t = translate(parts[i].trim());
        if (t !== null) { parts[i] = t; changed = true; }
      }
      return changed ? parts.join(" · ") : null;
    },
    // Bilingual names: "旧天竜・大嶺廃村段々畑遺構 (Vanished Ōmine Mountain Hamlet Terraces)".
    // Keep the Japanese, translate a place/region gloss, drop an English description gloss.
    function (s) {
      if (!CJK.test(s)) return null;
      var out = s;
      var m = /^([\s\S]*?\S)\s*\(([^()]*)\)\s*$/.exec(out);
      if (m && !CJK.test(m[2]) && LATIN.test(m[2])) {
        var p = paren(m[2]);
        if (p !== null) out = m[1] + p;
        else if (/[A-Za-z]{3,}/.test(m[2]) && m[2].indexOf("=") < 0) out = m[1];
        var inner = translate(out);
        if (inner !== null) out = inner;
      }
      out = out.replace(/\(([a-z_]+)\)/g, function (all, k) {
        var r = region(k);
        return r ? "（" + r + "）" : all;
      });
      return out !== s ? out : null;
    }
  ];

  function translate(s) {
    if (!s || !LATIN.test(s)) return null;
    for (var i = 0; i < RULES.length; i++) {
      var r = RULES[i](s);
      if (r !== null && r !== s) return r;
    }
    return null;
  }

  var missing = new Set();
  var done = new WeakMap();

  function tText(node) {
    var p = node.parentNode;
    if (!p || SKIP_TAGS[p.nodeName] || (p.closest && p.closest("[data-i18n-skip]"))) return;
    var v = node.nodeValue;
    if (done.get(node) === v || !LATIN.test(v)) return;
    var m = /^(\s*)([\s\S]*?)(\s*)$/.exec(v);
    var core = m[2].replace(/\s+/g, " ");
    var t = translate(core);
    if (t !== null) {
      var nv = m[1] + t + m[3];
      done.set(node, nv);
      node.nodeValue = nv;
    } else {
      done.set(node, v);
      if (!CJK.test(core) && core.length < 400) missing.add(core);
    }
  }

  function tAttr(el, name) {
    var v = el.getAttribute(name);
    if (!v || !LATIN.test(v)) return;
    var t = translate(v.trim().replace(/\s+/g, " "));
    if (t !== null) el.setAttribute(name, t);
    else if (!CJK.test(v)) missing.add("[" + name + "] " + v.trim());
  }

  function fixLink(a) {
    if (a.hasAttribute("data-i18n-keep")) return;
    var h = a.getAttribute("href");
    if (!h || /^(mailto:|javascript:|data:|tel:)/i.test(h)) return;
    if (h.charAt(0) === "#") {
      // With <base href="../"> a bare fragment would point at the English page.
      a.setAttribute("href", location.pathname + location.search + h);
      return;
    }
    var u;
    try { u = new URL(h, document.baseURI); } catch (e) { return; }
    if (u.origin !== location.origin) return;
    var root = new URL(document.baseURI).pathname;
    if (u.pathname.indexOf(root) !== 0) return;
    var rest = u.pathname.slice(root.length);
    if (!Object.prototype.hasOwnProperty.call(JA_PAGES, rest)) return;
    var target = root + JA_PAGES[rest] + u.search + u.hash;
    if (h !== target) a.setAttribute("href", target);
  }

  function walk(root) {
    if (root.nodeType === 3) { tText(root); return; }
    if (root.nodeType !== 1 && root.nodeType !== 9 && root.nodeType !== 11) return;
    if (root.nodeType === 1) {
      if (SKIP_TAGS[root.nodeName]) return;
      for (var i = 0; i < ATTRS.length; i++) if (root.hasAttribute(ATTRS[i])) tAttr(root, ATTRS[i]);
      if (root.nodeName === "A") fixLink(root);
    }
    var w = document.createTreeWalker(root, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT);
    var n;
    while ((n = w.nextNode())) {
      if (n.nodeType === 3) tText(n);
      else {
        for (var j = 0; j < ATTRS.length; j++) if (n.hasAttribute(ATTRS[j])) tAttr(n, ATTRS[j]);
        if (n.nodeName === "A") fixLink(n);
      }
    }
  }

  var obs = new MutationObserver(function (muts) {
    for (var i = 0; i < muts.length; i++) {
      var m = muts[i];
      if (m.type === "characterData") tText(m.target);
      else if (m.type === "childList") {
        for (var k = 0; k < m.addedNodes.length; k++) walk(m.addedNodes[k]);
      } else if (m.type === "attributes") {
        if (m.attributeName === "href") { if (m.target.nodeName === "A") fixLink(m.target); }
        else tAttr(m.target, m.attributeName);
      }
    }
  });
  obs.observe(document.documentElement, {
    childList: true,
    subtree: true,
    characterData: true,
    attributes: true,
    attributeFilter: ATTRS.concat(["href"])
  });

  function full() { if (document.body) walk(document.body); }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", full);
  else full();
  window.addEventListener("load", full);

  window.__i18nReport = function () { return Array.from(missing).sort(); };
})();
