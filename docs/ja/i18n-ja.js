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

  var L = {"_comment":"English -> Japanese UI strings for the docs/ja/ site. 'text' matches whole trimmed text nodes and title/alt/placeholder/aria-label values exactly. 'classes', 'regions' and 'places' feed the pattern rules in i18n-ja.template.js. Data values (site names, codes, metrics) are never edited.","titles":{"index.html":"Palimpsest — 樹林下に消えた遺構の全国地図","japan_map.html":"Palimpsest — 樹林下に消えた遺構の全国地図","shrine_atlas.html":"PALIMPSEST — 30レイヤー 旧版地図・LiDAR・消えた神社／寺院／廃村アトラス","shizuoka_bench_notes.html":"PALIMPSEST · 地形アトラス"},"text":{"Plates":"図版","X Cards":"Xカード","Metrics":"指標","3D Bench":"3Dベンチ","Atlas":"アトラス","Atlas →":"アトラス →","30-Layer Atlas":"30レイヤー・アトラス","All Japan":"全国","Kyūshū":"九州","Setouchi":"瀬戸内","Kansai":"関西","Chūbu":"中部","Shizuoka":"静岡","Kantō":"関東","North":"北日本","Okinawa":"沖縄","All classes":"全種別","Search (/)":"検索 (/)","Survey":"測量図","Relief":"陰影起伏","Aerial":"空中写真","Wipe":"ワイプ","Sites":"遺構","Map":"地図","Canopy":"樹冠","Topo":"地形図","Pre-War":"戦前","Meiji–Taishō":"明治・大正","Imperial":"陸地測量部","Konjakumap":"今昔マップ","GSI":"国土地理院","GSI Japan":"国土地理院","GSI Ortho":"地理院 オルソ画像","GSI Relief":"地理院 陰影起伏図","NARO":"農研機構","Nabunken":"奈文研","Virtual Shizuoka":"VIRTUAL SHIZUOKA","Model":"モデル","Loading DEM…":"DEMを読み込み中…","Drag orbit":"ドラッグで回転","1 m LiDAR Red-Relief only":"1 m LiDAR 赤色立体図のみ","0.5 m Open LiDAR":"0.5 m オープンLiDAR","Historical map only":"旧版地図のみ","Dual-branch neural only":"デュアルブランチNNのみ","3D WebGPU Viewer (PLMP-0001) →":"3D WebGPUビューア (PLMP-0001) →","5-Fold Spatial Cross-Validation (100 m GroupKFold)":"5分割 空間交差検証（100 m GroupKFold）","9-Class Modality-Routed R10":"9クラス・モダリティ振り分け R10","Modality-aware R8 (N = 921)":"モダリティ対応 R8 (N = 921)","Strict human-voted core-6 (N = 863)":"人手投票のみ・主要6クラス (N = 863)","Kikugawa–Makinohara Coverage →":"菊川・牧之原 カバレッジ →","Shizuoka 3D Point-Cloud Bench":"静岡 3D点群ベンチ","Basemap":"背景地図","Corridors":"調査回廊","Cross-validation metrics":"交差検証の指標","Elevation cross-section scrub":"標高断面の位置を調整","Filter by class":"種別で絞り込み","Filter by prefecture":"都道府県で絞り込み","Filter sites":"遺構を絞り込み","Historical map vs Bare-Earth LiDAR":"旧版地図と地表面LiDARの比較","Inspector mode":"表示モード","Interactive 3D Bare-Earth LiDAR terrain mesh":"地表面LiDARの3D地形メッシュ（操作可）","Interactive map of Japan":"日本の地図（操作可）","Primary":"メインメニュー","Selected site":"選択中の遺構","Zoom in":"拡大","Zoom out":"縮小","Rotate A-A' cross-section":"A-A′断面を回転","Vertical exaggeration":"鉛直誇張","A JavaScript library for interactive maps":"インタラクティブ地図用のJavaScriptライブラリ","Bare-Earth LiDAR Red-Relief":"地表面LiDAR 赤色立体図","Historical survey map":"旧版測量図","Modern aerial canopy":"現代の空中写真（樹冠）","PALIMPSEST ATLAS":"PALIMPSEST アトラス","← Map":"← 地図","9-Class Deck →":"9クラス投票デッキ →","Corpus: loading…":"コーパス: 読み込み中…","Overlay":"オーバーレイ","Overlay opacity":"オーバーレイの不透明度","Filter":"絞り込み","Layout":"レイアウト","Presets":"プリセット","Single":"1画面","Dual":"2分割","Quad":"4分割","All":"すべて","All Sites":"全遺構","Sub-Canopy (>25 m)":"樹林下 (>25 m)","Verified":"検証済み","verified":"検証済み","Confirm:":"確認:","Reject false positive":"誤検出として却下","Close popup":"ポップアップを閉じる","Query H-GIS / UC Berkeley MapWarper for georeferenced historical sheets in current view":"表示範囲の位置合わせ済み旧版図をH-GIS / UC Berkeley MapWarperで検索","Vote R6 + 9-Tier Deck ↗":"R6投票＋9層デッキ ↗","Terrain & Slope":"地形・傾斜","Steep Slope Zones":"急傾斜地","4-Epoch Aerials":"4時期の空中写真","4-Epoch Topo":"4時期の地形図","1 m Bare-Earth LiDAR Red-Relief":"1 m 地表面LiDAR 赤色立体図","1880–86 NARO Kantō Rapid":"1880–86 迅速測図（関東・農研機構）","1883–84 Tokyo 1:5,000":"1883–84 東京五千分一図","1888–98 Meiji 1:20k Survey":"1888–98 明治期 2万分1地形図","1916–24 Taishō Survey":"1916–24 大正期 地形図","1930–45 Imperial 1:25k Survey":"1930–45 戦前期 2万5千分1地形図","1936–42 Imperial Army Aerial":"1936–42 旧陸軍撮影 空中写真","1945–50 US Military Aerial":"1945–50 米軍撮影 空中写真","1946–58 Postwar Survey":"1946–58 戦後期 地形図","1961–69 Monochrome Aerial":"1961–69 モノクロ空中写真","1965–75 Topo Survey":"1965–75 地形図","GSI 1:25k Landform":"地理院 2万5千分1 土地条件図","GSI 2020 Ortho":"地理院 2020年 オルソ画像","GSI 2021 Leaf-Off Ortho":"地理院 2021年 落葉期オルソ画像","GSI Active Faults & Scarps":"地理院 活断層図","GSI Elevation Relief":"地理院 色別標高図","GSI Flood Geomorphology":"地理院 治水地形分類図","GSI LiDAR Hillshade":"地理院 LiDAR 陰影図","GSI LiDAR Slope":"地理院 LiDAR 傾斜量図","GSI Macro Red-Relief":"地理院 赤色立体地図（広域）","GSI Meiji Wetland & Moat":"地理院 明治期の低湿地・堀","GSI Pale Survey":"地理院 淡色地図","GSI Seamless Ortho":"地理院 シームレス空中写真","GSI Standard Topo":"地理院 標準地図","GSI 原図・写真 ↗":"地理院 原図・写真 ↗","Google Sat ↗":"Google 衛星写真 ↗","Satellite ↗":"衛星写真 ↗","H-GIS Georeferenced Sheet":"H-GIS 位置合わせ済み図葉","H-GIS Sheet":"H-GIS 図葉","Meiji":"明治","Ortho":"オルソ画像","Abandoned shrine precinct near Kōriyama.":"郡山近郊の廃神社の境内。","Bamboo forest, stone steps buried under sasa/leaves, lantern remnants.":"竹林。笹と落ち葉に埋もれた石段と灯籠の残欠。","Confirmed forested bluff shrine in Katori.":"香取市の樹林に覆われた崖上の神社（確認済み）。","Hillside forest path near Ibara Konpira-in; nested shrine & collapsed hall.":"井原・金毘羅院付近の山腹の林道。奥まった社と倒壊した堂。","Near Onoda, Yamaguchi; forest path with weathered torii.":"山口県小野田付近。風化した鳥居の残る林道。","PALIMPSEST · Terrain atlas":"PALIMPSEST · 地形アトラス","Research links":"研究リンク","Validation":"検証","Source ↗":"ソースコード ↗","SHIZUOKA / JAPAN":"静岡 / 日本","Terrain beneath the canopy":"樹冠の下の地形","Explore measured ground returns on Takatenjin West Ridge. Peel away the canopy, examine relief in 3D, and see where the airborne survey had enough ground returns to test a feature.":"高天神西尾根で実測された地表面の反射点を探索できます。樹冠をはがして起伏を3Dで確かめ、航空レーザ測量の地表点が遺構を検証できるほど十分にある場所を確認できます。","Open the 3D bench →":"3Dベンチを開く →","Basin coverage map":"流域カバレッジ図","The WebGPU bench includes one Class A lead, one Class B lead and one rejection. The coverage map shows the full basin.":"WebGPUベンチにはクラスAの候補1件、クラスBの候補1件、却下1件が入っています。カバレッジ図では流域全体を表示します。","North-up red relief terrain around PLMP-0001. The marker locates the centre of the candidate.":"PLMP-0001周辺の赤色立体地形図（北が上）。マーカーは候補地の中心を示します。","Possible ridge cut":"尾根の切通しの可能性","Possible ridge cut.":"尾根の切通しの可能性。","Show marker":"マーカーを表示","Red relief":"赤色立体図","The ring marks the detector’s waypoint. Archaeological origin awaits field verification.":"円は検出器のウェイポイントです。考古学的な由来かどうかは現地確認を待っています。","Locate it on the basin map ↗":"流域図で場所を見る ↗","What did the detector recover?":"検出器は何を見つけたか","On two geographically separate tiles, known earthworks and forestry-track decoys were injected into real airborne returns. The detector ran with frozen thresholds before the layout was revealed.":"地理的に離れた2つのタイルで、実際の航空レーザ点群に既知の土木遺構と林道のおとりを合成して埋め込みました。検出器は配置を明かす前に、しきい値を固定したまま実行しています。","Features recovered":"検出できた遺構","New false alerts":"新たな誤報","Track decoys flagged":"誤検出した林道のおとり","The single recovery was a ridge cut. All six pits and all six terraces were missed. A blank at 0.54 ground points/m² leaves the site unresolved. At 7.28 points/m² a reviewer can record well-observed ground with no detection. Field inspection can still find missed relief.":"検出できたのは尾根の切通し1件だけで、6つの土坑と6つの段状地はすべて見逃しました。地表点が0.54点/m²の場所で何も出なくても、その地点は判断できないままです。7.28点/m²あれば、十分に観測された地表で検出なしと記録できます。それでも、見逃した起伏が現地踏査で見つかる可能性はあります。","Trial map":"試験マップ","Results by density":"地表点密度別の結果","BERN / SWITZERLAND":"ベルン / スイス","Scan a new footprint":"新しい範囲をスキャンする","A 57600 m² swissSURFACE3D pilot ran on a Colab CPU and locally. Both returned 0 leads. Local recall and field truth are unknown. The CPU notebook accepts a metre-based LAS or LAZ tile and exports ground support and review coordinates.":"57,600 m²のswissSURFACE3Dパイロットを、ColabのCPUとローカル環境の両方で実行しました。どちらも候補は0件でした。この地域での再現率と現地の実態はわかっていません。CPU用ノートブックはメートル単位のLASまたはLAZタイルを受け付け、地表点の支持度と確認用の座標を出力します。","Open in Colab ↗":"Colabで開く ↗","Colab result":"Colabの結果","CRATER MORPHOLOGY":"クレーター地形","Test a crater ranker":"クレーター順位付けモデルを試す","Given reference centres and diameters, the model flagged 2/3 known Australian craters and 7/7 reviewed look-alikes. It measures surface shape. Impact origin requires independent evidence.":"基準となる中心と直径を与えると、モデルはオーストラリアの既知のクレーター3件中2件に加え、確認済みの類似地形7件すべてにも反応しました。モデルが測るのは地表の形状だけで、衝突起源かどうかには別の証拠が必要です。","Training and evaluation records ↗":"学習・評価の記録 ↗","LiDAR from":"LiDAR出典:","and":"・",". Aerial imagery from":"。空中写真:",". Map context ©":"。地図: ©",". Crater surface measurements use":"。クレーターの地表計測:","OpenStreetMap contributors":"OpenStreetMap contributors","9-Class + 0.5 m Specialist R10/R11":"9クラス＋0.5 m特化モデル R10/R11","All prefectures":"全都道府県","Historical map vs 1m LiDAR":"旧版地図と1m LiDARの比較","1m LiDAR Red-Relief":"1m LiDAR 赤色立体図","Verified subset (N = 647)":"検証済みサブセット (N = 647)","Synthetic Injection Trial 08OC7981 →":"合成注入試験 08OC7981 →","✓ Dataset Ground Truth: Verified":"✓ データセットの正解: 検証済み","Exact location withheld (≈1 km)":"正確な位置は非公開（約1 km単位に丸めています）"},"classes":{"Shrine":"神社","Shrines":"神社","Temple":"寺院","Temples":"寺院","Mound":"古墳・塚","Mounds":"古墳・塚","Kofun":"古墳","Castle":"城跡","Castles":"城跡","Castle / Mound":"城跡・古墳","Mine":"鉱山","Mines":"鉱山","Mine / Quarry":"鉱山・採石場","Mine / Haison":"鉱山・廃村","Mines / Haison":"鉱山・廃村","School":"学校","Schools":"学校","Earthwork":"土木遺構","Earthworks":"土木遺構","Haison":"廃村","Iwakura":"磐座","Burial Mound / Kofun":"古墳・塚","Castle Ground":"城跡"},"regions":{"ariake":"有明","bōsō–futtsu":"房総・富津","chiba":"千葉","chikuhō":"筑豊","chikuho":"筑豊","chukyo":"中京","ehime":"愛媛","fukui":"福井","fukuoka":"福岡","fukushima":"福島","furuichi":"古市","hamamatsu":"浜松","hanno-chichibu":"飯能・秩父","himeji":"姫路","hiroshima":"広島","ikoma–katano":"生駒・交野","ina":"伊那","izu peninsula":"伊豆半島","izumo":"出雲","kagawa":"香川","kanagawa":"神奈川","kanazawa":"金沢","kanto":"関東","kantō":"関東","kasuya":"糟屋","keihansin":"京阪神","kinai":"畿内","kochi":"高知","kunigami":"国頭","kushiro":"釧路","kyoto-east":"京都東部","matsue":"松江","matsumoto":"松本","matsuyama":"松山","miura":"三浦","miyagi":"宮城","musashino–edo":"武蔵野・江戸","n-tōtōmi":"北遠江","nagano":"長野","nagasaki":"長崎","nagoya":"名古屋","nanjō":"南城","nara-ikoma":"奈良・生駒","nemuro":"根室","niigata":"新潟","oita":"大分","okayama":"岡山","okinawa":"沖縄","okuizumo":"奥出雲","omi":"近江","omuta":"大牟田","ōmuta":"大牟田","osaka":"大阪","paleotega":"古手賀沼","rokkō":"六甲","saga":"佐賀","saitama":"埼玉","sasebo":"佐世保","sendai":"仙台","seto–mino":"瀬戸・美濃","shiga":"滋賀","shiga-omi":"滋賀・近江","shimonita":"下仁田","shimōsa":"下総","shinano–mino":"信濃・美濃","shizuoka":"静岡","shizuoka-100km2":"静岡 100km²","shizuoka-core":"静岡中心部","shizuoka-haruno":"静岡・春野","shizuoka-mt":"静岡山間部","takamatsu":"高松","takatsuki":"高槻","tama hills":"多摩丘陵","tohoku":"東北","tohoku_pacific_coast":"東北太平洋岸","tokushima":"徳島","tokyo":"東京","tokyo50":"東京","tokyo-ome":"東京・青梅","tottori":"鳥取","toyo":"東予","tōtōmi":"遠江","wakayama":"和歌山","yaeyama":"八重山","yamagata":"山形","yamaguchi":"山口","yonezawa":"米沢","yoshimi":"吉見","japan_lidar":"全国LiDAR","hokkaidō":"北海道","iwate":"岩手","gunma":"群馬"},"places":{"Kashiwa, Chiba":"千葉県柏市","Miyawaka, Fukuoka":"福岡県宮若市","Nakama, Fukuoka":"福岡県中間市","Nanjō, Okinawa":"沖縄県南城市","Oku-Izumo, Shimane":"島根県奥出雲町","Sasaguri, Fukuoka":"福岡県篠栗町","Ōmuta":"大牟田","Odaira-juku, Nagano":"長野県 大平宿","Hokkaidō":"北海道","Kamogawa":"鴨川","Minakami/Numata":"水上・沼田","Tanabe, Wakayama":"和歌山県田辺市","Tsuruga, Shiga–Fukui":"敦賀・滋賀福井県境","Near Hanawa / Kosaka Mine":"花輪・小坂鉱山付近","Izu, Shizuoka":"静岡県伊豆","Tōno, Iwate":"岩手県遠野市","Chichibu, Saitama":"埼玉県秩父","Iwate":"岩手県","Mt. Nemoto":"根本山","Taga, Shiga":"滋賀県多賀町","Kusaki Dam, Gunma":"群馬県 草木ダム","Ōtsu, Shiga":"滋賀県大津市","Hannō, Saitama":"埼玉県飯能市","Tateyama, Chiba":"千葉県館山市","Hanamaki, Iwate":"岩手県花巻市","Kōriyama, Fukushima":"福島県郡山市","Hiroshima":"広島","Ibara, Okayama":"岡山県井原市","Ukyō-ku Umegahata, Kyoto":"京都市右京区梅ヶ畑","Hachinohe, Aomori":"青森県八戸市","Chōkai, Yurihonjō, Akita":"秋田県由利本荘市鳥海"}};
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
