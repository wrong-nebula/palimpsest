"""Wave-4 Complete Archipelago Sweep (`sweep_wave4_all_japan.py`).

Completes nationwide sub-canopy archaeological coverage across ALL remaining Konjakumap
regions and ALL 47 prefectures of Japan from Okinawa (26.3° N) to Northern Hokkaidō (43.8° N):
  - Part A (`--part west`, 21 corridors): Okinawa Ryūkyū Gusuku/Utaki, Miyazaki, Miyakonojō,
    Yatsushiro, Ōmuta/Shimabara, Ōita Bungo, Nagasaki, Yamaguchi, Shūnan/Suō, Matsue/Izumo,
    Tottori/Inaba, Tokushima/Awa, Tōyo/Besshi, Settsu–Harima, Iga, Fukui/Echizen,
    Ishikawa/Noto, Toyama/Etchū, Gifu/Mino, Ina Valley, and Yamanashi/Kai (Sone Hills).
  - Part B (`--part east`, 21 corridors): Nagano/Zenkōji, Niigata/Echigo, Kanagawa/Kamakura,
    Tokyo/Tama, Chiba/Kazusa, Saitama/Hiki, Gunma/Kōzuke, Tochigi/Shimotsuke, Ibaraki/Hitachi,
    Fukushima/Shinobu, Yonezawa/Okitama, Shōnai/Dewa, Iwate-Kennan/Hiraizumi, Sanriku/Kuji,
    Akita/Ugo, Hirosaki/Tsugaru, Aomori/Mutsu, Hakodate/Oshima, Muroran/Usu Chashi,
    Obihiro–Kushiro Chashi, and Asahikawa–Maoi.

Dual-channel discovery per corridor:
  1. Historical copperplate vanished-symbol FFT ZNCC scan (`⛩`, `卍`, `⚒`) across `z=16` (`2man`/`00`),
     `z=15` (`00` Meiji 1:50,000 upsampled 2x), and `kanto_rapid` (`1880s` Rapid Survey).
  2. Sub-canopy `1 m` `dem1a_png@z17` Bare-Earth LiDAR `8/8` closed-octant earthwork discovery
     (`古墳` Kofun tumuli, `山城` Sengoku yamajiro baileys, `グスク` Ryūkyū Gusuku, `チャシ` Ainu Chashi).
  3. Strict GSI `experimental_bvmap@z16` MVT vector veto (`symbol`, `label`, `structurel`, `road` `ftCode 2201`)
     + `seamlessphoto@z16` mature forest canopy check + Round-8 (`R8`) 9-class ensemble scoring.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import pickle
import time
import urllib.request

import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter

from sweep_all_todo_tiers import (
    COLAB_OUT,
    TILE_CACHE,
    compute_patch_morphometrics,
    render_qa_contact_sheet,
    sanitize,
)
from sweep_r6_multiregion import (
    fast_zncc_20,
    lonlat_to_tile,
    parse_mvt,
    tile_px_to_lonlat,
)
from sweep_wave2_blind import (
    CLASS_TO_KIND,
    WORK_DIR,
    load_exclusion_sets,
    score_batch_with_r8,
    spatial_nms,
)
from sweep_wave3_japan import (
    closed_8octant_prominence,
    load_gsi_muni_map,
    pure_unbuilt_forest_ok,
    reverse_geocode_nationwide,
)
from sweep_wave3b_fullsheet_japan import SYNTH_TMPLS
from sync_human_votes import haversine_m
from train_multimodal_r5 import CLASS_TO_IDX, TileStore, render_rrim_and_dem_grid
from train_multimodal_r6 import select_accel_device
from train_multimodal_r8 import ALL_9_CLASSES

WEST_JAPAN_SPECS = [
    {
        "corridor_key": "okinawa_gusuku",
        "sub_tier": "Wave4_Okinawa_RyukyuGusuku",
        "region_folder": "okinawas",
        "epoch": "00",
        "region_short": "Okinawa-W4",
        "region_label": "Okinawa (Chūbu Limestone Escarpments) 1919 Taishō + 1m-LiDAR Gusuku/Utaki Corridor",
        "elev_range": (25.0, 220.0),
        "earthwork_noun": "樹林下グスク・御嶽石灰岩塁段候補",
        "boxes": [(26.278, 26.33, 127.77, 127.828)],
    },
    {
        "corridor_key": "hyuga_miyazaki",
        "sub_tier": "Wave4_Hyuga_MiyazakiKofun",
        "region_folder": "miyazaki",
        "epoch": "00",
        "region_short": "Miyazaki-W4",
        "region_label": "Kyūshū (Miyazaki Ikime–Shimokitagata Plateau) 1902 Meiji + 1m-LiDAR Corridor",
        "elev_range": (18.0, 180.0),
        "boxes": [(31.908, 31.96, 131.31, 131.375)],
    },
    {
        "corridor_key": "hyuga_miyakonojo",
        "sub_tier": "Wave4_Hyuga_MiyakonojoShimazu",
        "region_folder": "miyakonojyou",
        "epoch": "01",
        "alt_epoch": "00",
        "region_short": "Miyakonojo-W4",
        "region_label": "Kyūshū (Miyakonojō–Mimata Shimazu Borderlands) 1902/1932 + 1m-LiDAR Corridor",
        "elev_range": (145.0, 440.0),
        "boxes": [(31.702, 31.75, 131.14, 131.205)],
    },
    {
        "corridor_key": "higo_yatsushiro",
        "sub_tier": "Wave4_Higo_YatsushiroKofun",
        "region_folder": "yatsushiro",
        "epoch": "00",
        "region_short": "Yatsushiro-W4",
        "region_label": "Kyūshū (Kumamoto Yatsushiro–Hinagu Foothills) 1901 Meiji + 1m-LiDAR Corridor",
        "elev_range": (20.0, 320.0),
        "boxes": [(32.408, 32.46, 130.56, 130.625)],
    },
    {
        "corridor_key": "chikugo_shimabara",
        "sub_tier": "Wave4_Ariake_ShimabaraMiike",
        "region_folder": "omuta",
        "epoch": "00",
        "region_short": "Ariake-W4",
        "region_label": "Kyūshū (Shimabara–Ōmuta Ariake Rim) 1900 Meiji + 1m-LiDAR Corridor",
        "elev_range": (25.0, 340.0),
        "boxes": [(32.698, 32.75, 130.31, 130.365)],
    },
    {
        "corridor_key": "bungo_oita",
        "sub_tier": "Wave4_Bungo_OitaOtomo",
        "region_folder": "oita",
        "epoch": "00",
        "region_short": "Oita-W4",
        "region_label": "Kyūshū (Ōita Bungo–Kanzaki Hills) 1914 Taishō + 1m-LiDAR Corridor",
        "elev_range": (22.0, 290.0),
        "boxes": [(33.208, 33.26, 131.79, 131.862)],
    },
    {
        "corridor_key": "hizen_nagasaki",
        "sub_tier": "Wave4_Hizen_NagasakiYagami",
        "region_folder": "nagasaki",
        "epoch": "2man",
        "alt_epoch": "00",
        "region_short": "Nagasaki-W4",
        "region_label": "Kyūshū (Nagasaki Yagami–Isahaya Hills) 1900 Meiji + 1m-LiDAR Corridor",
        "elev_range": (28.0, 340.0),
        "boxes": [(32.748, 32.80, 129.91, 129.968)],
    },
    {
        "corridor_key": "suo_yamaguchi",
        "sub_tier": "Wave4_Suo_YamaguchiOuchi",
        "region_folder": "yamaguchi",
        "epoch": "2man",
        "alt_epoch": "00",
        "region_short": "Yamaguchi-W4",
        "region_label": "Chūgoku (Yamaguchi Ōuchi Basin Rim) 1897 Meiji + 1m-LiDAR Corridor",
        "elev_range": (45.0, 380.0),
        "boxes": [(34.158, 34.20, 131.50, 131.572)],
    },
    {
        "corridor_key": "suo_shunan",
        "sub_tier": "Wave4_Suo_ShunanKofun",
        "region_folder": "shunan",
        "epoch": "00",
        "region_short": "Shunan-W4",
        "region_label": "Chūgoku (Yamaguchi Shūnan–Kudamatsu Hills) 1899 Meiji + 1m-LiDAR Corridor",
        "elev_range": (25.0, 320.0),
        "boxes": [(34.062, 34.11, 131.84, 131.902)],
    },
    {
        "corridor_key": "izumo_matsue",
        "sub_tier": "Wave4_Izumo_SacredKofun",
        "region_folder": "matsue",
        "epoch": "00",
        "region_short": "Izumo-W4",
        "region_label": "San'in (Shimane Izumo–Shinji Sacred Hills) 1915 Taishō + 1m-LiDAR Corridor",
        "elev_range": (20.0, 280.0),
        "boxes": [(35.342, 35.39, 132.78, 132.848)],
    },
    {
        "corridor_key": "inaba_tottori",
        "sub_tier": "Wave4_Inaba_TottoriKofun",
        "region_folder": "tottori",
        "epoch": "2man",
        "alt_epoch": "00",
        "region_short": "Tottori-W4",
        "region_label": "San'in (Tottori Inaba Kokufu Hills) 1897 Meiji + 1m-LiDAR Corridor",
        "elev_range": (20.0, 290.0),
        "boxes": [(35.492, 35.54, 134.24, 134.298)],
    },
    {
        "corridor_key": "awa_tokushima",
        "sub_tier": "Wave4_Awa_TokushimaKofun",
        "region_folder": "tokushima",
        "epoch": "2man",
        "alt_epoch": "00",
        "region_short": "Tokushima-W4",
        "region_label": "Shikoku (Tokushima Awa Kokubunji–Ishii Hills) 1896 Meiji + 1m-LiDAR Corridor",
        "elev_range": (20.0, 280.0),
        "boxes": [(34.022, 34.07, 134.41, 134.472)],
    },
    {
        "corridor_key": "iyo_toyo_besshi",
        "sub_tier": "Wave4_Toyo_NiihamaBesshi",
        "region_folder": "toyo",
        "epoch": "00",
        "region_short": "Toyo-W4",
        "region_label": "Shikoku (Ehime Niihama–Besshi Foothills) 1898 Meiji + 1m-LiDAR Corridor",
        "elev_range": (30.0, 380.0),
        "boxes": [(33.928, 33.98, 133.29, 133.358)],
    },
    {
        "corridor_key": "settsu_kobe_west",
        "sub_tier": "Wave4_Settsu_HarimaBorder",
        "region_folder": "keihansin",
        "epoch": "2man",
        "alt_epoch": "00",
        "region_short": "Hyogo-W4",
        "region_label": "Kinki (West Kōbe Zenkai–Ikawadani Hills) 1892 Meiji + 1m-LiDAR Corridor",
        "elev_range": (55.0, 320.0),
        "boxes": [(34.682, 34.73, 135.04, 135.105)],
    },
    {
        "corridor_key": "iga_nabari",
        "sub_tier": "Wave4_Iga_Yamajiro",
        "region_folder": "iga",
        "epoch": "00",
        "region_short": "Iga-W4",
        "region_label": "Kinki (Mie Iga–Nabari Fortified Hills) 1892 Meiji + 1m-LiDAR Corridor",
        "elev_range": (190.0, 520.0),
        "boxes": [(34.562, 34.61, 136.09, 136.160)],
    },
    {
        "corridor_key": "echizen_fukui",
        "sub_tier": "Wave4_Echizen_TakefuKofun",
        "region_folder": "fukui",
        "epoch": "00",
        "alt_epoch": "2man",
        "region_short": "Fukui-W4",
        "region_label": "Hokuriku (Fukui Echizen Takefu–Sabae Hills) 1909/1930 + 1m-LiDAR Corridor",
        "elev_range": (25.0, 320.0),
        "boxes": [(35.840, 35.89, 136.16, 136.220)],
    },
    {
        "corridor_key": "noto_nanao",
        "sub_tier": "Wave4_Noto_NanaoHatakeyama",
        "region_folder": "kanazawa",
        "epoch": "gazo1",
        "hist_url_override": "gazo1",
        "region_short": "Noto-W4",
        "region_label": "Hokuriku (Ishikawa Nanao–Noto Kokubunji Hills) 1975 Aerial + 1m-LiDAR Corridor",
        "elev_range": (18.0, 290.0),
        "boxes": [(37.000, 37.05, 136.93, 136.992)],
    },
    {
        "corridor_key": "etchu_toyama",
        "sub_tier": "Wave4_Etchu_KurehaKofun",
        "region_folder": "kanazawa",
        "epoch": "gazo1",
        "hist_url_override": "gazo1",
        "region_short": "Toyama-W4",
        "region_label": "Hokuriku (Toyama Kureha Ridge Kofun & Castles) 1975 Aerial + 1m-LiDAR Corridor",
        "elev_range": (18.0, 220.0),
        "boxes": [(36.686, 36.73, 137.13, 137.192)],
    },
    {
        "corridor_key": "mino_gifu_north",
        "sub_tier": "Wave4_Mino_SekiGifu",
        "region_folder": "chukyo",
        "epoch": "2man",
        "alt_epoch": "00",
        "region_short": "Gifu-W4",
        "region_label": "Chūbu (Gifu Northern Nagara–Seki Kofun Hills) 1891 Meiji + 1m-LiDAR Corridor",
        "elev_range": (35.0, 340.0),
        "boxes": [(35.450, 35.49, 136.77, 136.832)],
    },
    {
        "corridor_key": "shinano_ina",
        "sub_tier": "Wave4_Shinano_InaTakeda",
        "region_folder": "ina",
        "epoch": "00",
        "region_short": "Ina-W4",
        "region_label": "Chūbu (Nagano Iida–Tenryū Terraces) 1911 Meiji + 1m-LiDAR Corridor",
        "elev_range": (380.0, 680.0),
        "boxes": [(35.400, 35.45, 137.79, 137.860)],
    },
    {
        "corridor_key": "kai_yamanashi",
        "sub_tier": "Wave4_Kai_SoneKofun",
        "region_folder": "numazu",
        "epoch": "gazo1",
        "hist_url_override": "gazo1",
        "region_short": "Yamanashi-W4",
        "region_label": "Chūbu (Yamanashi Kōfu Sone Kofun Hills) 1975 Aerial + 1m-LiDAR Corridor",
        "elev_range": (260.0, 560.0),
        "boxes": [(35.570, 35.61, 138.54, 138.612)],
    },
]

EAST_NORTH_JAPAN_SPECS = [
    {
        "corridor_key": "shinano_zenkoji",
        "sub_tier": "Wave4_Shinano_ZenkojiKawanakajima",
        "region_folder": "nagano",
        "epoch": "00",
        "region_short": "NaganoN-W4",
        "region_label": "Chūbu (Nagano Zenkōji–Matsushiro Rim) 1912 Meiji + 1m-LiDAR Corridor",
        "elev_range": (360.0, 680.0),
        "boxes": [(36.592, 36.64, 138.09, 138.160)],
    },
    {
        "corridor_key": "echigo_joetsu",
        "sub_tier": "Wave4_Echigo_KasugayamaUesugi",
        "region_folder": "niigata",
        "epoch": "00",
        "region_short": "Niigata-W4",
        "region_label": "Shin'etsu (Niigata Jōetsu Kasugayama–Takada Hills) 1910 Meiji + 1m-LiDAR Corridor",
        "elev_range": (25.0, 290.0),
        "boxes": [(37.125, 37.17, 138.16, 138.228)],
    },
    {
        "corridor_key": "sagami_kamakura",
        "sub_tier": "Wave4_Sagami_KamakuraMiura",
        "region_folder": "tokyo50",
        "epoch": "kanto_rapid",
        "hist_url_override": "kanto_rapid",
        "region_short": "Kanagawa-W4",
        "region_label": "Kantō (Kanagawa Kamakura–Miura Fortified Ridges) 1882 Rapid Survey + 1m-LiDAR Corridor",
        "elev_range": (25.0, 175.0),
        "boxes": [(35.318, 35.36, 139.54, 139.598)],
    },
    {
        "corridor_key": "musashi_tama",
        "sub_tier": "Wave4_Musashi_HachiojiTama",
        "region_folder": "tokyo50",
        "epoch": "2man",
        "alt_epoch": "00",
        "region_short": "Tokyo-W4",
        "region_label": "Kantō (Tokyo Hachiōji–Akiruno Hills) 1896 Meiji + 1m-LiDAR Corridor",
        "elev_range": (95.0, 320.0),
        "boxes": [(35.678, 35.73, 139.30, 139.365)],
    },
    {
        "corridor_key": "kazusa_ichihara",
        "sub_tier": "Wave4_Kazusa_IchiharaKofun",
        "region_folder": "kanto",
        "epoch": "kanto_rapid",
        "hist_url_override": "kanto_rapid",
        "region_short": "Chiba-W4",
        "region_label": "Kantō (Chiba Ichihara–Kazusa Plateau Kofun) 1882 Rapid Survey + 1m-LiDAR Corridor",
        "elev_range": (18.0, 135.0),
        "boxes": [(35.458, 35.50, 140.11, 140.172)],
    },
    {
        "corridor_key": "musashi_hiki",
        "sub_tier": "Wave4_Musashi_HikiRanzan",
        "region_folder": "kanto",
        "epoch": "kanto_rapid",
        "hist_url_override": "kanto_rapid",
        "region_short": "Saitama-W4",
        "region_label": "Kantō (Saitama Hiki–Ranzan Castle & Kofun Hills) 1884 Rapid Survey + 1m-LiDAR Corridor",
        "elev_range": (32.0, 195.0),
        "boxes": [(36.008, 36.05, 139.33, 139.398)],
    },
    {
        "corridor_key": "kozuke_takasaki",
        "sub_tier": "Wave4_Kozuke_TakasakiKofun",
        "region_folder": "kanto",
        "epoch": "00",
        "region_short": "Gunma-W4",
        "region_label": "Kantō (Gunma Takasaki Kannon-yama Hills) 1894 Meiji + 1m-LiDAR Corridor",
        "elev_range": (90.0, 280.0),
        "boxes": [(36.268, 36.31, 138.99, 139.052)],
    },
    {
        "corridor_key": "shimotsuke_mooka",
        "sub_tier": "Wave4_Shimotsuke_MashikoKofun",
        "region_folder": "kanto",
        "epoch": "00",
        "region_short": "Tochigi-W4",
        "region_label": "Kantō (Tochigi Mooka–Mashiko Hills) 1894 Meiji + 1m-LiDAR Corridor",
        "elev_range": (85.0, 290.0),
        "boxes": [(36.398, 36.45, 140.09, 140.160)],
    },
    {
        "corridor_key": "hitachi_daigo",
        "sub_tier": "Wave4_Hitachi_SatakeYamajiro",
        "region_folder": "kanto",
        "epoch": "00",
        "region_short": "Ibaraki-W4",
        "region_label": "Kantō (Ibaraki Daigo–Kuji Satake Hills) 1894 Meiji + 1m-LiDAR Corridor",
        "elev_range": (105.0, 380.0),
        "boxes": [(36.752, 36.80, 140.32, 140.390)],
    },
    {
        "corridor_key": "iwashiro_fukushima",
        "sub_tier": "Wave4_Iwashiro_ShinobuDate",
        "region_folder": "fukushima",
        "epoch": "00",
        "region_short": "Fukushima-W4",
        "region_label": "Tōhoku (Fukushima Shinobu–Date Foothills) 1908 Meiji + 1m-LiDAR Corridor",
        "elev_range": (65.0, 340.0),
        "boxes": [(37.742, 37.79, 140.44, 140.500)],
    },
    {
        "corridor_key": "okitama_yonezawa",
        "sub_tier": "Wave4_Okitama_NanyoUesugi",
        "region_folder": "yonezawa",
        "epoch": "00",
        "region_short": "Yonezawa-W4",
        "region_label": "Tōhoku (Yamagata Okitama–Nagai Foothills) 1908 Meiji + 1m-LiDAR Corridor",
        "elev_range": (210.0, 520.0),
        "boxes": [(38.095, 38.14, 140.04, 140.110)],
    },
    {
        "corridor_key": "dewa_shonai",
        "sub_tier": "Wave4_Dewa_ShonaiHills",
        "region_folder": "syonai",
        "epoch": "00",
        "region_short": "Shonai-W4",
        "region_label": "Tōhoku (Yamagata Shōnai–Hirata Foothills) 1913 Meiji + 1m-LiDAR Corridor",
        "elev_range": (25.0, 260.0),
        "boxes": [(38.880, 38.93, 139.91, 139.980)],
    },
    {
        "corridor_key": "oshu_hiraizumi",
        "sub_tier": "Wave4_Oshu_HiraizumiIchinoseki",
        "region_folder": "iwatekennan",
        "epoch": "00",
        "region_short": "Hiraizumi-W4",
        "region_label": "Tōhoku (Iwate Ichinoseki–Hiraizumi Fujiwara Hills) 1913 Meiji + 1m-LiDAR Corridor",
        "elev_range": (30.0, 240.0),
        "boxes": [(38.938, 38.99, 141.09, 141.158)],
    },
    {
        "corridor_key": "sanriku_noda",
        "sub_tier": "Wave4_Sanriku_KujiNoda",
        "region_folder": "tohoku_pacific_coast",
        "epoch": "00",
        "region_short": "Sanriku-W4",
        "region_label": "Tōhoku (Iwate Sanriku Kuji–Noda Terraces) 1901 Meiji + 1m-LiDAR Corridor",
        "elev_range": (35.0, 320.0),
        "boxes": [(40.030, 40.08, 141.79, 141.855)],
    },
    {
        "corridor_key": "ugo_akita",
        "sub_tier": "Wave4_Ugo_AkitaKubota",
        "region_folder": "akita",
        "epoch": "00",
        "region_short": "Akita-W4",
        "region_label": "Tōhoku (Akita Wada–Kawabe Foothills) 1912 Meiji + 1m-LiDAR Corridor",
        "elev_range": (22.0, 240.0),
        "boxes": [(39.590, 39.64, 140.16, 140.220)],
    },
    {
        "corridor_key": "tsugaru_hirosaki",
        "sub_tier": "Wave4_Tsugaru_OwaniHirosaki",
        "region_folder": "hirosaki",
        "epoch": "00",
        "region_short": "Tsugaru-W4",
        "region_label": "Tōhoku (Aomori Tsugaru Ōwani–Ishikawa Castles) 1912 Meiji + 1m-LiDAR Corridor",
        "elev_range": (75.0, 360.0),
        "boxes": [(40.520, 40.57, 140.56, 140.620)],
    },
    {
        "corridor_key": "mutsu_aomori",
        "sub_tier": "Wave4_Mutsu_AomoriNonai",
        "region_folder": "aomori",
        "epoch": "00",
        "region_short": "Aomori-W4",
        "region_label": "Tōhoku (Aomori Nonai–Asamushi Foothills) 1912 Meiji + 1m-LiDAR Corridor",
        "elev_range": (30.0, 390.0),
        "boxes": [(40.762, 40.81, 140.81, 140.868)],
    },
    {
        "corridor_key": "oshima_hakodate",
        "sub_tier": "Wave4_Hokkaido_HakodateJinya",
        "region_folder": "hakodate",
        "epoch": "00",
        "region_short": "Hakodate-W4",
        "region_label": "Hokkaidō (Hokuto–Hakodate Hekirichi Jinya Hills) 1915 Taishō + 1m-LiDAR Corridor",
        "elev_range": (35.0, 380.0),
        "earthwork_noun": "樹林下チャシ・陣屋土塁候補",
        "boxes": [(41.870, 41.92, 140.50, 140.570)],
    },
    {
        "corridor_key": "iburi_usu_chashi",
        "sub_tier": "Wave4_Hokkaido_UsuChashi",
        "region_folder": "muroran",
        "epoch": "00",
        "region_short": "Iburi-W4",
        "region_label": "Hokkaidō (Date–Usu Coastal Chashi Terraces) 1896 Meiji + 1m-LiDAR Corridor",
        "elev_range": (20.0, 260.0),
        "earthwork_noun": "樹林下チャシ(アイヌ砦)・壕塁候補",
        "boxes": [(42.510, 42.56, 140.84, 140.900)],
    },
    {
        "corridor_key": "doto_tokachi_kushiro",
        "sub_tier": "Wave4_Hokkaido_TokachiKushiroChashi",
        "region_folder": "obihiro",
        "epoch": "00",
        "region_short": "Doto-W4",
        "region_label": "Hokkaidō (Tokachi–Kushiro River-Terrace Chashi) 1896 Meiji + 1m-LiDAR Corridor",
        "elev_range": (18.0, 180.0),
        "earthwork_noun": "樹林下河岸段丘チャシ(アイヌ砦)候補",
        "boxes": [
            (42.935, 42.98, 143.10, 143.168),
            (43.068, 43.11, 144.30, 144.362),
        ],
    },
    {
        "corridor_key": "dohoku_asahikawa",
        "sub_tier": "Wave4_Hokkaido_KamikawaMaoi",
        "region_folder": "asahikawa",
        "epoch": "00",
        "region_short": "Kamikawa-W4",
        "region_label": "Hokkaidō (Asahikawa Kamikawa Hills) 1916 Taishō + 1m-LiDAR Corridor",
        "elev_range": (95.0, 260.0),
        "earthwork_noun": "樹林下チャシ・明治開拓社祠段丘候補",
        "boxes": [(43.755, 43.80, 142.26, 142.325)],
    },
]


def _near_any(lat: float, lon: float, pts: list[tuple[float, float]], rad_m: float) -> bool:
    dlat = rad_m / 111_000.0
    dlon = rad_m / 88_000.0
    for pla, plo in pts:
        if abs(lat - pla) <= dlat and abs(lon - plo) <= dlon:
            if haversine_m(lat, lon, pla, plo) <= rad_m:
                return True
    return False


def vet_candidates_gsi_mvt_strict(cands: list[dict]) -> list[dict]:
    """Veto candidates near extant shrines/temples/schools, golf/quarries/parks, towers, or paved roads."""
    if not cands:
        return []
    z = 16
    tile_set: set[tuple[int, int]] = set()
    for c in cands:
        tx, ty = lonlat_to_tile(c["lat"], c["lon"], z)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                tile_set.add((tx + dx, ty + dy))

    extant_sacred: list[tuple[float, float]] = []
    bad_landuse: list[tuple[float, float]] = []
    bad_infra: list[tuple[float, float]] = []
    paved_road_pts: list[tuple[float, float]] = []

    def _fetch_one(xy: tuple[int, int]):
        tx, ty = xy
        url = f"https://cyberjapandata.gsi.go.jp/xyz/experimental_bvmap/{z}/{tx}/{ty}.pbf"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "PalimpsestW4/1.0"})
            with urllib.request.urlopen(req, timeout=7) as r:
                if r.status == 200:
                    return tx, ty, parse_mvt(r.read(), {"symbol", "label", "structurel", "road"})
        except Exception:
            pass
        return tx, ty, {}

    with ThreadPoolExecutor(max_workers=24) as ex:
        for tx, ty, layers in ex.map(_fetch_one, sorted(tile_set)):
            for f in layers.get("symbol", []):
                fx, fy = f["pts"][0]
                if not (-0.02 <= fx <= 1.02 and -0.02 <= fy <= 1.02):
                    continue
                lon, lat = tile_px_to_lonlat(tx, ty, fx * 256.0, fy * 256.0, z)
                ft = f["props"].get("ftCode")
                if ft in (3231, 3232, 3241, 3242, 3243, 3244):
                    extant_sacred.append((lat, lon))
                elif ft in (6331, 4103):
                    bad_landuse.append((lat, lon))
                elif ft in (8105, 4201, 6313, 6314):
                    bad_infra.append((lat, lon))
            for f in layers.get("label", []):
                fx, fy = f["pts"][0]
                if not (-0.05 <= fx <= 1.05 and -0.05 <= fy <= 1.05):
                    continue
                lon, lat = tile_px_to_lonlat(tx, ty, fx * 256.0, fy * 256.0, z)
                ctg = f["props"].get("annoCtg")
                knj = str(f["props"].get("knj", ""))
                if ctg in (661, 662, 885) or any(
                    w in knj
                    for w in ("神社", "神宮", "八幡宮", "天満宮", "稲荷", "寺", "観音", "薬師", "不動", "大師", "小学校", "中学校", "高校")
                ):
                    extant_sacred.append((lat, lon))
                if any(w in knj for w in ("ゴルフ", "カントリー", "採石", "鉱山", "変電所", "浄水場", "霊園", "スキー", "サービスエリア", "インター")):
                    bad_landuse.append((lat, lon))
            for f in layers.get("structurel", []):
                if f["props"].get("ftCode") == 4201 and f["pts"]:
                    fx = sum(p[0] for p in f["pts"]) / len(f["pts"])
                    fy = sum(p[1] for p in f["pts"]) / len(f["pts"])
                    lon, lat = tile_px_to_lonlat(tx, ty, fx * 256.0, fy * 256.0, z)
                    bad_infra.append((lat, lon))
            for f in layers.get("road", []):
                ft = f["props"].get("ftCode")
                if ft in (2201, 2202, 2203, 2204, 2701, 2702, 2703, 2704):
                    for fx, fy in f["pts"][::2]:
                        if 0.0 <= fx <= 1.0 and 0.0 <= fy <= 1.0:
                            lon, lat = tile_px_to_lonlat(tx, ty, fx * 256.0, fy * 256.0, z)
                            paved_road_pts.append((lat, lon))

    kept = []
    for c in cands:
        la, lo = c["lat"], c["lon"]
        if _near_any(la, lo, extant_sacred, 160.0):
            continue
        if _near_any(la, lo, bad_landuse, 420.0):
            continue
        if _near_any(la, lo, bad_infra, 95.0):
            continue
        if _near_any(la, lo, paved_road_pts, 30.0):
            continue
        kept.append(c)
    return kept


def scan_corridor(
    spec: dict,
    store: TileStore,
    kj_index: dict,
    scan_banks: dict[str, list[np.ndarray]],
    known_pts: list[tuple[float, float]],
    veto_pts: list[tuple[float, float]],
) -> list[dict]:
    rf = spec["region_folder"]
    ep = spec["epoch"]
    emin, emax = spec["elev_range"]

    # Determine historical tile zoom for symbol scan (`16` for 2man/00@z16, `15` for Meiji 1:50k, `17` for kanto_rapid)
    z_hist = 0
    if ep == "kanto_rapid":
        z_hist = 17
    elif ep in ("2man", "00", "01", "02"):
        for e_rec in kj_index.get(rf, []):
            if e_rec["ep"] == ep:
                z_hist = int(e_rec["z"])
                break

    raw_peaks: list[dict] = []

    # Channel 1: Historical copperplate vanished-symbol scan (`⛩`, `卍`, `⚒`)
    if z_hist in (15, 16, 17):
        for la0, la1, lo0, lo1 in spec["boxes"]:
            z_eq = 16
            tx0, ty1 = lonlat_to_tile(la0, lo0, z_eq)
            tx1, ty0 = lonlat_to_tile(la1, lo1, z_eq)
            h_px = (ty1 - ty0 + 1) * 256
            w_px = (tx1 - tx0 + 1) * 256
            mos = np.full((h_px, w_px, 3), 242, dtype=np.uint8)
            valid_mask = np.zeros((h_px, w_px), dtype=bool)

            if z_hist == 16:
                jobs = [(tx, ty) for ty in range(ty0, ty1 + 1) for tx in range(tx0, tx1 + 1)]

                def _fetch_z16(xy):
                    tx, ty = xy
                    url = f"https://ktgis.net/kjmapw/kjtilemap/{rf}/{ep}/16/{tx}/{(1 << 16) - ty - 1}.png"
                    arr, ok = store.fetch_rgb_tile(url)
                    return tx, ty, arr, ok

                with ThreadPoolExecutor(max_workers=12) as ex:
                    for tx, ty, arr, ok in ex.map(_fetch_z16, jobs):
                        if ok and float(arr.std()) > 4.0 and float(arr.mean()) < 248.0:
                            ys0, ys1 = (ty - ty0) * 256, (ty - ty0 + 1) * 256
                            xs0, xs1 = (tx - tx0) * 256, (tx - tx0 + 1) * 256
                            mos[ys0:ys1, xs0:xs1] = arr
                            valid_mask[ys0:ys1, xs0:xs1] = True
            elif z_hist == 15:
                p_tiles = sorted({(tx >> 1, ty >> 1) for ty in range(ty0, ty1 + 1) for tx in range(tx0, tx1 + 1)})

                def _fetch_z15(pxy):
                    px, py = pxy
                    url = f"https://ktgis.net/kjmapw/kjtilemap/{rf}/{ep}/15/{px}/{(1 << 15) - py - 1}.png"
                    arr, ok = store.fetch_rgb_tile(url)
                    return px, py, arr, ok

                with ThreadPoolExecutor(max_workers=8) as ex:
                    for px, py, arr, ok in ex.map(_fetch_z15, p_tiles):
                        if not (ok and float(arr.std()) > 4.0 and float(arr.mean()) < 248.0):
                            continue
                        up512 = np.array(Image.fromarray(arr).resize((512, 512), Image.Resampling.BILINEAR))
                        for qy in (0, 1):
                            for qx in (0, 1):
                                tx, ty = px * 2 + qx, py * 2 + qy
                                if tx0 <= tx <= tx1 and ty0 <= ty <= ty1:
                                    ys0, ys1 = (ty - ty0) * 256, (ty - ty0 + 1) * 256
                                    xs0, xs1 = (tx - tx0) * 256, (tx - tx0 + 1) * 256
                                    mos[ys0:ys1, xs0:xs1] = up512[qy * 256 : (qy + 1) * 256, qx * 256 : (qx + 1) * 256]
                                    valid_mask[ys0:ys1, xs0:xs1] = True
            elif z_hist == 17:
                c_tiles = [
                    (tx * 2 + qx, ty * 2 + qy)
                    for ty in range(ty0, ty1 + 1)
                    for tx in range(tx0, tx1 + 1)
                    for qy in (0, 1)
                    for qx in (0, 1)
                ]

                def _fetch_kr(cxy):
                    cx, cy = cxy
                    url = f"https://boiledorange73.sakura.ne.jp/ws/tile/Kanto_Rapid-900913/17/{cx}/{cy}.png"
                    arr, ok = store.fetch_rgb_tile(url)
                    return cx, cy, arr, ok

                with ThreadPoolExecutor(max_workers=16) as ex:
                    for cx, cy, arr, ok in ex.map(_fetch_kr, c_tiles):
                        if ok and float(arr.std()) > 4.0 and float(arr.mean()) < 248.0:
                            tx, ty = cx >> 1, cy >> 1
                            qy, qx = cy & 1, cx & 1
                            dn128 = np.array(Image.fromarray(arr).resize((128, 128), Image.Resampling.BILINEAR))
                            ys0 = (ty - ty0) * 256 + qy * 128
                            xs0 = (tx - tx0) * 256 + qx * 128
                            mos[ys0 : ys0 + 128, xs0 : xs0 + 128] = dn128
                            valid_mask[ys0 : ys0 + 128, xs0 : xs0 + 128] = True

            if valid_mask.any():
                r_f, g_f, b_f = mos[:, :, 0].astype(np.float32), mos[:, :, 1].astype(np.float32), mos[:, :, 2].astype(np.float32)
                lum = 0.299 * r_f + 0.587 * g_f + 0.114 * b_f
                ink = np.clip((185.0 - lum) / 135.0, 0.0, 1.0)
                chroma = np.maximum(np.maximum(r_f, g_f), b_f) - np.minimum(np.minimum(r_f, g_f), b_f)
                ink[chroma > 52.0] *= 0.25
                ink[~valid_mask] = 0.0

                for cls_k, tmpls in scan_banks.items():
                    zmax = np.zeros_like(ink, dtype=np.float32)
                    for tmpl in tmpls:
                        zmap = fast_zncc_20(ink, tmpl)
                        np.maximum(zmax, zmap, out=zmax)
                    thr = 0.50 if z_hist == 15 else 0.52
                    loc_max = (zmax >= thr) & (zmax == maximum_filter(zmax, size=19))
                    ys, xs = np.where(loc_max)
                    for y_i, x_i in zip(ys, xs):
                        p20 = ink[max(0, y_i - 10) : y_i + 10, max(0, x_i - 10) : x_i + 10]
                        if p20.shape != (20, 20):
                            continue
                        ink_f = float((p20 > 0.30).mean())
                        if not (0.09 <= ink_f <= 0.52):
                            continue
                        tx = tx0 + (x_i // 256)
                        ty = ty0 + (y_i // 256)
                        lon, lat = tile_px_to_lonlat(tx, ty, (x_i % 256) + 0.5, (y_i % 256) + 0.5, z_eq)
                        if not (la0 <= lat <= la1 and lo0 <= lon <= lo1):
                            continue
                        if _near_any(lat, lon, known_pts, 95.0) or _near_any(lat, lon, veto_pts, 65.0):
                            continue
                        raw_peaks.append(
                            {
                                "lat": float(lat),
                                "lon": float(lon),
                                "scan_cls": cls_k,
                                "epoch_hit": ep,
                                "zncc": float(zmax[y_i, x_i]),
                                "score": float(zmax[y_i, x_i]),
                                "mode": "symbol",
                            }
                        )

    sym_peaks = spatial_nms(raw_peaks, 145.0)[:24]

    # Channel 2: 1m Bare-Earth LiDAR (`dem1a_png@z17`) 8/8 closed-octant sub-canopy earthwork scan
    mound_peaks: list[dict] = []
    for la0, la1, lo0, lo1 in spec["boxes"]:
        z17 = 17
        tx0, ty1 = lonlat_to_tile(la0, lo0, z17)
        tx1, ty0 = lonlat_to_tile(la1, lo1, z17)
        tile_jobs = [(tx, ty) for ty in range(ty0, ty1 + 1) for tx in range(tx0, tx1 + 1)]

        def _scan_1m(xy):
            tx, ty = xy
            arr = store.fetch_dem_tile("dem1a_png", z17, tx, ty)
            if arr is None:
                return []
            fin = np.isfinite(arr)
            if float(fin.mean()) < 0.85:
                return []
            med_e = float(np.nanmedian(arr))
            if not (emin - 15.0 <= med_e <= emax + 25.0):
                return []
            e_fill = np.where(fin, arr, med_e).astype(np.float32)
            H, W = e_fill.shape
            c_step = 8
            ys_g = np.arange(28, H - 28, c_step)
            xs_g = np.arange(28, W - 28, c_step)
            yy, xx = np.meshgrid(ys_g, xs_g, indexing="ij")
            c_z = e_fill[yy, xx]
            ring_vals = []
            for k in range(8):
                ang = k * (np.pi / 4.0)
                ry = np.clip(np.round(yy + 18.0 * np.sin(ang)).astype(int), 0, H - 1)
                rx = np.clip(np.round(xx + 18.0 * np.cos(ang)).astype(int), 0, W - 1)
                ring_vals.append(e_fill[ry, rx])
            min_drop = c_z - np.maximum.reduce(ring_vals)
            keep = (min_drop >= 1.35) & (c_z >= emin) & (c_z <= emax)
            if not np.any(keep):
                return []
            hits = []
            for iy, ix in zip(*np.where(keep)):
                py, px = int(ys_g[iy]), int(xs_g[ix])
                lon, lat = tile_px_to_lonlat(tx, ty, px + 0.5, py + 0.5, z17)
                if la0 <= lat <= la1 and lo0 <= lon <= lo1:
                    hits.append((float(min_drop[iy, ix]), float(lat), float(lon)))
            hits.sort(key=lambda t: -t[0])
            return hits[:3]

        with ThreadPoolExecutor(max_workers=16) as ex:
            for thits in ex.map(_scan_1m, tile_jobs):
                for md, lat, lon in thits:
                    if _near_any(lat, lon, known_pts, 95.0) or _near_any(lat, lon, veto_pts, 65.0):
                        continue
                    mound_peaks.append(
                        {
                            "lat": lat,
                            "lon": lon,
                            "scan_cls": "burial_mound",
                            "epoch_hit": ep,
                            "zncc": 0.0,
                            "score": md,
                            "mode": "mound8",
                        }
                    )

    mound_peaks = spatial_nms(mound_peaks, 165.0)[:24]

    combined = sym_peaks + mound_peaks
    if not combined:
        return []

    # Fast modern forest canopy + zero modern GSI symbol/road ink check (`pure_unbuilt_forest_ok` returns `(bool, float)`)
    def _forest_gate(p: dict):
        ok_f, p90 = pure_unbuilt_forest_ok(store, p["lat"], p["lon"])
        if ok_f:
            p["forest_p90"] = round(float(p90), 1)
            return p
        return None

    with ThreadPoolExecutor(max_workers=16) as ex:
        forest_kept = [p for p in ex.map(_forest_gate, combined) if p is not None]

    # Strict GSI MVT vector veto (extant shrines/temples/schools, golf/quarries/parks, towers, paved roads)
    mvt_kept = vet_candidates_gsi_mvt_strict(forest_kept)
    if not mvt_kept:
        store._mem_rgb.clear()
        store._mem_dem.clear()
        return []

    # Full 192x192 1m LiDAR morphological verification (with summit peak recentering for 8/8 mounds)
    verified: list[dict] = []
    for p in mvt_kept:
        la, lo = p["lat"], p["lon"]
        _, elev_192, wat_192, tier, cov1 = render_rrim_and_dem_grid(store, la, lo, span_m=300.0, strict_1m=True)
        if tier < 0.9 or cov1 < 0.92 or float(wat_192[80:112, 80:112].mean()) > 0.015:
            continue
        if p["mode"] == "symbol":
            el_c = float(elev_192[96, 96])
            if not (emin <= el_c <= emax):
                continue
            m = compute_patch_morphometrics(elev_192, 300.0)
            cls_k = p["scan_cls"]
            if cls_k in ("shrine_torii", "temple_manji"):
                if m["scarp_p90_deg"] < 12.5 and m["dog_dome_m"] < 0.95:
                    continue
                if m["pad_slope_deg"] > 22.0:
                    continue
            else:
                if max(abs(m["dog_dome_m"]), m.get("pit_depth_m", 0.0)) < 0.95 or m["scarp_p90_deg"] < 12.5:
                    continue
            m["dem1a_cov"] = round(float(cov1), 3)
            m["elev_m"] = round(el_c, 2)
            m["zncc_peak"] = round(p["zncc"], 4)
            m["forest_p90"] = p.get("forest_p90", 0.0)
            sym_ja = {"shrine_torii": "明治期消滅社祠(⛩)", "temple_manji": "明治期廃寺堂宇(卍)", "mine_quarry": "明治期廃坑・採掘跡(⚒)"}[cls_k]
            verified.append(
                {
                    "lat": la,
                    "lon": lo,
                    "corridor_key": spec["corridor_key"],
                    "sub_tier": spec["sub_tier"],
                    "region_folder": rf,
                    "region_short": spec["region_short"],
                    "region_label": spec["region_label"],
                    "epoch": p["epoch_hit"],
                    "epoch_label": f"Konjakumap {rf}:{p['epoch_hit']} + 1m Bare-Earth LiDAR",
                    "hist_url_override": spec.get("hist_url_override"),
                    "prior_cls": cls_k,
                    "desc_kind": f"樹林下 {sym_ja} 土壇遺構候補",
                    "metrics": m,
                }
            )
        else:
            sub = elev_192[72:121, 72:121]
            dy, dx = np.unravel_index(int(np.argmax(sub)), sub.shape)
            yc_pk, xc_pk = 72 + int(dy), 72 + int(dx)
            el_pk = float(elev_192[yc_pk, xc_pk])
            if not (emin <= el_pk <= emax):
                continue
            n_oct0, min_drop0, _ = closed_8octant_prominence(elev_192, yc_pk, xc_pk)
            if n_oct0 < 8 or min_drop0 < 1.45:
                continue
            cell_m = 300.0 / 192.0
            la2 = round(la - (yc_pk - 96) * cell_m / 111320.0, 6)
            lo2 = round(lo + (xc_pk - 96) * cell_m / (111320.0 * math.cos(math.radians(la))), 6)
            ok_f2, p90_2 = pure_unbuilt_forest_ok(store, la2, lo2)
            if not ok_f2:
                continue
            _, elev2, wat2, tier2, cov2 = render_rrim_and_dem_grid(store, la2, lo2, span_m=300.0, strict_1m=True)
            if tier2 < 0.9 or cov2 < 0.92 or float(wat2[80:112, 80:112].mean()) > 0.015:
                continue
            n_oct, min_drop, mean_drop = closed_8octant_prominence(elev2, 96, 96)
            if n_oct < 8 or min_drop < 1.55:
                continue
            m = compute_patch_morphometrics(elev2, 300.0)
            if m["dog_dome_m"] < 2.50 or m["pad_slope_deg"] > 16.5 or m["scarp_p90_deg"] < 10.5:
                continue
            m["dem1a_cov"] = round(float(cov2), 3)
            m["elev_m"] = round(float(elev2[96, 96]), 2)
            m["min_oct_drop_m"] = round(min_drop, 2)
            m["mean_oct_drop_m"] = round(mean_drop, 2)
            m["forest_p90"] = round(float(p90_2), 1)
            noun = spec.get("earthwork_noun")
            if not noun:
                is_castle = (m["elev_m"] >= 145.0 and m["scarp_p90_deg"] >= 23.0) or m["dog_dome_m"] >= 6.8
                noun = "樹林下山城主郭・曲輪切岸候補" if is_castle else "樹林下未盗掘円墳・方墳マウンド候補"
            prior_cls = "castle_ruin" if ("山城" in noun or "グスク" in noun or "チャシ" in noun or "陣屋" in noun) else "burial_mound"
            verified.append(
                {
                    "lat": la2,
                    "lon": lo2,
                    "corridor_key": spec["corridor_key"],
                    "sub_tier": spec["sub_tier"],
                    "region_folder": rf,
                    "region_short": spec["region_short"],
                    "region_label": spec["region_label"],
                    "epoch": ep,
                    "epoch_label": f"{rf}:{ep} + 1m Bare-Earth LiDAR",
                    "hist_url_override": spec.get("hist_url_override"),
                    "prior_cls": prior_cls,
                    "desc_kind": noun,
                    "metrics": m,
                }
            )

    verified = vet_candidates_gsi_mvt_strict(verified)
    store._mem_rgb.clear()
    store._mem_dem.clear()
    return verified


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["west", "east"], required=True)
    args = ap.parse_args()

    t0 = time.time()
    specs = WEST_JAPAN_SPECS if args.part == "west" else EAST_NORTH_JAPAN_SPECS
    start_idx = 1 if args.part == "west" else 31
    out_json_name = "wave4a_west_japan_detections.json" if args.part == "west" else "wave4b_east_north_japan_detections.json"
    out_png_name = "qa_wave4a_west_japan.png" if args.part == "west" else "qa_wave4b_east_north_japan.png"

    device = select_accel_device()
    store = TileStore(TILE_CACHE)
    kj_index = json.loads((WORK_DIR / "kjmap_index.json").read_text())
    muni_map = load_gsi_muni_map()
    geo_cache: dict = {}

    with (COLAB_OUT / "multimodal_r8_models.pkl").open("rb") as f:
        r8_bundle = pickle.load(f)

    known_pts, veto_pts = load_exclusion_sets()
    for prev_f in ("wave3_japan_detections.json", "wave3b_symbols_detections.json", "wave4a_west_japan_detections.json"):
        pp = COLAB_OUT / prev_f
        if pp.exists() and prev_f != out_json_name:
            for c in json.loads(pp.read_text()).get("candidates", []):
                known_pts.append((float(c["lat"]), float(c["lon"])))

    scan_banks: dict[str, list[np.ndarray]] = {
        "shrine_torii": list(SYNTH_TMPLS["torii"]),
        "temple_manji": list(SYNTH_TMPLS["manji"]) + list(SYNTH_TMPLS["manji_mirror"]),
        "mine_quarry": list(SYNTH_TMPLS["mine"]),
    }
    med0 = r8_bundle["folds"][0].get("medoids", {})
    for cls_k in ("shrine_torii", "temple_manji", "mine_quarry"):
        arr = med0.get(cls_k)
        if arr is not None:
            for j in range(len(arr)):
                scan_banks[cls_k].append(arr[j])

    ckpt_file = WORK_DIR / f"wave4_{args.part}_ckpt.json"
    ckpt_map: dict[str, list[dict]] = json.loads(ckpt_file.read_text()) if ckpt_file.exists() else {}

    stage2_pool: list[dict] = []
    for spec in specs:
        ck = spec["corridor_key"]
        if ck in ckpt_map:
            stage2_pool.extend(ckpt_map[ck])
            print(f"  [{ck:24s}] cached={len(ckpt_map[ck]):2d}", flush=True)
            continue
        c_t0 = time.time()
        kept = scan_corridor(spec, store, kj_index, scan_banks, known_pts, veto_pts)
        stage2_pool.extend(kept)
        ckpt_map[ck] = sanitize(kept)
        ckpt_file.write_text(json.dumps(ckpt_map, ensure_ascii=False))
        print(f"  [{ck:24s}] verified={len(kept):2d} ({time.time() - c_t0:.1f}s)", flush=True)

    print(f"[Wave-4 {args.part}] Stage-2 verified pool={len(stage2_pool)} -> scoring with 5-Fold R8 on {device}...", flush=True)
    if not stage2_pool:
        return

    probs_9 = score_batch_with_r8(stage2_pool, store, kj_index, r8_bundle, device)
    scored_by_corridor: dict[str, list[dict]] = {}
    for cand, p9 in zip(stage2_pool, probs_9):
        prior_cls = cand.pop("prior_cls", "burial_mound")
        if prior_cls == "castle_yamajiro":
            prior_cls = "castle_ruin"
        elif prior_cls == "burial_kofun":
            prior_cls = "burial_mound"
        p_prior = float(p9[ALL_9_CLASSES.index(prior_cls)])
        p_any = float(max(p9[:6]))
        if prior_cls in ("shrine_torii", "temple_manji", "mine_quarry"):
            zn = cand["metrics"].get("zncc_peak", 0.52)
            r8_s = 0.55 * max(p_prior, 0.80 * p_any) + 0.45 * min(1.0, zn / 0.68)
            pred_cls = prior_cls
        else:
            p_kofun = float(p9[CLASS_TO_IDX["burial_mound"]])
            p_castle = float(p9[CLASS_TO_IDX["castle_ruin"]])
            r8_s = 0.62 * max(p_kofun, p_castle, 0.85 * p_any) + 0.38 * min(1.0, cand["metrics"]["dog_dome_m"] / 4.8)
            pred_cls = prior_cls if max(p_kofun, p_castle) < 0.55 else ("castle_ruin" if p_castle > p_kofun + 0.08 else "burial_mound")

        if r8_s < 0.42:
            continue
        cand["predicted_class"] = pred_cls
        cand["target_kind"] = CLASS_TO_KIND.get(pred_cls, "ruins")
        cand["score"] = round(float(r8_s), 4)
        cand["r8_probs"] = {ALL_9_CLASSES[j]: round(float(p9[j]), 4) for j in range(len(ALL_9_CLASSES))}
        scored_by_corridor.setdefault(cand["corridor_key"], []).append(cand)

    final_cands: list[dict] = []
    for ck in sorted(scored_by_corridor.keys()):
        c_list = scored_by_corridor[ck]
        c_list.sort(key=lambda x: -x["score"])
        final_cands.extend(spatial_nms(c_list, 300.0)[:2])

    final_cands.sort(key=lambda x: -x["score"])
    final_cands = spatial_nms(final_cands, 280.0)[:26]

    for off, c in enumerate(final_cands):
        code = f"W4-{start_idx + off:03d}"
        loc_ja = reverse_geocode_nationwide(c["lat"], c["lon"], muni_map, geo_cache)
        m = c["metrics"]
        c["code"] = code
        c["site_name"] = f"{loc_ja}・{c['desc_kind']}"
        c["qa_status"] = "PENDING_QA"
        extra_tag = f"ZNCC={m['zncc_peak']:.2f}" if "zncc_peak" in m else f"8octDrop={m.get('min_oct_drop_m', 0):.2f}m"
        c["bucket_note"] = (
            f"R8={c['score']:.2f} {extra_tag} · 1mLiDAR cov={m['dem1a_cov']:.2f} "
            f"dome={m['dog_dome_m']:.2f}m scarp={m['scarp_p90_deg']:.1f}° elev={m['elev_m']:.1f}m"
        )
        c.pop("desc_kind", None)

    out_json = COLAB_OUT / out_json_name
    out_json.write_text(
        json.dumps(
            sanitize(
                {
                    "schema": "palimpsest_wave4_all_japan_v1",
                    "part": args.part,
                    "count": len(final_cands),
                    "corridors_swept": len(specs),
                    "candidates": final_cands,
                }
            ),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
    )
    qa_png = COLAB_OUT / out_png_name
    render_qa_contact_sheet(
        store,
        final_cands,
        qa_png,
        f"Wave-4 ({args.part.upper()}) All-Japan Sweep ({len(final_cands)} R8 Candidates · 1m LiDAR + Meiji/Taishō)",
    )
    print(f"[Wave-4 {args.part}] Saved {len(final_cands)} candidates -> {out_json} & {qa_png} ({time.time() - t0:.1f}s)", flush=True)
    for c in final_cands:
        print(f"  {c['code']} [{c['sub_tier']:32s}] s={c['score']:.3f} {c['predicted_class']:15s} ({c['lat']:.5f}, {c['lon']:.5f}) {c['site_name']}")


if __name__ == "__main__":
    main()
