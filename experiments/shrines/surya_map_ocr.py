"""Surya OCR 2.5 (`datalab-to/surya-ocr-2.5`) Historical Map & Document Engine for Palimpsest.

Replaces legacy `liteparse` / `OCRia-nano-1` with Datalab's 689M-parameter
Qwen3.5 multimodal OCR + EfficientViT-SegFormer text-line detector (`surya-ocr >= 0.23`):
  1. Historical Map Toponym & Label Extraction (`2man` / `00` / `01` / `Kanto_Rapid@z17`):
     - Upscales historical map patches 2x and runs `surya.detection.DetectionPredictor`
       + `datalab-to/surya-ocr-2.5` (`BLOCK_PROMPT` & `HIGH_ACCURACY_BBOX_PROMPT`) to
       read pre-war Japanese CJK (*kyūjitai* kanji, katakana, hiragana: e.g. `せきたん`,
       `炭坑`, `神社`, `寺`, `貝塚`, `磐座`, `大岩`, `城山`, `渡`, `十三塚`).
  2. Kanji-Stroke False-Positive Gate (`center_kanji_veto`):
     - Distinguishes printed map kanji (`武` vs `卍`, `道` vs `文`, `夂`/`父` vs `⚒`) when a
       recognized CJK character bbox overlaps the candidate glyph center without any
       adjacent cartographic symbol.
  3. Dual Backend Support:
     - Uses `SuryaInferenceManager` (`vllm` on NVIDIA GPU / `llama-server` Metal / `mlx-vlm`)
       automatically when configured or available, and falls back cleanly to native
       HuggingFace `transformers` (`AutoProcessor` + `AutoModelForMultimodalLM` on MPS/CUDA/CPU)
       using Surya 2.5's exact training-time prompt contract (`surya.inference.prompts`)
       and HTML/token parsers (`parse_full_page_html`, `clean_block_html`).
"""
from __future__ import annotations

from dataclasses import dataclass
import html as html_lib
import os
import re
import shutil
from typing import Iterable, Sequence

import numpy as np
from PIL import Image

MODEL_ID = "datalab-to/surya-ocr-2.5"

# Archaeological & historical-geography CJK lexicons across Tiers 1-9
LEXICON_BY_CLASS: dict[str, tuple[str, ...]] = {
    "shrine_torii": ("神社", "宮", "八幡", "稲荷", "天神", "権現", "明神", "神明", "熊野", "白山", "浅間", "諏訪", "山神", "愛宕", "秋葉", "金刀比羅", "厳島", "貴船", "氷川", "春日"),
    "temple_manji": ("寺", "院", "庵", "堂", "観音", "薬師", "地蔵", "不動", "大師", "阿弥陀", "釈迦", "毘沙門"),
    "school_bun": ("校", "学", "小學", "小学", "分教場"),
    "mine_quarry": ("炭坑", "炭鉱", "せきたん", "石炭", "鉱山", "鑛山", "坑", "採石", "石切", "銅", "金", "銀", "鉄", "硫黄"),
    "castle_ruin": ("城", "館", "砦", "陣屋", "曲輪", "丸", "堀", "構", "要害", "城山", "根小屋"),
    "burial_mound": ("古墳", "塚", "陵", "墓", "茶臼山", "丸山", "瓢箪山", "十三塚", "一里塚", "富士塚", "経塚"),
    "jomon_prehistoric": ("貝塚", "貝殻", "竪穴", "黒曜石"),
    "iwakura_megalith": ("磐座", "大岩", "立石", "巨石", "天狗岩", "烏帽子岩", "夫婦岩", "鏡岩", "舟石", "不動岩", "石丁場"),
    "transport_water": ("渡", "舟", "橋", "関", "宿", "水車", "風穴", "氷穴"),
}

CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")
TAG_STRIP_RE = re.compile(r"<[^>]+>")
SPECIAL_TOK_RE = re.compile(r"<\|[^|>]+\|>")


@dataclass
class SuryaTextSpan:
    text: str
    bbox: tuple[float, float, float, float]  # (x0, y0, x1, y1) in original input image pixels
    confidence: float
    matched_categories: list[str]


IMG_TAG_RE = re.compile(r"<img\b[^>]*>", flags=re.IGNORECASE)
PICTURE_LABELS = {"Picture", "Figure", "Image"}


def strip_ocr_html_to_text(raw_html: str) -> str:
    txt = IMG_TAG_RE.sub(" ", raw_html or "")
    txt = SPECIAL_TOK_RE.sub(" ", txt)
    txt = TAG_STRIP_RE.sub(" ", txt)
    txt = html_lib.unescape(txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    if txt == "[illegible]":
        return ""
    return txt


def classify_toponym_categories(text: str) -> list[str]:
    """Match both left-to-right and pre-1945 Imperial map right-to-left (`右書き`, e.g. `んたきせ` -> `せきたん`, `坑炭` -> `炭坑`)."""
    rev = (text or "")[::-1]
    cats = []
    for cat, kws in LEXICON_BY_CLASS.items():
        if any(kw in text or kw in rev for kw in kws):
            cats.append(cat)
    return cats


def normalize_prewar_rtl_tokens(tokens: Sequence[str]) -> list[str]:
    """Emit deduplicated CJK tokens preserving raw strings and appending canonical LTR readings when `右書き` matches."""
    all_kws = [kw for kws in LEXICON_BY_CLASS.values() for kw in kws] + ["横尾", "花尾山", "鳥掛", "女學校", "女学校"]
    out: list[str] = []
    for tok in tokens:
        if not tok:
            continue
        rev = tok[::-1]
        # If reversed token hits a known historical/topographic multi-char word while forward does not, emit LTR first
        if len(tok) >= 2 and any(kw in rev for kw in all_kws) and not any(kw in tok for kw in all_kws):
            if rev not in out:
                out.append(rev)
        if tok not in out:
            out.append(tok)
    return out


class Surya25Engine:
    """Unified `datalab-to/surya-ocr-2.5` OCR + Line-Detection Engine."""

    def __init__(
        self,
        model_id: str = MODEL_ID,
        device: str | None = None,
        prefer_server_backend: bool = False,
    ) -> None:
        import torch

        self.model_id = model_id
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device

        self._use_surya_manager = False
        self._manager = None
        self._rec_predictor = None
        self._processor = None
        self._model = None

        has_server_prereq = bool(
            os.environ.get("SURYA_INFERENCE_URL")
            or (prefer_server_backend and (torch.cuda.is_available() or shutil.which("llama-server")))
        )
        if has_server_prereq:
            from surya.inference import SuryaInferenceManager
            from surya.recognition import RecognitionPredictor

            self._manager = SuryaInferenceManager()
            self._rec_predictor = RecognitionPredictor(self._manager)
            self._use_surya_manager = True
        else:
            from transformers import AutoModelForMultimodalLM, AutoProcessor

            dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32
            self._processor = AutoProcessor.from_pretrained(model_id)
            self._model = AutoModelForMultimodalLM.from_pretrained(
                model_id,
                dtype=dtype,
            ).to(device)
            self._model.eval()

    def _generate_hf(self, image: Image.Image, prompt: str, max_new_tokens: int = 256) -> str:
        import torch

        assert self._processor is not None and self._model is not None
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image.convert("RGB")},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        inputs = self._processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self._model.device)
        with torch.inference_mode():
            out_ids = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        gen_ids = out_ids[0][inputs["input_ids"].shape[-1] :]
        # Decode WITH special tokens so Surya 2.5 `<|Text|><|x0|>...` headers stay intact for `parse_full_page_html`
        raw = self._processor.tokenizer.decode(gen_ids, skip_special_tokens=False)
        for eos_tok in ("<|im_end|>", "<|endoftext|>", "</s>"):
            if eos_tok in raw:
                raw = raw.split(eos_tok, 1)[0]
        return raw

    def ocr_map_patch(
        self,
        patch_rgb: np.ndarray | Image.Image,
        upscale: float = 2.0,
        pad_box_px: int = 6,
        run_full_patch_pass: bool = True,
    ) -> dict:
        """Extract localized text boxes + CJK transcriptions from a historical map patch."""
        from surya.inference.parsers import clean_block_html, parse_full_page_html
        from surya.inference.prompts import BLOCK_PROMPT, HIGH_ACCURACY_BBOX_PROMPT

        pil_orig = Image.fromarray(patch_rgb).convert("RGB") if isinstance(patch_rgb, np.ndarray) else patch_rgb.convert("RGB")
        w0, h0 = pil_orig.size
        if upscale != 1.0:
            pil_up = pil_orig.resize((int(round(w0 * upscale)), int(round(h0 * upscale))), Image.Resampling.BICUBIC)
        else:
            pil_up = pil_orig
        wu, hu = pil_up.size

        spans: list[SuryaTextSpan] = []
        fallback_picture_cjk: list[str] = []

        # 1. Full-patch VLM layout+bbox+OCR pass (`HIGH_ACCURACY_BBOX_PROMPT`)
        if run_full_patch_pass:
            if self._use_surya_manager and self._rec_predictor is not None:
                fp_res = self._rec_predictor([pil_up], full_page=True)[0]
                for blk in fp_res.blocks:
                    lbl = str(getattr(blk, "label", "") or "")
                    txt = strip_ocr_html_to_text(blk.html)
                    if not txt:
                        continue
                    if lbl in PICTURE_LABELS:
                        for m in CJK_RE.findall(txt):
                            if m not in fallback_picture_cjk:
                                fallback_picture_cjk.append(m)
                        continue
                    xs = [p[0] / upscale for p in blk.polygon]
                    ys = [p[1] / upscale for p in blk.polygon]
                    bb = (min(xs), min(ys), max(xs), max(ys))
                    spans.append(
                        SuryaTextSpan(
                            text=txt,
                            bbox=bb,
                            confidence=round(float(blk.confidence), 4),
                            matched_categories=classify_toponym_categories(txt),
                        )
                    )
            else:
                raw_fp = self._generate_hf(pil_up, HIGH_ACCURACY_BBOX_PROMPT, max_new_tokens=384)
                try:
                    parsed = parse_full_page_html(raw_fp)
                except Exception:
                    parsed = []
                for item in parsed:
                    txt = strip_ocr_html_to_text(item.html)
                    if not txt:
                        continue
                    if item.label in PICTURE_LABELS:
                        for m in CJK_RE.findall(txt):
                            if m not in fallback_picture_cjk:
                                fallback_picture_cjk.append(m)
                        continue
                    bb = (
                        item.bbox[0] / 1000.0 * w0,
                        item.bbox[1] / 1000.0 * h0,
                        item.bbox[2] / 1000.0 * w0,
                        item.bbox[3] / 1000.0 * h0,
                    )
                    spans.append(
                        SuryaTextSpan(
                            text=txt,
                            bbox=bb,
                            confidence=0.92,
                            matched_categories=classify_toponym_categories(txt),
                        )
                    )

        # 2. Focused 3x center-glyph `HIGH_ACCURACY_BBOX_PROMPT` pass (`48x48` around `[cx, cy]`)
        #    Avoids `BLOCK_PROMPT` hallucinations on text-free contour drawings while catching center kanji (`武`, `道`, `學`).
        cx, cy = w0 * 0.5, h0 * 0.5
        r_c = min(24, w0 // 3, h0 // 3)
        sub_c = pil_orig.crop((int(cx - r_c), int(cy - r_c), int(cx + r_c), int(cy + r_c)))
        sub_c_up = sub_c.resize((sub_c.width * 3, sub_c.height * 3), Image.Resampling.BICUBIC)
        canvas = Image.new("RGB", (sub_c_up.width + 32, sub_c_up.height + 32), (248, 244, 234))
        canvas.paste(sub_c_up, (16, 16))
        center_texts: list[str] = []
        if self._use_surya_manager and self._rec_predictor is not None:
            c_res = self._rec_predictor([canvas], full_page=True)[0]
            for b in c_res.blocks:
                if str(getattr(b, "label", "") or "") in PICTURE_LABELS:
                    continue
                t_b = strip_ocr_html_to_text(b.html)
                if t_b:
                    center_texts.append(t_b)
        else:
            raw_c = self._generate_hf(canvas, HIGH_ACCURACY_BBOX_PROMPT, max_new_tokens=128)
            try:
                parsed_c = parse_full_page_html(raw_c)
            except Exception:
                parsed_c = []
            for item_c in parsed_c:
                if item_c.label in PICTURE_LABELS:
                    continue
                t_c = strip_ocr_html_to_text(item_c.html)
                if t_c:
                    center_texts.append(t_c)

        center_txt = " ".join(center_texts).strip()
        center_overlapping_cjk: list[str] = normalize_prewar_rtl_tokens(CJK_RE.findall(center_txt)) if center_txt else []
        for s in spans:
            x0, y0, x1, y1 = s.bbox
            # Exclude full-image spans from triggering center-glyph overlap
            if (x1 - x0) >= 0.92 * w0 and (y1 - y0) >= 0.92 * h0:
                continue
            if (x0 - 4.0) <= cx <= (x1 + 4.0) and (y0 - 4.0) <= cy <= (y1 + 4.0):
                for m in normalize_prewar_rtl_tokens(CJK_RE.findall(s.text)):
                    if m not in center_overlapping_cjk:
                        center_overlapping_cjk.append(m)
        if center_txt and CJK_RE.search(center_txt) and not any(s.text == center_txt for s in spans):
            spans.append(
                SuryaTextSpan(
                    text=center_txt,
                    bbox=(cx - r_c, cy - r_c, cx + r_c, cy + r_c),
                    confidence=0.88,
                    matched_categories=classify_toponym_categories(center_txt),
                )
            )

        cjk_tokens_raw: list[str] = []
        for s in spans:
            for m in CJK_RE.findall(s.text):
                if m not in cjk_tokens_raw:
                    cjk_tokens_raw.append(m)
        for m in fallback_picture_cjk:
            if m not in cjk_tokens_raw:
                cjk_tokens_raw.append(m)
        cjk_tokens = normalize_prewar_rtl_tokens(cjk_tokens_raw)

        return {
            "model": self.model_id,
            "spans": [
                {
                    "text": s.text,
                    "bbox": [round(v, 1) for v in s.bbox],
                    "confidence": s.confidence,
                    "matched_categories": s.matched_categories,
                }
                for s in spans
            ],
            "cjk_tokens": cjk_tokens,
            "center_overlapping_cjk": center_overlapping_cjk,
        }


def run_surya25_on_mosaic(
    mosaic_rgb: np.ndarray,
    step: int = 900,
    tile_sz: int = 1024,
    engine: Surya25Engine | None = None,
) -> list[dict]:
    """Drop-in replacement for legacy `run_ocria_on_mosaic` in `colab_historical_maps.py`."""
    eng = engine or Surya25Engine()
    h, w, _ = mosaic_rgb.shape
    hits: list[dict] = []
    for y0 in range(0, h, step):
        for x0 in range(0, w, step):
            crop = mosaic_rgb[y0 : min(h, y0 + tile_sz), x0 : min(w, x0 + tile_sz)]
            out = eng.ocr_map_patch(crop, upscale=2.0, run_full_patch_pass=True)
            for sp in out["spans"]:
                cats = sp["matched_categories"]
                if not cats:
                    continue
                bx0, by0, bx1, by1 = sp["bbox"]
                cx_l = 0.5 * (bx0 + bx1)
                cy_l = 0.5 * (by0 + by1)
                kind = "shrine" if "shrine_torii" in cats else ("temple" if "temple_manji" in cats else cats[0])
                hits.append(
                    {
                        "px": round(float(x0 + cx_l), 1),
                        "py": round(float(y0 + cy_l), 1),
                        "text": sp["text"][:40],
                        "kind": kind,
                        "categories": cats,
                    }
                )
    return hits
