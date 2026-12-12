"""
Anti-Overfitting English -> Tagalog / Taglish / Trilingual Car Review Translator
===============================================================================
Translates `car_reviews_10000_balanced.csv` on GPU using Meta NLLB-200
(`eng_Latn` -> `tgl_Latn`) with:
  1. Configurable `--style`:
       - `tagalog`    : 100% Natural Tagalog
       - `taglish`    : 100% Conversational Filipino / Taglish
       - `mixed`      : Stratified Natural Tagalog + Taglish (`--taglish-ratio`)
       - `trilingual` : Disjoint 1/3 Pure English + 1/3 Tagalog + 1/3 Taglish
                        (`--ratios`, zero cross-lingual pair leakage, exact 50/50
                        Positive/Negative balance inside every language)
  2. Anti-Overfitting Diversification:
       - Controlled top-p / temperature stochastic decoding breaks 1-to-1
         template collapse across repeated English sentences.
       - Automatic beam-search (`num_beams=4`) fallback on any row failing
         length, car-model entity, language-purity, or negation-cue checks.
  3. Zero-Shortcut Taglish Code-Switching:
       - Polarity-neutral Philippine automotive lexical borrowing + balanced
         sentence-level code-switching stratified identically across Positive
         and Negative classes so code-switching ratio cannot become a label shortcut.
  4. Resumable JSONL Checkpointing every 500 rows + `--pilot N` preview mode.

Example:
    python translate_10k_to_tagalog.py --pilot 200 --style trilingual \\
        --output checkpoints_tl_translation/pilot_200.csv

    python translate_10k_to_tagalog.py --input car_reviews_10000_balanced.csv \\
        --output car_reviews_10000_balanced_trilingual.csv --style trilingual
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# ---------------------------------------------------------------------------
# Constants: Tagalog markers, negation cues, and polarity-neutral Taglish maps
# ---------------------------------------------------------------------------

CAR_PLACEHOLDER = "XCARMODX"

TAGALOG_MARKERS = {
    "ang", "ng", "sa", "na", "mga", "ay", "ko", "ito", "pero", "at", "para",
    "may", "wala", "walang", "hindi", "di", "ni", "kaysa", "kahit", "dahil",
    "naman", "talaga", "sobra", "sobrang", "napaka", "aking", "kong", "nito",
    "nang", "pag", "mga", "isang", "mula", "hanggang", "mas", "din", "rin",
    "lang", "lamang", "kailangan", "bilang", "bawat", "lahat", "iyon", "ito",
    "sasakyan", "kotse", "biyahe", "pagmamaneho", "kalsada", "loob", "upuan",
    "presyo", "kalidad", "serbisyo", "pera", "buwan", "taon", "araw", "oras",
    "ngunit", "subalit", "kaso", "gayunpaman", "bagaman", "habang", "kapag",
}

EN_NEGATION_RE = re.compile(
    r"\b(not|no|never|neither|nothing|nowhere|hardly|without|cannot|zero|n't)\b",
    re.IGNORECASE,
)

TL_NEGATION_OR_CONTRAST_RE = re.compile(
    r"\b(hindi|di|wala|walang|huwag|wag|ni|kahit|pero|ngunit|subalit|kaso|"
    r"gayunpaman|halos|bihira|seryoso|imposible|kulang|malayo|kailanman|"
    r"walang-wala|seryosong|hindi-mapagkakatiwalaan|kawalan)\b",
    re.IGNORECASE,
)

# Polarity-neutral Tagalog -> everyday Philippine Taglish automotive terms.
# Strictly neutral nouns/aspects only (never touches sentiment adjectives or negations)
# so code-switching NEVER flips sentiment polarity.
TAGLISH_NEUTRAL_REPLACEMENTS: List[Tuple[str, str]] = [
    (r"\bekonomiya ng gasolina\b", "fuel economy"),
    (r"\bpagkonsumo ng gasolina\b", "fuel economy"),
    (r"\bkahusayan sa gasolina\b", "fuel efficiency"),
    (r"\bkalidad ng paggawa\b", "build quality"),
    (r"\bkalidad ng pagtatayo\b", "build quality"),
    (r"\bkalidad ng pagsakay\b", "ride quality"),
    (r"\bkalidad ng biyahe\b", "ride quality"),
    (r"\bingay ng kalsada\b", "road noise"),
    (r"\bingay sa kalsada\b", "road noise"),
    (r"\bingay ng hangin\b", "wind noise"),
    (r"\bingay ng gulong\b", "tire noise"),
    (r"\bespasyo sa kargamento\b", "cargo space"),
    (r"\bespasyo ng kargamento\b", "cargo space"),
    (r"\bespasyo ng baul\b", "trunk space"),
    (r"\bespasyo sa baul\b", "trunk space"),
    (r"\bespasyo sa binti\b", "legroom"),
    (r"\bespasyo ng binti\b", "legroom"),
    (r"\bsistema ng infotainment\b", "infotainment system"),
    (r"\bsistema ng audio\b", "audio system"),
    (r"\bhalaga ng muling pagbebenta\b", "resale value"),
    (r"\bpagpaparada sa lungsod\b", "city parking"),
    (r"\bpagmamaneho sa lungsod\b", "city driving"),
    (r"\bpagmamaneho sa highway\b", "highway driving"),
    (r"\bpagmamaneho sa haywey\b", "highway driving"),
    (r"\bpaglalakbay sa kalsada\b", "road trips"),
    (r"\bpagpapanatili\b", "maintenance"),
    (r"\bpagpipiloto\b", "steering"),
    (r"\bsuspensyon\b", "suspension"),
    (r"\bsuspensiyon\b", "suspension"),
    (r"\btransmisyon\b", "transmission"),
    (r"\bkabina\b", "cabin"),
    (r"\btablero\b", "dashboard"),
    (r"\bgarantiya\b", "warranty"),
    (r"\bdealer\b", "dealership"),
    (r"\btagapagbenta\b", "dealership"),
    (r"\bpaghawak\b", "handling"),
    (r"\bpagpapabilis\b", "acceleration"),
    (r"\bmga sensor\b", "sensors"),
    (r"\bteknolohiya\b", "tech"),
    (r"\bkaginhawaan\b", "comfort"),
    (r"\btrapiko\b", "traffic"),
    (r"\btrapik\b", "traffic"),
    (r"\bhaywey\b", "highway"),
    (r"\bbadyet\b", "budget"),
    (r"\binteryor\b", "interior"),
    (r"\beksteryor\b", "exterior"),
    (r"\bmga plastik\b", "plastics"),
    (r"\bplastik\b", "plastic"),
    (r"\bserbisyo\b", "service"),
    (r"\bprenong\b", "braking"),
    (r"\bpreno\b", "brakes"),
    (r"\bmga bulag na lugar\b", "blind spots"),
    (r"\bkontrol sa klima\b", "climate control"),
    (r"\bkontrol ng klima\b", "climate control"),
    (r"\bpagbabago ng lane\b", "lane changes"),
    (r"\btulong sa pagpapanatili ng lane\b", "lane-keeping assist"),
    (r"\bmalupit na kalsada\b", "rough roads"),
    (r"\bsirang kalsada\b", "rough roads"),
    (r"\bpang-araw-araw na pagmamaneho\b", "daily driving"),
    (r"\bpang-araw-araw na pag-commute\b", "daily commute"),
]

# Precompile replacement patterns
COMPILED_TAGLISH_REPLACEMENTS = [
    (re.compile(pat, re.IGNORECASE), repl) for pat, repl in TAGLISH_NEUTRAL_REPLACEMENTS
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def split_sentences(text: str) -> List[str]:
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    return sents if sents else [text.strip()]


def mask_car_model(text: str, car_model: str) -> Tuple[str, bool]:
    cm = str(car_model).strip()
    if not cm:
        return text, False
    pattern = re.compile(re.escape(cm), re.IGNORECASE)
    if not pattern.search(text):
        return text, False
    return pattern.sub(CAR_PLACEHOLDER, text), True


def restore_car_model(text: str, car_model: str) -> str:
    cm = str(car_model).strip()
    if not cm:
        return text
    # Handle slight spacing/case variations NMT might emit around placeholder
    out = re.sub(r"x\s*car\s*mod\s*x", cm, text, flags=re.IGNORECASE)
    out = out.replace(CAR_PLACEHOLDER, cm)
    return re.sub(r"\s{2,}", " ", out).strip()


def count_tagalog_markers(text: str) -> int:
    toks = re.findall(r"[a-zA-Z]+", text.lower())
    return sum(1 for t in toks if t in TAGALOG_MARKERS)


def tagalog_token_ratio(text: str) -> float:
    toks = re.findall(r"[a-zA-Z]+", text.lower())
    if not toks:
        return 0.0
    return sum(1 for t in toks if t in TAGALOG_MARKERS) / len(toks)


def check_translation_quality(
    en_text: str,
    tl_text: str,
    car_model: str,
    had_car_model: bool,
    review_style: str,
) -> Tuple[bool, str]:
    """Validate translated Tagalog text against length, entity, purity, and negation gates."""
    if not tl_text or len(tl_text.strip()) < 10:
        return False, "too_short"

    en_words = len(en_text.split())
    tl_words = len(tl_text.split())
    ratio = tl_words / max(en_words, 1)
    if ratio < 0.42 or ratio > 2.35:
        return False, f"length_ratio_{ratio:.2f}"

    if had_car_model and car_model.lower() not in tl_text.lower():
        return False, "missing_car_model"

    if CAR_PLACEHOLDER.lower() in tl_text.lower():
        return False, "unrestored_placeholder"

    # Must contain clear Tagalog function words
    tl_hits = count_tagalog_markers(tl_text)
    if tl_hits < 3:
        return False, f"low_tagalog_markers_{tl_hits}"

    # Reject near-verbatim untranslated English
    en_set = set(re.findall(r"[a-z]+", en_text.lower()))
    tl_set = set(re.findall(r"[a-z]+", tl_text.lower()))
    overlap = len(en_set & tl_set) / max(len(en_set), 1)
    if overlap > 0.65:
        return False, f"english_leak_{overlap:.2f}"

    # On negation styles, verify negation/contrast signal wasn't completely dropped
    if "negation" in str(review_style).lower() and EN_NEGATION_RE.search(en_text):
        if not TL_NEGATION_OR_CONTRAST_RE.search(tl_text):
            return False, "dropped_negation_cue"

    return True, "ok"


def apply_taglish_blending(
    en_sents: List[str],
    tl_sents: List[str],
    level: str,
    rng: random.Random,
) -> str:
    """
    Build natural, polarity-preserving Philippine Taglish from aligned EN & TL sentences.
      - Level 1 (Lexical Borrowing): swap stiff literal Tagalog automotive nouns to natural
        Philippine English automotive loanwords (e.g., fuel economy, steering, suspension,
        cabin, dealership, maintenance, road noise, handling, warranty).
      - Level 2 (Inter-Sentential Code-Switching): on multi-sentence reviews (>= 3 sentences),
        optionally keep 1 descriptive/non-final or middle sentence in English while keeping
        >= 2 sentences in Tagalog+loanwords (maintaining 50%-85% Tagalog prose).
    """
    level_cfg = {
        "light": {"lex_prob": 0.55, "sent_switch_prob": 0.20},
        "balanced": {"lex_prob": 0.80, "sent_switch_prob": 0.50},
        "heavy": {"lex_prob": 0.95, "sent_switch_prob": 0.72},
    }[level]

    blended_sents: List[str] = []
    n = min(len(en_sents), len(tl_sents))

    # Decide at most ONE sentence index to code-switch into English when n >= 3
    switch_idx: Optional[int] = None
    if n >= 3 and rng.random() < level_cfg["sent_switch_prob"]:
        # Prefer middle sentence(s) so opening & closing anchor the Filipino voice
        candidate_indices = list(range(1, n - 1)) if n >= 3 else [1]
        if rng.random() < 0.30:
            candidate_indices.append(n - 1)
        switch_idx = rng.choice(candidate_indices)

    for idx in range(n):
        if switch_idx is not None and idx == switch_idx:
            blended_sents.append(en_sents[idx].strip())
            continue

        s_tl = tl_sents[idx].strip()
        for pat, repl in COMPILED_TAGLISH_REPLACEMENTS:
            if pat.search(s_tl) and rng.random() < level_cfg["lex_prob"]:
                s_tl = pat.sub(repl, s_tl)
        blended_sents.append(s_tl)

    # Append any trailing translated sentences if lengths differed
    if len(tl_sents) > n:
        blended_sents.extend(s.strip() for s in tl_sents[n:])

    result = " ".join(s for s in blended_sents if s)

    # Safety check: guarantee every Taglish row still has clear Tagalog backbone
    if count_tagalog_markers(result) < 3:
        # Fall back to all-Tagalog + lexical borrowing (no full English sentence switch)
        fallback = []
        for s_tl in tl_sents:
            out = s_tl.strip()
            for pat, repl in COMPILED_TAGLISH_REPLACEMENTS:
                if pat.search(out):
                    out = pat.sub(repl, out)
            fallback.append(out)
        result = " ".join(fallback)

    return re.sub(r"\s{2,}", " ", result).strip()


def stratified_pilot_sample(df: pd.DataFrame, n_pilot: int, seed: int) -> pd.DataFrame:
    """Select a stratified pilot sample balanced across sentiment, source, and review_style."""
    rng = np.random.default_rng(seed)
    n_pilot = min(n_pilot, len(df))
    # Guarantee exact 50/50 sentiment balance in pilot
    half = n_pilot // 2
    parts = []
    for label_val, target_n in [(0, half), (1, n_pilot - half)]:
        sub = df[df["label"] == label_val].copy()
        groups = sub.groupby(["source", "review_style"], sort=True)
        # Largest-remainder allocation across strata
        raw = {k: len(g) * target_n / len(sub) for k, g in groups}
        alloc = {k: int(v) for k, v in raw.items()}
        rem = target_n - sum(alloc.values())
        for k, _ in sorted(raw.items(), key=lambda kv: kv[1] - int(kv[1]), reverse=True)[:rem]:
            alloc[k] += 1
        for k, g in groups:
            k_n = min(alloc[k], len(g))
            if k_n > 0:
                chosen = rng.choice(g.index.to_numpy(), size=k_n, replace=False)
                parts.append(df.loc[chosen])
    pilot = pd.concat(parts, axis=0).sort_index().reset_index(drop=True)
    return pilot


def assign_languages(
    df: pd.DataFrame,
    style: str,
    ratios_str: str,
    taglish_ratio: float,
    seed: int,
) -> List[str]:
    """
    Assign `english`, `tagalog`, or `taglish` per row with exact 50/50 sentiment balance
    inside EVERY language and uniform coverage across `(source, review_style)`.
    """
    n = len(df)
    if style == "tagalog":
        return ["tagalog"] * n
    if style == "taglish":
        return ["taglish"] * n

    rng = random.Random(seed)
    langs = [""] * n

    if style == "mixed":
        # Exact balanced split per label
        for label_val in [0, 1]:
            idxs = df.index[df["label"] == label_val].tolist()
            # Sort by (source, review_style) then shuffle within each stratum so strata stay uniform
            stratum_groups: Dict[Tuple[str, str], List[int]] = defaultdict(list)
            for idx in idxs:
                stratum_groups[(str(df.at[idx, "source"]), str(df.at[idx, "review_style"]))].append(idx)
            ordered: List[int] = []
            for k in sorted(stratum_groups.keys()):
                g = stratum_groups[k]
                rng.shuffle(g)
                ordered.extend(g)
            n_tl_sh = int(round(len(ordered) * taglish_ratio))
            # Interleave assignment evenly across ordered strata
            taglish_positions = set(
                int(round(i * len(ordered) / max(n_tl_sh, 1))) for i in range(n_tl_sh)
            )
            # Fill exact count
            assigned = 0
            for pos, idx in enumerate(ordered):
                if pos in taglish_positions and assigned < n_tl_sh:
                    langs[idx] = "taglish"
                    assigned += 1
                else:
                    langs[idx] = "tagalog"
            # Adjust if rounding left any shortfall
            if assigned < n_tl_sh:
                for idx in ordered:
                    if langs[idx] == "tagalog" and assigned < n_tl_sh:
                        langs[idx] = "taglish"
                        assigned += 1
        return langs

    # style == "trilingual"
    r_parts = [float(x.strip()) for x in ratios_str.split(",")]
    if len(r_parts) != 3 or any(r < 0 for r in r_parts) or sum(r_parts) <= 0:
        raise ValueError(f"--ratios must be 3 non-negative floats (en,tl,taglish), got {ratios_str}")
    r_sum = sum(r_parts)
    r_norm = [r / r_sum for r in r_parts]

    for label_val in [0, 1]:
        idxs = df.index[df["label"] == label_val].tolist()
        stratum_groups = defaultdict(list)
        for idx in idxs:
            stratum_groups[(str(df.at[idx, "source"]), str(df.at[idx, "review_style"]))].append(idx)
        ordered = []
        for k in sorted(stratum_groups.keys()):
            g = stratum_groups[k]
            rng.shuffle(g)
            ordered.extend(g)

        m = len(ordered)
        raw_counts = [m * r for r in r_norm]
        counts = [int(v) for v in raw_counts]
        rem = m - sum(counts)
        for i in sorted(range(3), key=lambda j: raw_counts[j] - counts[j], reverse=True)[:rem]:
            counts[i] += 1
        n_en, n_tl, n_tg = counts

        # Build interleaved pattern across all strata so every (source, review_style)
        # gets balanced english / tagalog / taglish proportions
        lang_names = ["english", "tagalog", "taglish"]
        targets = [n_en, n_tl, n_tg]
        emitted = [0, 0, 0]
        for step, idx in enumerate(ordered):
            # Pick language furthest behind its cumulative target proportion
            best_j = max(
                (j for j in range(3) if emitted[j] < targets[j]),
                key=lambda j: (targets[j] * (step + 1) / m) - emitted[j],
            )
            langs[idx] = lang_names[best_j]
            emitted[best_j] += 1

    return langs


class NLLBTranslator:
    """Batched GPU NLLB-200 translator with controlled diverse decoding + beam fallback."""

    def __init__(self, model_name: str, device: str, batch_size: int = 32):
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size

        print(f"Loading NLLB model `{model_name}` on `{device}`...")
        # Avoid background safetensors auto-conversion thread hanging after cached pytorch_model.bin load
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, src_lang="eng_Latn", local_files_only=True)
            local_only = True
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, src_lang="eng_Latn")
            local_only = False
        dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else (
            torch.float16 if device == "cuda" else torch.float32
        )
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name, dtype=dtype, local_files_only=local_only, use_safetensors=False
        ).to(device)
        self.model.eval()
        self.tgl_bos_id = self.tokenizer.convert_tokens_to_ids("tgl_Latn")
        self.eng_bos_id = self.tokenizer.convert_tokens_to_ids("eng_Latn")
        print(f"Loaded `{model_name}` | dtype={dtype} | local_only={local_only} | tgl_Latn_id={self.tgl_bos_id}")

    @torch.inference_mode()
    def translate_batch(
        self,
        texts: List[str],
        diverse: bool = True,
        temperature: float = 0.72,
        top_p: float = 0.90,
        repetition_penalty: float = 1.08,
        num_beams: int = 3,
        max_new_tokens: int = 160,
        src_lang: str = "eng_Latn",
        tgt_lang: str = "tgl_Latn",
        beam_pick_offsets: Optional[List[int]] = None,
    ) -> List[str]:
        if not texts:
            return []

        self.tokenizer.src_lang = src_lang
        bos_id = self.tgl_bos_id if tgt_lang == "tgl_Latn" else self.eng_bos_id

        outputs_all: List[str] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            enc = self.tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=160,
            ).to(self.device)

            if diverse:
                # Top-K Beam Diversity: generates 3 high-probability grammatical translations per input
                # and picks deterministically among beams 0..2 per row — eliminating sampling hallucinations
                # while still breaking 1-to-1 template collapse!
                n_ret = min(3, max(num_beams, 3))
                gen_ids = self.model.generate(
                    **enc,
                    forced_bos_token_id=bos_id,
                    max_length=None,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    num_beams=n_ret,
                    num_return_sequences=n_ret,
                    no_repeat_ngram_size=3,
                    repetition_penalty=1.05,
                    early_stopping=True,
                )
                decoded_all = [s.strip() for s in self.tokenizer.batch_decode(gen_ids, skip_special_tokens=True)]
                for bi in range(len(batch)):
                    cands = decoded_all[bi * n_ret : (bi + 1) * n_ret]
                    pick = (
                        beam_pick_offsets[start + bi] % n_ret
                        if beam_pick_offsets is not None
                        else ((start + bi) % n_ret)
                    )
                    outputs_all.append(cands[pick])
            else:
                gen_ids = self.model.generate(
                    **enc,
                    forced_bos_token_id=bos_id,
                    max_length=None,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    num_beams=max(num_beams, 4),
                    no_repeat_ngram_size=3,
                    repetition_penalty=1.05,
                    early_stopping=True,
                )
                decoded = self.tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
                outputs_all.extend(s.strip() for s in decoded)
        return outputs_all


def load_checkpoint(ckpt_path: Path) -> Dict[int, Dict[str, Any]]:
    done: Dict[int, Dict[str, Any]] = {}
    if ckpt_path.exists():
        with open(ckpt_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done[int(rec["row_idx"])] = rec
    return done


def append_checkpoint(ckpt_path: Path, records: List[Dict[str, Any]]) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    with open(ckpt_path, "a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Anti-Overfitting English -> Tagalog / Taglish / Trilingual Car Review Translator"
    )
    parser.add_argument("--input", default="car_reviews_10000_balanced.csv")
    parser.add_argument("--output", default="car_reviews_10000_balanced_trilingual.csv")
    parser.add_argument(
        "--style",
        choices=["tagalog", "taglish", "mixed", "trilingual"],
        default="trilingual",
    )
    parser.add_argument(
        "--ratios",
        default="0.3334,0.3333,0.3333",
        help="Comma-separated english,tagalog,taglish ratios for --style trilingual",
    )
    parser.add_argument(
        "--taglish-ratio",
        type=float,
        default=0.5,
        help="Fraction of Taglish rows when --style mixed",
    )
    parser.add_argument(
        "--taglish-level",
        choices=["light", "balanced", "heavy"],
        default="balanced",
    )
    parser.add_argument("--model", default="facebook/nllb-200-distilled-600M")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--pilot", type=int, default=0, help="If >0, run on stratified N-row pilot")
    parser.add_argument("--checkpoint-dir", default="checkpoints_tl_translation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--include-en-ref",
        action="store_true",
        help="Also store original review_text_en column",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore any existing checkpoint file and start fresh",
    )
    args = parser.parse_args()

    set_seed(args.seed)
    t0 = time.time()

    df = pd.read_csv(args.input)
    df["review_text"] = df["review_text"].astype(str).str.strip()
    if args.pilot > 0:
        df = stratified_pilot_sample(df, args.pilot, seed=args.seed)
        print(f"Pilot mode: sampled {len(df)} stratified rows.")

    languages = assign_languages(
        df,
        style=args.style,
        ratios_str=args.ratios,
        taglish_ratio=args.taglish_ratio,
        seed=args.seed,
    )
    df["language"] = languages

    print("\nAssigned Language x Sentiment Distribution:")
    print(pd.crosstab(df["language"], df["sentiment"], margins=True))

    # Checkpoint file path scoped to output basename
    out_stem = Path(args.output).stem
    ckpt_path = Path(args.checkpoint_dir) / f"{out_stem}_{args.style}_progress.jsonl"
    if args.no_resume and ckpt_path.exists():
        ckpt_path.unlink()
    completed = load_checkpoint(ckpt_path)
    if completed:
        print(f"Resuming from checkpoint `{ckpt_path}`: {len(completed)}/{len(df)} rows already done.")

    # Identify rows needing translation
    pending_indices = [i for i in range(len(df)) if i not in completed]
    needs_model = any(df.at[i, "language"] != "english" for i in pending_indices)

    translator: Optional[NLLBTranslator] = None
    if needs_model:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        translator = NLLBTranslator(args.model, device=device, batch_size=args.batch_size)

    seen_texts = set(rec["review_text"] for rec in completed.values())
    chunk_size = 500
    retry_counts = Counter()

    for chunk_start in tqdm(
        range(0, len(pending_indices), chunk_size),
        desc="Translating chunks",
        unit="chunk",
    ):
        chunk_idxs = pending_indices[chunk_start : chunk_start + chunk_size]
        chunk_records: List[Dict[str, Any]] = []

        # Separate English (verbatim), Tagalog (full-review), and Taglish (sentence-aligned)
        en_idxs: List[int] = []
        tl_idxs: List[int] = []
        tg_idxs: List[int] = []

        for idx in chunk_idxs:
            lang = df.at[idx, "language"]
            if lang == "english":
                en_idxs.append(idx)
            elif lang == "tagalog":
                tl_idxs.append(idx)
            else:
                tg_idxs.append(idx)

        # 1) Pure English rows: copy verbatim (0 pair leakage!)
        for idx in en_idxs:
            txt = df.at[idx, "review_text"]
            seen_texts.add(txt)
            chunk_records.append(
                {
                    "row_idx": idx,
                    "language": "english",
                    "review_text": txt,
                    "retried": False,
                    "reason": "verbatim_en",
                }
            )

        # 2) Tagalog rows: full-review masked diverse NMT + quality gate + beam fallback
        if tl_idxs and translator is not None:
            masked_inputs = []
            had_car_flags = []
            for idx in tl_idxs:
                m_txt, had_cm = mask_car_model(df.at[idx, "review_text"], df.at[idx, "car_model"])
                masked_inputs.append(m_txt)
                had_car_flags.append(had_cm)

            raw_tl = translator.translate_batch(
                masked_inputs, diverse=True, beam_pick_offsets=[idx % 3 for idx in tl_idxs]
            )

            # Quality check & collect retries
            retry_list: List[Tuple[int, int, str, bool, str]] = []
            tl_results: Dict[int, Tuple[str, bool, str]] = {}

            for local_i, idx in enumerate(tl_idxs):
                en_txt = df.at[idx, "review_text"]
                cm = str(df.at[idx, "car_model"])
                sty = str(df.at[idx, "review_style"])
                restored = restore_car_model(raw_tl[local_i], cm)
                ok, reason = check_translation_quality(en_txt, restored, cm, had_car_flags[local_i], sty)
                if not ok or restored in seen_texts:
                    retry_reason = reason if not ok else "duplicate"
                    retry_list.append((local_i, idx, masked_inputs[local_i], had_car_flags[local_i], retry_reason))
                else:
                    seen_texts.add(restored)
                    tl_results[idx] = (restored, False, "ok")

            if retry_list:
                retry_inputs = [r[2] for r in retry_list]
                beam_out = translator.translate_batch(retry_inputs, diverse=False, num_beams=4)
                for j, (local_i, idx, m_in, had_cm, retry_reason) in enumerate(retry_list):
                    retry_counts[retry_reason] += 1
                    cm = str(df.at[idx, "car_model"])
                    en_txt = df.at[idx, "review_text"]
                    sty = str(df.at[idx, "review_style"])
                    cand = restore_car_model(beam_out[j], cm)
                    # If beam output collided with an existing row, resample with slightly higher temperature
                    if cand in seen_texts:
                        alt = translator.translate_batch(
                            [m_in], diverse=True, temperature=0.88, top_p=0.94
                        )[0]
                        alt_cand = restore_car_model(alt, cm)
                        if alt_cand not in seen_texts:
                            cand = alt_cand
                    # Final entity safety restoration if NMT still dropped car_model
                    if had_cm and cm.lower() not in cand.lower():
                        cand = f"{cm}: {cand}"
                    seen_texts.add(cand)
                    tl_results[idx] = (cand, True, f"retry_{retry_reason}")

            for idx in tl_idxs:
                txt, retried, reason = tl_results[idx]
                chunk_records.append(
                    {
                        "row_idx": idx,
                        "language": "tagalog",
                        "review_text": txt,
                        "retried": retried,
                        "reason": reason,
                    }
                )

        # 3) Taglish rows: sentence-aligned NMT + polarity-neutral Taglish blending
        if tg_idxs and translator is not None:
            flat_masked_sents: List[str] = []
            row_sent_slices: List[Tuple[int, List[str], List[bool], int, int]] = []

            for idx in tg_idxs:
                en_txt = df.at[idx, "review_text"]
                cm = str(df.at[idx, "car_model"])
                en_sents = split_sentences(en_txt)
                start_s = len(flat_masked_sents)
                had_flags: List[bool] = []
                for s in en_sents:
                    ms, hcm = mask_car_model(s, cm)
                    flat_masked_sents.append(ms)
                    had_flags.append(hcm)
                end_s = len(flat_masked_sents)
                row_sent_slices.append((idx, en_sents, had_flags, start_s, end_s))

            flat_tl_sents = translator.translate_batch(
                flat_masked_sents, diverse=True, beam_pick_offsets=[(i + chunk_start) % 3 for i in range(len(flat_masked_sents))]
            )

            # Check each row's translated Tagalog backbone before blending
            tg_retry_rows: List[Tuple[int, List[str], str]] = []
            tg_results: Dict[int, Tuple[str, bool, str]] = {}

            for idx, en_sents, had_flags, start_s, end_s in row_sent_slices:
                cm = str(df.at[idx, "car_model"])
                en_txt = df.at[idx, "review_text"]
                sty = str(df.at[idx, "review_style"])
                tl_sents = [restore_car_model(s, cm) for s in flat_tl_sents[start_s:end_s]]
                joined_tl = " ".join(tl_sents)
                had_any_cm = any(had_flags)
                ok, reason = check_translation_quality(en_txt, joined_tl, cm, had_any_cm, sty)
                if not ok:
                    tg_retry_rows.append((idx, en_sents, reason))
                else:
                    row_rng = random.Random(args.seed * 100003 + idx)
                    blended = apply_taglish_blending(en_sents, tl_sents, args.taglish_level, row_rng)
                    if blended in seen_texts:
                        tg_retry_rows.append((idx, en_sents, "duplicate"))
                    else:
                        seen_texts.add(blended)
                        tg_results[idx] = (blended, False, "ok")

            if tg_retry_rows:
                # Re-translate flagged Taglish rows sentence-by-sentence with beam search
                retry_flat: List[str] = []
                retry_meta: List[Tuple[int, List[str], str, int, int]] = []
                for idx, en_sents, reason in tg_retry_rows:
                    retry_counts[f"tg_{reason}"] += 1
                    cm = str(df.at[idx, "car_model"])
                    st = len(retry_flat)
                    for s in en_sents:
                        ms, _ = mask_car_model(s, cm)
                        retry_flat.append(ms)
                    retry_meta.append((idx, en_sents, reason, st, len(retry_flat)))

                beam_flat = translator.translate_batch(retry_flat, diverse=False, num_beams=4)
                for idx, en_sents, reason, st, ed in retry_meta:
                    cm = str(df.at[idx, "car_model"])
                    tl_sents = [restore_car_model(s, cm) for s in beam_flat[st:ed]]
                    row_rng = random.Random(args.seed * 100003 + idx + 777)
                    blended = apply_taglish_blending(en_sents, tl_sents, args.taglish_level, row_rng)
                    if blended in seen_texts:
                        # Alternate Taglish level/seed to ensure uniqueness
                        alt_rng = random.Random(args.seed * 99991 + idx + 9999)
                        blended = apply_taglish_blending(en_sents, tl_sents, "heavy", alt_rng)
                    if cm.lower() in df.at[idx, "review_text"].lower() and cm.lower() not in blended.lower():
                        blended = f"{cm}: {blended}"
                    seen_texts.add(blended)
                    tg_results[idx] = (blended, True, f"retry_{reason}")

            for idx in tg_idxs:
                txt, retried, reason = tg_results[idx]
                chunk_records.append(
                    {
                        "row_idx": idx,
                        "language": "taglish",
                        "review_text": txt,
                        "retried": retried,
                        "reason": reason,
                    }
                )

        # Persist chunk immediately to JSONL checkpoint
        chunk_records.sort(key=lambda r: r["row_idx"])
        append_checkpoint(ckpt_path, chunk_records)
        for rec in chunk_records:
            completed[rec["row_idx"]] = rec

    # Assemble final DataFrame preserving exact row order
    assert len(completed) == len(df), f"Incomplete translation: {len(completed)}/{len(df)}"
    out_df = df.copy()
    if args.include_en_ref:
        out_df["review_text_en"] = out_df["review_text"]

    out_df["review_text"] = [completed[i]["review_text"] for i in range(len(df))]
    out_df["language"] = [completed[i]["language"] for i in range(len(df))]

    # Order columns cleanly
    base_cols = [
        "review_text", "sentiment", "label", "language", "review_style",
        "car_model", "year", "body_type", "fuel_type", "price_range", "source",
    ]
    if args.include_en_ref:
        base_cols.append("review_text_en")
    out_df = out_df[base_cols]

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.output, index=False, quoting=csv.QUOTE_MINIMAL)

    elapsed = time.time() - t0
    print(f"\nSaved {len(out_df):,} rows -> `{args.output}` in {elapsed:.1f}s")
    print(f"Unique review_text: {out_df['review_text'].nunique():,} / {len(out_df):,}")
    if retry_counts:
        print("Retry breakdown:", dict(retry_counts))


if __name__ == "__main__":
    main()
