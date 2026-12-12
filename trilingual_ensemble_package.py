"""
Offline Model Packaging & Instant Inference Module for
`newest_carsentimental_taglish.ipynb` (All 11 Models + 4 Ensembles)
===================================================================
Allows loading the fully trained Trilingual Car Review Sentiment Analysis
ensemble (`Model 0` Rule-Based + `Models 1–9` Rule-Guided Scratch Architectures +
`Model 10` Two-Stage `xlm-roberta-base` + Soft-Voting / Majority / GB Meta
Ensembles) directly from disk in seconds — with ZERO re-training and ZERO
internet access required at inference time!

Quick Usage (after kernel restart — no training cells needed):
    from trilingual_ensemble_package import PackagedTrilingualCarSentimentAnalyzer

    analyzer = PackagedTrilingualCarSentimentAnalyzer.load("packaged_newest_trilingual")
    res = analyzer.predict("Sobrang sulit ng Toyota Vios, walang problema sa araw-araw!")
    print(res["ensemble_weighted_label"], res["ensemble_weighted_prob_pos"], res["matched_phrases"])
"""

from __future__ import annotations

import json
import math
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

# ==============================================================================
# Shared Constants & Preprocessing (Exact Parity with newest_carsentimental_taglish.ipynb)
# ==============================================================================
PAD_IDX = 0
UNK_IDX = 1
MAX_LEN = 80
EMBED_DIM = 128
HIDDEN_DIM = 128
TOKEN_RULE_DIM = 4
REVIEW_RULE_DIM = 11
RULE_PROJ_DIM = 16
NEUTRAL_THRESHOLD = 0.50

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
HTML_RE = re.compile(r"<[^>]+>")
ELONG_RE = re.compile(r"(.)\1{2,}")
TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")

CURATED_TYPO_MAP = {
    "reccomend": "recommend", "recomend": "recommend", "rekomend": "recommend",
    "comfartable": "comfortable", "komportablee": "komportable", "reliabel": "reliable",
    "dissapointed": "disappointed", "disapointed": "disappointed", "disapointing": "disappointing",
    "maintenence": "maintenance", "milage": "mileage", "steerng": "steering",
    "suspention": "suspension", "exellent": "excellent", "terible": "terrible",
    "hnd": "hindi", "hndi": "hindi", "dko": "hindi ko", "wla": "wala", "wlang": "walang",
    "sbrang": "sobrang", "sulittt": "sulit", "panget": "pangit",
}

NEGATION_CUES = {
    "not", "no", "never", "neither", "nothing", "nowhere", "cannot", "hardly", "without", "zero",
    "isn't", "aren't", "don't", "didn't", "won't", "haven't", "hasn't", "doesn't", "wouldn't", "couldn't",
    "hindi", "di", "'di", "wala", "walang", "huwag", "wag", "ni", "kailanman",
}

CONTRAST_WORDS = {
    "but", "yet", "however", "although", "though", "despite", "whereas", "while",
    "pero", "kaso", "ngunit", "subalit", "kahit", "bagaman", "gayunpaman",
}

ORDERED_MODEL_KEYS = [
    "model_0_rule_based",
    "model_1_perceptron",
    "model_2_mlp",
    "model_3_resnet_1d_cnn",
    "model_4_basic_rnn",
    "model_5_lstm",
    "model_6_gru",
    "model_7_bilstm",
    "model_8_stacked_lstm",
    "model_9_attention_bilstm",
    "model_10_xlmr_transfer",
    "model_11_xlnet_base",
    "model_12_xlnet_tagalog",
]

MODEL_DISPLAY_NAMES = {
    "model_0_rule_based": "0. Rule-Based Baseline",
    "model_1_perceptron": "1. Single-Layer Perceptron",
    "model_2_mlp": "2. MLP (ReLU+BN+Drop)",
    "model_3_resnet_1d_cnn": "3. 1D CNN + ResNet Skip",
    "model_4_basic_rnn": "4. Basic RNN (tanh)",
    "model_5_lstm": "5. LSTM",
    "model_6_gru": "6. GRU",
    "model_7_bilstm": "7. Bidirectional LSTM",
    "model_8_stacked_lstm": "8. Stacked LSTM",
    "model_9_attention_bilstm": "9. Attention BiLSTM",
    "model_10_xlmr_transfer": "10. XLM-R Transfer (2-Stage)",
    "model_11_xlnet_base": "11. XLNet-Base (English Baseline)",
    "model_12_xlnet_tagalog": "12. XLNet-Tagalog (scaredmeow)",
}

TRANSFORMER_MODEL_SPECS: Dict[str, Dict[str, str]] = {
    "model_10_xlmr_transfer": {
        "hf_name": "xlm-roberta-base",
        "tokenizer_dir": "xlmr_tokenizer",
        "config_dir": "xlmr_config",
    },
    "model_11_xlnet_base": {
        "hf_name": "xlnet/xlnet-base-cased",
        "tokenizer_dir": "xlnet_base_tokenizer",
        "config_dir": "xlnet_base_config",
    },
    "model_12_xlnet_tagalog": {
        "hf_name": "scaredmeow/xlnet-tagalog-base",
        "tokenizer_dir": "xlnet_tagalog_tokenizer",
        "config_dir": "xlnet_tagalog_config",
    },
}


def clean_online_text(text: str) -> str:
    t = str(text).strip()
    t = URL_RE.sub(" ", t)
    t = HTML_RE.sub(" ", t)
    t = t.replace("\u2019", "'").replace("\u2018", "'").replace("\u2014", " - ").replace("\u2013", " - ")
    t = re.sub(r"[^a-zA-Z0-9'\-\s]", " ", t)
    return re.sub(r"\s{2,}", " ", t).strip().lower()


def spell_normalize_token(tok: str) -> str:
    norm = ELONG_RE.sub(r"\1", tok)
    return CURATED_TYPO_MAP.get(norm, norm)


def preprocess_and_tokenize(text: str) -> List[str]:
    cleaned = clean_online_text(text)
    return [spell_normalize_token(t) for t in TOKEN_RE.findall(cleaned)]


def compile_phrases(key_phrases: Dict[str, float]) -> List[Tuple[str, float, re.Pattern]]:
    return [
        (phrase, weight, re.compile(r"\b" + re.escape(phrase) + r"\b", re.IGNORECASE))
        for phrase, weight in sorted(key_phrases.items(), key=lambda kv: len(kv[0]), reverse=True)
    ]


def extract_rule_and_sentiment_features(
    text: str,
    lexicon: Dict[str, float],
    compiled_phrases: List[Tuple[str, float, re.Pattern]],
    tokens: Optional[List[str]] = None,
) -> Dict[str, Any]:
    cleaned = clean_online_text(text)
    if tokens is None:
        tokens = preprocess_and_tokenize(text)

    matched_phrases: List[Tuple[str, float]] = []
    phrase_token_scores: Dict[str, float] = {}
    pos_phrase_hits, neg_phrase_hits = 0, 0
    pos_phrase_sum, neg_phrase_sum = 0.0, 0.0

    for phrase, w, pat in compiled_phrases:
        if pat.search(cleaned):
            matched_phrases.append((phrase, float(w)))
            if w > 0:
                pos_phrase_hits += 1
                pos_phrase_sum += w
            else:
                neg_phrase_hits += 1
                neg_phrase_sum += w
            for pt in TOKEN_RE.findall(phrase):
                if pt not in phrase_token_scores or abs(w) > abs(phrase_token_scores[pt]):
                    phrase_token_scores[pt] = float(w)

    matched_words: Dict[str, float] = {}
    pos_word_sum, neg_word_sum = 0.0, 0.0
    neg_cnt, contrast_cnt = 0, 0
    token_rules: List[List[float]] = []

    for tok in tokens[:MAX_LEN]:
        w_lex = float(lexicon.get(tok, 0.0))
        if w_lex > 0:
            pos_word_sum += w_lex
            matched_words[tok] = w_lex
        elif w_lex < 0:
            neg_word_sum += w_lex
            matched_words[tok] = w_lex

        is_neg = 1.0 if tok in NEGATION_CUES else 0.0
        is_con = 1.0 if tok in CONTRAST_WORDS else 0.0
        neg_cnt += int(is_neg)
        contrast_cnt += int(is_con)

        w_phr = float(phrase_token_scores.get(tok, 0.0))
        token_rules.append([math.tanh(w_lex / 3.0), math.tanh(w_phr / 3.0), is_neg, is_con])

    pos_total = pos_word_sum + pos_phrase_sum
    neg_total = neg_word_sum + neg_phrase_sum
    net_total = pos_total + neg_total

    if net_total < -NEUTRAL_THRESHOLD:
        sent_type, type_onehot = "Negative", [1.0, 0.0, 0.0]
    elif net_total > NEUTRAL_THRESHOLD:
        sent_type, type_onehot = "Positive", [0.0, 0.0, 1.0]
    else:
        sent_type, type_onehot = "Neutral", [0.0, 1.0, 0.0]

    rule_based_5d = [
        min(neg_cnt, 5) / 5.0,
        min(contrast_cnt, 5) / 5.0,
        1.0 if neg_cnt > 0 else 0.0,
        min(pos_phrase_hits, 5) / 5.0,
        min(neg_phrase_hits, 5) / 5.0,
    ]
    sentiment_type_6d = type_onehot + [
        math.tanh(pos_total / 3.0),
        math.tanh(neg_total / 3.0),
        math.tanh(net_total / 3.0),
    ]
    return {
        "tokens": tokens[:MAX_LEN],
        "token_rules": token_rules,
        "review_rule_vec": rule_based_5d + sentiment_type_6d,
        "sentiment_type": sent_type,
        "net_score": round(net_total, 3),
        "matched_phrases": matched_phrases,
        "matched_words": matched_words,
        "neg_cnt": neg_cnt,
        "contrast_cnt": contrast_cnt,
    }


# ==============================================================================
# PyTorch Model Definitions (Exact State-Dict Parity with newest_carsentimental_taglish.ipynb)
# ==============================================================================
def masked_mean_pool(seq_out: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    mask = (input_ids != PAD_IDX).unsqueeze(-1).float()
    return (seq_out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)


def masked_max_pool(seq_out: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    mask = (input_ids == PAD_IDX).unsqueeze(-1)
    return seq_out.masked_fill(mask, -1e4).max(dim=1).values


class GatedRuleFusion(nn.Module):
    def __init__(self, in_dim: int = REVIEW_RULE_DIM, out_dim: int = RULE_PROJ_DIM, modality_drop_p: float = 0.50):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.Dropout(0.45),
        )
        self.gate = nn.Parameter(torch.tensor(0.10))
        self.modality_drop_p = modality_drop_p

    def forward(self, review_rules: torch.Tensor) -> torch.Tensor:
        h = self.net(review_rules) * self.gate
        if self.training and self.modality_drop_p > 0.0:
            keep = (torch.rand(h.size(0), 1, device=h.device) >= self.modality_drop_p).float()
            h = h * keep / (1.0 - self.modality_drop_p)
        return h


def scale_and_drop_token_rules(token_rules: torch.Tensor, is_training: bool, drop_p: float = 0.50, scale: float = 0.25) -> torch.Tensor:
    tr = token_rules * scale
    if is_training and drop_p > 0.0:
        keep = (torch.rand(tr.size(0), 1, 1, device=tr.device) >= drop_p).float()
        tr = tr * keep / (1.0 - drop_p)
    return tr


class StandaloneRuleBasedClassifier(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = 64, hidden_dim: int = 64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.bn = nn.BatchNorm1d(embed_dim + REVIEW_RULE_DIM)
        self.fc1 = nn.Linear(embed_dim + REVIEW_RULE_DIM, hidden_dim)
        self.drop = nn.Dropout(0.35)
        self.fc_out = nn.Linear(hidden_dim, 2)

    def forward(self, input_ids, lengths, token_rules, review_rules):
        w_signed = token_rules[:, :, 0:1] + token_rules[:, :, 1:2]
        emb = self.embedding(input_ids).detach()
        weighted = (emb * w_signed).sum(dim=1) / (w_signed.abs().sum(dim=1) + 1.0)
        x = torch.cat([weighted, review_rules], dim=-1)
        x = self.drop(F.relu(self.fc1(self.bn(x))))
        return self.fc_out(x)


class RuleGuidedPerceptron(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = EMBED_DIM):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.emb_drop = nn.Dropout(0.35)
        self.rule_fusion = GatedRuleFusion()
        self.fc_out = nn.Linear(embed_dim + TOKEN_RULE_DIM + RULE_PROJ_DIM, 2)

    def forward(self, input_ids, lengths, token_rules, review_rules):
        tr_s = scale_and_drop_token_rules(token_rules, self.training)
        x = torch.cat([self.emb_drop(self.embedding(input_ids)), tr_s], dim=-1)
        pooled = masked_mean_pool(x, input_ids)
        return self.fc_out(torch.cat([pooled, self.rule_fusion(review_rules)], dim=-1))


class RuleGuidedMLP(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = EMBED_DIM):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.emb_drop = nn.Dropout(0.35)
        self.rule_fusion = GatedRuleFusion()
        in_dim = (embed_dim + TOKEN_RULE_DIM) * 2 + RULE_PROJ_DIM
        self.fc1 = nn.Linear(in_dim, 128)
        self.bn1 = nn.BatchNorm1d(128)
        self.drop1 = nn.Dropout(0.45)
        self.fc2 = nn.Linear(128, 64)
        self.bn2 = nn.BatchNorm1d(64)
        self.drop2 = nn.Dropout(0.35)
        self.fc_out = nn.Linear(64, 2)

    def forward(self, input_ids, lengths, token_rules, review_rules):
        tr_s = scale_and_drop_token_rules(token_rules, self.training)
        x = torch.cat([self.emb_drop(self.embedding(input_ids)), tr_s], dim=-1)
        h = torch.cat([masked_mean_pool(x, input_ids), masked_max_pool(x, input_ids), self.rule_fusion(review_rules)], dim=-1)
        h = self.drop1(F.relu(self.bn1(self.fc1(h))))
        h = self.drop2(F.relu(self.bn2(self.fc2(h))))
        return self.fc_out(h)


class RuleGuidedResNet1DCNN(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = EMBED_DIM, channels: int = 128):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.emb_drop = nn.Dropout(0.35)
        self.rule_fusion = GatedRuleFusion()
        in_ch = embed_dim + TOKEN_RULE_DIM
        self.conv_stem = nn.Conv1d(in_ch, channels, kernel_size=3, stride=1, padding=1)
        self.bn_stem = nn.BatchNorm1d(channels)
        self.conv_res1 = nn.Conv1d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.bn_res1 = nn.BatchNorm1d(channels)
        self.conv_res2 = nn.Conv1d(channels, channels, kernel_size=5, stride=1, padding=2)
        self.bn_res2 = nn.BatchNorm1d(channels)
        self.act = nn.LeakyReLU(negative_slope=0.1)
        self.pool_drop = nn.Dropout(0.45)
        self.bn_fuse = nn.BatchNorm1d(channels * 2 + RULE_PROJ_DIM)
        self.fc_out = nn.Linear(channels * 2 + RULE_PROJ_DIM, 2)

    def forward(self, input_ids, lengths, token_rules, review_rules):
        tr_s = scale_and_drop_token_rules(token_rules, self.training)
        x = torch.cat([self.emb_drop(self.embedding(input_ids)), tr_s], dim=-1).transpose(1, 2)
        h = self.act(self.bn_stem(self.conv_stem(x)))
        residual = h
        r = self.act(self.bn_res1(self.conv_res1(h)))
        r = self.bn_res2(self.conv_res2(r))
        h_seq = self.act(r + residual).transpose(1, 2)
        fused = torch.cat([masked_max_pool(h_seq, input_ids), masked_mean_pool(h_seq, input_ids), self.rule_fusion(review_rules)], dim=-1)
        return self.fc_out(self.pool_drop(self.act(self.bn_fuse(fused))))


class RuleGuidedBasicRNN(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = EMBED_DIM, hidden_dim: int = HIDDEN_DIM):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.emb_drop = nn.Dropout(0.35)
        self.rule_fusion = GatedRuleFusion()
        self.rnn = nn.RNN(embed_dim + TOKEN_RULE_DIM, hidden_dim, nonlinearity="tanh", batch_first=True)
        self.bn = nn.BatchNorm1d(hidden_dim + RULE_PROJ_DIM)
        self.drop = nn.Dropout(0.45)
        self.fc_out = nn.Linear(hidden_dim + RULE_PROJ_DIM, 2)

    def forward(self, input_ids, lengths, token_rules, review_rules):
        tr_s = scale_and_drop_token_rules(token_rules, self.training)
        x = torch.cat([self.emb_drop(self.embedding(input_ids)), tr_s], dim=-1)
        out, _ = self.rnn(x)
        idx = (lengths - 1).clamp(min=0).view(-1, 1, 1).expand(-1, 1, out.size(-1))
        last_h = out.gather(1, idx).squeeze(1)
        fused = self.drop(torch.tanh(self.bn(torch.cat([last_h, self.rule_fusion(review_rules)], dim=-1))))
        return self.fc_out(fused)


class RuleGuidedLSTM(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = EMBED_DIM, hidden_dim: int = HIDDEN_DIM, dropout: float = 0.45):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.emb_drop = nn.Dropout(0.35)
        self.lstm = nn.LSTM(embed_dim + TOKEN_RULE_DIM, hidden_dim, batch_first=True)
        self.bn = nn.BatchNorm1d(hidden_dim + RULE_PROJ_DIM)
        self.rule_fusion = GatedRuleFusion()
        self.drop = nn.Dropout(dropout)
        self.fc_out = nn.Linear(hidden_dim + RULE_PROJ_DIM, 2)

    def forward(self, input_ids, lengths, token_rules, review_rules):
        tr_s = scale_and_drop_token_rules(token_rules, self.training)
        x = torch.cat([self.emb_drop(self.embedding(input_ids)), tr_s], dim=-1)
        out, _ = self.lstm(x)
        pooled = masked_mean_pool(out, input_ids)
        fused = self.drop(F.relu(self.bn(torch.cat([pooled, self.rule_fusion(review_rules)], dim=-1))))
        return self.fc_out(fused)


class RuleGuidedGRU(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = EMBED_DIM, hidden_dim: int = HIDDEN_DIM):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.emb_drop = nn.Dropout(0.35)
        self.rule_fusion = GatedRuleFusion()
        self.gru = nn.GRU(embed_dim + TOKEN_RULE_DIM, hidden_dim, batch_first=True)
        self.bn = nn.BatchNorm1d(hidden_dim + RULE_PROJ_DIM)
        self.drop = nn.Dropout(0.45)
        self.fc_out = nn.Linear(hidden_dim + RULE_PROJ_DIM, 2)

    def forward(self, input_ids, lengths, token_rules, review_rules):
        tr_s = scale_and_drop_token_rules(token_rules, self.training)
        x = torch.cat([self.emb_drop(self.embedding(input_ids)), tr_s], dim=-1)
        out, _ = self.gru(x)
        pooled = masked_mean_pool(out, input_ids)
        fused = self.drop(F.relu(self.bn(torch.cat([pooled, self.rule_fusion(review_rules)], dim=-1))))
        return self.fc_out(fused)


class RuleGuidedBiLSTM(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = EMBED_DIM, hidden_dim: int = 96):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.emb_drop = nn.Dropout(0.35)
        self.rule_fusion = GatedRuleFusion()
        self.bilstm = nn.LSTM(embed_dim + TOKEN_RULE_DIM, hidden_dim, batch_first=True, bidirectional=True)
        self.bn = nn.BatchNorm1d(hidden_dim * 2 + RULE_PROJ_DIM)
        self.drop = nn.Dropout(0.45)
        self.fc_out = nn.Linear(hidden_dim * 2 + RULE_PROJ_DIM, 2)

    def forward(self, input_ids, lengths, token_rules, review_rules):
        tr_s = scale_and_drop_token_rules(token_rules, self.training)
        x = torch.cat([self.emb_drop(self.embedding(input_ids)), tr_s], dim=-1)
        out, _ = self.bilstm(x)
        pooled = masked_mean_pool(out, input_ids)
        fused = self.drop(F.relu(self.bn(torch.cat([pooled, self.rule_fusion(review_rules)], dim=-1))))
        return self.fc_out(fused)


class RuleGuidedStackedLSTM(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = EMBED_DIM, hidden_dim: int = 96):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.emb_drop = nn.Dropout(0.35)
        self.rule_fusion = GatedRuleFusion()
        self.stacked_lstm = nn.LSTM(embed_dim + TOKEN_RULE_DIM, hidden_dim, num_layers=2, batch_first=True, dropout=0.35)
        self.bn = nn.BatchNorm1d(hidden_dim + RULE_PROJ_DIM)
        self.drop = nn.Dropout(0.45)
        self.fc_out = nn.Linear(hidden_dim + RULE_PROJ_DIM, 2)

    def forward(self, input_ids, lengths, token_rules, review_rules):
        tr_s = scale_and_drop_token_rules(token_rules, self.training)
        x = torch.cat([self.emb_drop(self.embedding(input_ids)), tr_s], dim=-1)
        out, _ = self.stacked_lstm(x)
        pooled = masked_mean_pool(out, input_ids)
        fused = self.drop(F.relu(self.bn(torch.cat([pooled, self.rule_fusion(review_rules)], dim=-1))))
        return self.fc_out(fused)


class RuleGuidedAttentionBiLSTM(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int = EMBED_DIM, hidden_dim: int = 96, attn_dim: int = 96):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_IDX)
        self.emb_drop = nn.Dropout(0.35)
        self.rule_fusion = GatedRuleFusion()
        self.bilstm = nn.LSTM(embed_dim + TOKEN_RULE_DIM, hidden_dim, batch_first=True, bidirectional=True)
        self.attn_proj = nn.Linear(hidden_dim * 2, attn_dim)
        self.attn_vec = nn.Linear(attn_dim, 1, bias=False)
        self.bn = nn.BatchNorm1d(hidden_dim * 2 + RULE_PROJ_DIM)
        self.drop = nn.Dropout(0.45)
        self.fc_out = nn.Linear(hidden_dim * 2 + RULE_PROJ_DIM, 2)

    def forward(self, input_ids, lengths, token_rules, review_rules, return_attention: bool = False):
        tr_s = scale_and_drop_token_rules(token_rules, self.training)
        x = torch.cat([self.emb_drop(self.embedding(input_ids)), tr_s], dim=-1)
        h, _ = self.bilstm(x)
        scores = self.attn_vec(torch.tanh(self.attn_proj(h))).squeeze(-1).masked_fill(input_ids == PAD_IDX, -1e9)
        alpha = torch.softmax(scores, dim=-1)
        context = torch.bmm(alpha.unsqueeze(1), h).squeeze(1)
        fused = self.drop(F.relu(self.bn(torch.cat([context, self.rule_fusion(review_rules)], dim=-1))))
        logits = self.fc_out(fused)
        return (logits, alpha) if return_attention else logits


SCRATCH_CLASS_MAP = {
    "model_0_rule_based": StandaloneRuleBasedClassifier,
    "model_1_perceptron": RuleGuidedPerceptron,
    "model_2_mlp": RuleGuidedMLP,
    "model_3_resnet_1d_cnn": RuleGuidedResNet1DCNN,
    "model_4_basic_rnn": RuleGuidedBasicRNN,
    "model_5_lstm": RuleGuidedLSTM,
    "model_6_gru": RuleGuidedGRU,
    "model_7_bilstm": RuleGuidedBiLSTM,
    "model_8_stacked_lstm": RuleGuidedStackedLSTM,
    "model_9_attention_bilstm": RuleGuidedAttentionBiLSTM,
}


# ==============================================================================
# Packager & Offline Loader / Predictor
# ==============================================================================
def save_trilingual_package(
    package_dir: str | Path,
    vocab_stoi: Dict[str, int],
    vocab_itos: List[str],
    hybrid_lexicon: Dict[str, float],
    key_phrases: Dict[str, float],
    val_weights: Dict[str, float],
    gb_meta_model: Any,
    xlmr_tokenizer: Any,
    xlmr_config: Any,
    checkpoint_dir: str | Path = "checkpoints_dl_course",
    metadata: Optional[Dict[str, Any]] = None,
    extra_transformers: Optional[Dict[str, Tuple[Any, Any]]] = None,
    model_keys: Optional[Sequence[str]] = None,
) -> Path:
    """
    Packages all trained checkpoints (10 scratch/rule models + XLM-R + optional XLNet-Base
    and XLNet-Tagalog), vocabulary, rule lexicon, key phrases, ensemble weights,
    Gradient Boosting meta-learner, and offline transformer tokenizers/configs into one
    self-contained directory so inference never requires re-training or internet access.
    """
    pkg = Path(package_dir)
    ckpt_out = pkg / "checkpoints"
    ckpt_out.mkdir(parents=True, exist_ok=True)

    transformers_map: Dict[str, Tuple[Any, Any]] = {
        "model_10_xlmr_transfer": (xlmr_tokenizer, xlmr_config),
    }
    if extra_transformers:
        transformers_map.update(extra_transformers)

    if model_keys is not None:
        active_keys = list(model_keys)
    else:
        active_keys = [
            k for k in ORDERED_MODEL_KEYS
            if (k in SCRATCH_CLASS_MAP) or (k in transformers_map)
        ]

    src_dir = Path(checkpoint_dir)
    ckpt_rel_paths: Dict[str, str] = {}
    for k in active_keys:
        src_p = src_dir / f"{k}.pt"
        if not src_p.exists():
            raise FileNotFoundError(f"Missing trained checkpoint: {src_p}")
        dst_p = ckpt_out / f"{k}.pt"
        shutil.copy2(src_p, dst_p)
        ckpt_rel_paths[k] = f"checkpoints/{k}.pt"

    transformer_artifacts: Dict[str, Dict[str, str]] = {}
    for k, (tok_obj, cfg_obj) in transformers_map.items():
        if k not in active_keys:
            continue
        spec = TRANSFORMER_MODEL_SPECS.get(k, {
            "tokenizer_dir": f"{k}_tokenizer",
            "config_dir": f"{k}_config",
        })
        tok_dir_name = spec["tokenizer_dir"]
        cfg_dir_name = spec["config_dir"]
        tok_out = pkg / tok_dir_name
        cfg_out = pkg / cfg_dir_name
        tok_out.mkdir(parents=True, exist_ok=True)
        cfg_out.mkdir(parents=True, exist_ok=True)
        tok_obj.save_pretrained(tok_out)
        cfg_obj.save_pretrained(cfg_out)
        transformer_artifacts[k] = {
            "tokenizer_dir": tok_dir_name,
            "config_dir": cfg_dir_name,
        }

    bundle = {
        "version": f"5.1.0-trilingual-rule-guided-{len(active_keys)}model-ensemble",
        "ordered_model_keys": active_keys,
        "vocab_stoi": dict(vocab_stoi),
        "vocab_itos": list(vocab_itos),
        "vocab_size": len(vocab_itos),
        "hybrid_lexicon": dict(hybrid_lexicon),
        "sentiment_key_phrases": dict(key_phrases),
        "val_weights": {k: float(val_weights[k]) for k in active_keys},
        "gb_meta": gb_meta_model,
        "checkpoints": ckpt_rel_paths,
        "xlmr_tokenizer_dir": "xlmr_tokenizer",
        "xlmr_config_dir": "xlmr_config",
        "transformer_artifacts": transformer_artifacts,
        "max_len_scratch": MAX_LEN,
        "max_len_xlmr": 128,
        "max_len_transformer": 128,
        "metadata": metadata or {},
    }
    manifest_path = pkg / "bundle_manifest.pt"
    torch.save(bundle, manifest_path)

    # Also save a human-readable JSON summary
    summary = {
        "version": bundle["version"],
        "vocab_size": bundle["vocab_size"],
        "lexicon_size": len(hybrid_lexicon),
        "key_phrases_size": len(key_phrases),
        "val_weights": bundle["val_weights"],
        "models_packaged": active_keys,
        "transformer_artifacts": transformer_artifacts,
        "metadata": bundle["metadata"],
    }
    with open(pkg / "package_info.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Packaged all {len(active_keys)} models + 4 ensembles offline -> `{pkg}/`")
    return pkg


class PackagedTrilingualCarSentimentAnalyzer:
    """
    Instant offline loader & predictor for the packaged Trilingual Car Review
    Sentiment Analysis ensemble (11-model or 13-model with XLNet-Base + XLNet-Tagalog).
    No training cells needed!
    """

    def __init__(self, package_dir: str | Path, device: Optional[str] = None):
        self.pkg_dir = Path(package_dir)
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.amp_dtype = (
            torch.bfloat16
            if (self.device.type == "cuda" and torch.cuda.is_bf16_supported())
            else (torch.float16 if self.device.type == "cuda" else torch.float32)
        )

        manifest = torch.load(self.pkg_dir / "bundle_manifest.pt", map_location="cpu", weights_only=False)
        self.version = manifest["version"]
        self.ordered_model_keys: List[str] = list(manifest.get("ordered_model_keys", ORDERED_MODEL_KEYS))
        self.vocab_stoi: Dict[str, int] = manifest["vocab_stoi"]
        self.vocab_size: int = int(manifest["vocab_size"])
        self.hybrid_lexicon: Dict[str, float] = manifest["hybrid_lexicon"]
        self.key_phrases: Dict[str, float] = manifest["sentiment_key_phrases"]
        self.compiled_phrases = compile_phrases(self.key_phrases)
        self.val_weights_map: Dict[str, float] = manifest["val_weights"]
        self.val_weights = np.array([self.val_weights_map[k] for k in self.ordered_model_keys], dtype=np.float64)
        self.val_weights = self.val_weights / self.val_weights.sum()
        self.gb_meta = manifest["gb_meta"]
        self.max_len_xlmr = int(manifest.get("max_len_transformer", manifest.get("max_len_xlmr", 128)))

        # Load all scratch / rule-based PyTorch models offline
        self.scratch_models: Dict[str, nn.Module] = {}
        for k in self.ordered_model_keys:
            if k in SCRATCH_CLASS_MAP:
                cls = SCRATCH_CLASS_MAP[k]
                m = cls(self.vocab_size)
                sd = torch.load(self.pkg_dir / manifest["checkpoints"][k], map_location="cpu", weights_only=True)
                m.load_state_dict(sd)
                m.to(self.device).eval()
                self.scratch_models[k] = m

        # Load all packaged transformer models (XLM-R + optional XLNet-Base / XLNet-Tagalog) 100% offline
        transformer_artifacts = manifest.get("transformer_artifacts")
        if not transformer_artifacts:
            transformer_artifacts = {
                "model_10_xlmr_transfer": {
                    "tokenizer_dir": manifest["xlmr_tokenizer_dir"],
                    "config_dir": manifest["xlmr_config_dir"],
                }
            }

        self.transformer_tokenizers: Dict[str, Any] = {}
        self.transformer_models: Dict[str, nn.Module] = {}
        for k in self.ordered_model_keys:
            if k not in transformer_artifacts:
                continue
            art = transformer_artifacts[k]
            tok = AutoTokenizer.from_pretrained(self.pkg_dir / art["tokenizer_dir"], local_files_only=True)
            cfg = AutoConfig.from_pretrained(self.pkg_dir / art["config_dir"], local_files_only=True)
            mod = AutoModelForSequenceClassification.from_config(cfg)
            sd = torch.load(self.pkg_dir / manifest["checkpoints"][k], map_location="cpu", weights_only=True)
            mod.load_state_dict(sd)
            mod.to(self.device).eval()
            self.transformer_tokenizers[k] = tok
            self.transformer_models[k] = mod

        # Backward-compatible aliases for XLM-R
        self.xlmr_tokenizer = self.transformer_tokenizers.get("model_10_xlmr_transfer")
        self.xlmr_model = self.transformer_models.get("model_10_xlmr_transfer")

    @classmethod
    def load(cls, package_dir: str | Path = "packaged_newest_trilingual", device: Optional[str] = None) -> "PackagedTrilingualCarSentimentAnalyzer":
        return cls(package_dir=package_dir, device=device)

    @torch.inference_mode()
    def predict_batch(self, texts: Sequence[str], batch_size: int = 64) -> List[Dict[str, Any]]:
        texts = [str(t).strip() for t in texts]
        n = len(texts)
        if n == 0:
            return []

        feats = [extract_rule_and_sentiment_features(t, self.hybrid_lexicon, self.compiled_phrases) for t in texts]
        encoded_ids = [[self.vocab_stoi.get(tok, UNK_IDX) for tok in f["tokens"]] or [UNK_IDX] for f in feats]

        # Collect probabilities per model: (M, N, 2)
        probs_per_model: Dict[str, np.ndarray] = {k: np.zeros((n, 2), dtype=np.float32) for k in self.ordered_model_keys}

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            b_ids_list = encoded_ids[start:end]
            b_feats = feats[start:end]
            bsz = end - start
            max_l = max(len(x) for x in b_ids_list)

            input_ids = torch.full((bsz, max_l), PAD_IDX, dtype=torch.long, device=self.device)
            lengths = torch.tensor([len(x) for x in b_ids_list], dtype=torch.long, device=self.device)
            token_rules = torch.zeros((bsz, max_l, TOKEN_RULE_DIM), dtype=torch.float32, device=self.device)
            review_rules = torch.tensor([f["review_rule_vec"] for f in b_feats], dtype=torch.float32, device=self.device)

            for i in range(bsz):
                L = len(b_ids_list[i])
                input_ids[i, :L] = torch.tensor(b_ids_list[i], dtype=torch.long, device=self.device)
                tr_i = b_feats[i]["token_rules"][:L]
                while len(tr_i) < L:
                    tr_i.append([0.0] * TOKEN_RULE_DIM)
                token_rules[i, :L] = torch.tensor(tr_i, dtype=torch.float32, device=self.device)

            for k, m in self.scratch_models.items():
                logits = m(input_ids, lengths, token_rules, review_rules)
                probs_per_model[k][start:end] = torch.softmax(logits, dim=-1).cpu().numpy()

            # Packaged Transformer Models (XLM-R, XLNet-Base, XLNet-Tagalog)
            batch_texts = texts[start:end]
            for k, t_mod in self.transformer_models.items():
                t_tok = self.transformer_tokenizers[k]
                enc_t = t_tok(
                    batch_texts, truncation=True, max_length=self.max_len_xlmr, padding=True, return_tensors="pt"
                ).to(self.device)
                with torch.amp.autocast(device_type="cuda", dtype=self.amp_dtype, enabled=(self.device.type == "cuda")):
                    logits_t = t_mod(input_ids=enc_t["input_ids"], attention_mask=enc_t["attention_mask"]).logits
                probs_per_model[k][start:end] = torch.softmax(logits_t.float(), dim=-1).cpu().numpy()

        stack = np.stack([probs_per_model[k] for k in self.ordered_model_keys], axis=0)  # (M, N, 2)
        ens_equal = stack.mean(axis=0)
        ens_weighted = np.tensordot(self.val_weights, stack, axes=(0, 0))
        votes_pos = (stack.argmax(axis=-1) == 1).mean(axis=0)
        ens_majority = np.stack([1.0 - votes_pos, votes_pos], axis=-1)

        rule_mat = np.array([f["review_rule_vec"] for f in feats], dtype=np.float32)
        ens_gb = self.gb_meta.predict_proba(np.hstack([stack[:, :, 1].T, rule_mat]))

        outputs: List[Dict[str, Any]] = []
        for i in range(n):
            p_w = float(ens_weighted[i, 1])
            p_eq = float(ens_equal[i, 1])
            p_maj = float(ens_majority[i, 1])
            p_gb = float(ens_gb[i, 1])
            outputs.append(
                {
                    "review_text": texts[i],
                    "prediction": "Positive" if p_w >= 0.5 else "Negative",
                    "confidence": round(max(p_w, 1.0 - p_w), 4),
                    "ensemble_weighted_label": "Positive" if p_w >= 0.5 else "Negative",
                    "ensemble_weighted_prob_pos": round(p_w, 4),
                    "ensemble_equal_prob_pos": round(p_eq, 4),
                    "ensemble_majority_prob_pos": round(p_maj, 4),
                    "ensemble_gb_prob_pos": round(p_gb, 4),
                    "rule_sentiment_type": feats[i]["sentiment_type"],
                    "rule_net_score": feats[i]["net_score"],
                    "negation_cues": feats[i]["neg_cnt"],
                    "contrast_words": feats[i]["contrast_cnt"],
                    "matched_phrases": feats[i]["matched_phrases"],
                    "per_model_prob_pos": {
                        MODEL_DISPLAY_NAMES.get(k, k): round(float(probs_per_model[k][i, 1]), 4)
                        for k in self.ordered_model_keys
                    },
                }
            )
        return outputs

    def predict(self, text: str) -> Dict[str, Any]:
        return self.predict_batch([text], batch_size=1)[0]
