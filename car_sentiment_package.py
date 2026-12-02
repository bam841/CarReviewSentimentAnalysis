"""
Self-Contained Packaged Model Loader & Standalone Tkinter Desktop GUI
for Car Review Sentiment Analysis (Models 1, 2, 3 + Soft-Voting & Gradient Boosting Ensembles).

Can be called directly from the last cell of the notebook WITHOUT running earlier cells,
or launched from the terminal via:
    python car_sentiment_package.py
"""
import os
import re
import math
import torch
import torch.nn as nn
import numpy as np
from transformers import (
    RobertaTokenizer,
    RobertaConfig,
    RobertaForSequenceClassification,
    XLNetTokenizer,
    XLNetConfig,
    XLNetForSequenceClassification,
)


def tokenize_words(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def extract_rule_features(text: str, lexicon: dict[str, float]):
    tokens = tokenize_words(text)
    pos_weight_sum = 0.0
    neg_weight_sum = 0.0
    matched_word_dict = {}
    for tok in tokens:
        if tok in lexicon:
            w = float(lexicon[tok])
            matched_word_dict[tok] = round(matched_word_dict.get(tok, 0.0) + w, 4)
            if w > 0:
                pos_weight_sum += w
            elif w < 0:
                neg_weight_sum += w
    net_score = pos_weight_sum + neg_weight_sum
    return float(pos_weight_sum), float(neg_weight_sum), float(net_score), matched_word_dict


class FastRuleBasedRobertaClassifier(nn.Module):
    """
    Lightweight offline architecture matching RuleBasedRobertaClassifier
    that loads word_embeddings (50265 x 768) directly from checkpoints/best_roberta_rule.pt
    without re-loading the full RobertaModel encoder.
    """
    def __init__(self, vocab_size: int = 50265, embed_dim: int = 768, pad_token_id: int = 1):
        super().__init__()
        self.word_embeddings = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_token_id)
        self.word_embeddings.weight.requires_grad = False
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim + 3, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 2),
        )

    def forward(self, input_ids, attention_mask, token_lex_weights, rule_raw):
        with torch.no_grad():
            token_embeds = self.word_embeddings(input_ids)
        mask_f = attention_mask.float()
        signed_weights = token_lex_weights * mask_f
        abs_sum = signed_weights.abs().sum(dim=1, keepdim=True)
        norm_signed_weights = signed_weights / abs_sum.clamp(min=1e-8)
        weighted_pool = torch.sum(token_embeds * norm_signed_weights.unsqueeze(-1), dim=1)
        mean_pool = torch.sum(token_embeds * mask_f.unsqueeze(-1), dim=1) / mask_f.sum(
            dim=1, keepdim=True
        ).clamp(min=1.0)
        has_match = (abs_sum > 1e-6).float()
        emb_pool = (has_match * weighted_pool + (1.0 - has_match) * mean_pool) * (0.05 / math.sqrt(768.0))
        rule_norm = torch.tanh(rule_raw / 3.0)
        combined = torch.cat([emb_pool, rule_norm], dim=-1)
        return self.classifier(combined)


class PackagedCarSentimentAnalyzer:
    """
    Single-call loader for the packaged Car Review Sentiment Analysis models:
      - Model 1: Rule-Based RoBERTa (Lexicon + Frozen Static Embeddings + Tanh/ReLU MLP)
      - Model 2: Semantic RoBERTa (roberta-base 12-Layer Self-Attention)
      - Model 3: Baseline XLNet (xlnet-base-cased Permutation LM)
      - Ensemble A: Validation-Optimized Weighted Soft-Voting
      - Ensemble B: Gradient Boosting Meta-Learner (GradientBoostingClassifier)
    """
    def __init__(self, bundle_path: str = "packaged_model/car_sentiment_bundle.pt", device: str | None = None):
        if not os.path.exists(bundle_path):
            raise FileNotFoundError(
                f"Packaged model bundle not found at '{bundle_path}'. Run the packaging cell first."
            )
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
        self.lexicon: dict[str, float] = self.bundle["hybrid_lexicon"]
        self.w1, self.w2, self.w3 = self.bundle["ensemble_weights"]
        self.gb_meta = self.bundle["gb_meta"]

        # Load local tokenizers
        rob_tok_path = self.bundle["tokenizers"]["roberta"]
        xl_tok_path = self.bundle["tokenizers"]["xlnet"]
        self.roberta_tokenizer = RobertaTokenizer.from_pretrained(
            rob_tok_path if os.path.exists(rob_tok_path) else "roberta-base"
        )
        self.xlnet_tokenizer = XLNetTokenizer.from_pretrained(
            xl_tok_path if os.path.exists(xl_tok_path) else "xlnet-base-cased"
        )

        # Load Model 1: Rule-Based RoBERTa
        self.model_rule = FastRuleBasedRobertaClassifier().to(self.device)
        self.model_rule.load_state_dict(
            torch.load(self.bundle["checkpoints"]["rule_roberta"], map_location=self.device, weights_only=True)
        )
        self.model_rule.eval()

        # Load Model 2: Semantic RoBERTa
        rob_cfg_path = self.bundle["configs"]["roberta"]
        rob_cfg = RobertaConfig.from_pretrained(rob_cfg_path) if os.path.exists(rob_cfg_path) else RobertaConfig.from_pretrained("roberta-base", num_labels=2)
        self.model_sem = RobertaForSequenceClassification(rob_cfg).to(self.device)
        self.model_sem.load_state_dict(
            torch.load(self.bundle["checkpoints"]["semantic_roberta"], map_location=self.device, weights_only=True)
        )
        self.model_sem.eval()

        # Load Model 3: XLNet Baseline
        xl_cfg_path = self.bundle["configs"]["xlnet"]
        xl_cfg = XLNetConfig.from_pretrained(xl_cfg_path) if os.path.exists(xl_cfg_path) else XLNetConfig.from_pretrained("xlnet-base-cased", num_labels=2)
        self.model_xlnet = XLNetForSequenceClassification(xl_cfg).to(self.device)
        self.model_xlnet.load_state_dict(
            torch.load(self.bundle["checkpoints"]["xlnet"], map_location=self.device, weights_only=True)
        )
        self.model_xlnet.eval()

    def predict(self, review_text: str) -> dict:
        review_text = review_text.strip()
        pos_sum, neg_sum, net_score, matched_words = extract_rule_features(review_text, self.lexicon)
        rule_raw_np = np.array([pos_sum, neg_sum, net_score], dtype=np.float32)
        rule_norm_np = np.tanh(rule_raw_np / 3.0)

        # 1. Rule-Based RoBERTa
        enc_r = self.roberta_tokenizer(review_text, truncation=True, max_length=128, padding=False)
        input_ids = enc_r["input_ids"]
        attn_mask = enc_r["attention_mask"]
        bpe_tokens = self.roberta_tokenizer.convert_ids_to_tokens(input_ids)
        tok_weights = []
        for tok in bpe_tokens:
            if tok in (self.roberta_tokenizer.cls_token, self.roberta_tokenizer.sep_token, self.roberta_tokenizer.pad_token):
                tok_weights.append(0.0)
            else:
                clean_tok = re.sub(r"[^a-z]", "", tok.lstrip("Ġ").lower())
                tok_weights.append(float(self.lexicon.get(clean_tok, 0.0)) if clean_tok else 0.0)

        with torch.no_grad():
            logits_rule = self.model_rule(
                torch.tensor([input_ids], dtype=torch.long, device=self.device),
                torch.tensor([attn_mask], dtype=torch.long, device=self.device),
                torch.tensor([tok_weights], dtype=torch.float32, device=self.device),
                torch.from_numpy(rule_raw_np).unsqueeze(0).to(self.device),
            )
            p_rule = torch.softmax(logits_rule, dim=-1).cpu().numpy()[0]

            # 2. Semantic RoBERTa
            enc_s = self.roberta_tokenizer(review_text, return_tensors="pt", truncation=True, max_length=128).to(self.device)
            p_sem = torch.softmax(self.model_sem(**enc_s).logits, dim=-1).cpu().numpy()[0]

            # 3. XLNet Baseline
            enc_x = self.xlnet_tokenizer(review_text, return_tensors="pt", truncation=True, max_length=128).to(self.device)
            p_xlnet = torch.softmax(self.model_xlnet(**enc_x).logits, dim=-1).cpu().numpy()[0]

        # 4. Weighted Soft-Voting Ensemble
        p_soft = self.w1 * p_rule + self.w2 * p_sem + self.w3 * p_xlnet

        # 5. Gradient Boosting Meta-Learner
        X_meta = np.column_stack([[p_rule[1]], [p_sem[1]], [p_xlnet[1]], [rule_norm_np]])
        p_gb = self.gb_meta.predict_proba(X_meta)[0]

        return {
            "review_text": review_text,
            "pos_sum": pos_sum,
            "neg_sum": neg_sum,
            "net_score": net_score,
            "rule_norm": rule_norm_np.tolist(),
            "matched_words": matched_words,
            "models": {
                "Model 1: Rule-Based RoBERTa (Lexicon + Tanh/ReLU)": p_rule.tolist(),
                "Model 2: Semantic RoBERTa (12-Layer Self-Attention)": p_sem.tolist(),
                "Model 3: XLNet Baseline (Comparison Model)": p_xlnet.tolist(),
                "Ensemble A: Weighted Soft-Voting (0.05 / 0.90 / 0.05)": p_soft.tolist(),
                "Ensemble B: Gradient Boosting Meta-Learner": p_gb.tolist(),
            },
        }


def launch_sentiment_tkinter_gui(analyzer: PackagedCarSentimentAnalyzer | None = None):
    """Launch the standalone Tkinter desktop GUI powered by the packaged model bundle."""
    import tkinter as tk
    from tkinter import ttk, messagebox

    if analyzer is None:
        analyzer = PackagedCarSentimentAnalyzer()

    root = tk.Tk()
    root.title("Car Review Sentiment Analyzer — Packaged Deep Learning & Ensemble Suite")
    root.geometry("980x740")
    root.configure(bg="#f4f6f9")

    # Header Banner
    header_frame = tk.Frame(root, bg="#1e293b", padx=20, pady=14)
    header_frame.pack(fill="x")
    tk.Label(
        header_frame,
        text="Car Review Sentiment Analysis — Packaged Deep Learning Suite",
        font=("Helvetica", 15, "bold"),
        fg="#ffffff",
        bg="#1e293b",
    ).pack(anchor="w")
    tk.Label(
        header_frame,
        text=f"Loaded Bundle: packaged_model/car_sentiment_bundle.pt  |  Device: {analyzer.device}  |  Lexicon: {len(analyzer.lexicon):,} words",
        font=("Helvetica", 10),
        fg="#94a3b8",
        bg="#1e293b",
    ).pack(anchor="w", pady=(2, 0))

    # Input & Presets Section
    input_card = tk.Frame(root, bg="#ffffff", padx=18, pady=14, highlightbackground="#cbd5e1", highlightthickness=1)
    input_card.pack(fill="x", padx=18, pady=(14, 8))

    tk.Label(
        input_card,
        text="Enter or Select a Car Review to Evaluate Across All Models:",
        font=("Helvetica", 11, "bold"),
        fg="#0f172a",
        bg="#ffffff",
    ).pack(anchor="w")

    preset_frame = tk.Frame(input_card, bg="#ffffff", pady=6)
    preset_frame.pack(fill="x")

    text_box = tk.Text(
        input_card, height=4, font=("Helvetica", 11), wrap="word",
        bg="#f8fafc", fg="#0f172a", relief="solid", bd=1, padx=8, pady=6
    )
    text_box.pack(fill="x", pady=(4, 8))

    presets = [
        ("Negation Test ('not bad')", "The car is not bad"),
        (
            "Negated Positive Review",
            "I expected cramped seating and rough ride quality in the Acura Integra, yet it is nothing of the sort. Zero stress and total confidence on the highway.",
        ),
        (
            "Negated Negative Review",
            "Despite all the impressive safety badges, the driver aids are not trustworthy in heavy rain. Looks upscale, drives poorly—not worth your hard-earned cash.",
        ),
        (
            "Direct Positive Review",
            "Every trip in the Porsche Cayenne feels composed, refined, and thoughtfully engineered. Simply an outstanding all-rounder that nails the basics.",
        ),
        (
            "Direct Negative Review",
            "From harsh shifting to flimsy plastics, this vehicle cuts corners everywhere. Engine warning lights keep popping up despite repeated dealer repairs.",
        ),
    ]

    def set_preset(sample_txt: str):
        text_box.delete("1.0", tk.END)
        text_box.insert("1.0", sample_txt)
        run_analysis()

    for btn_label, sample_str in presets:
        tk.Button(
            preset_frame,
            text=btn_label,
            command=lambda s=sample_str: set_preset(s),
            bg="#e2e8f0",
            fg="#1e293b",
            activebackground="#cbd5e1",
            font=("Helvetica", 9, "bold"),
            relief="flat",
            padx=8,
            pady=4,
            cursor="hand2",
        ).pack(side="left", padx=(0, 6))

    # Action Bar
    btn_bar = tk.Frame(input_card, bg="#ffffff")
    btn_bar.pack(fill="x")

    # Results Container
    results_card = tk.Frame(root, bg="#ffffff", padx=18, pady=14, highlightbackground="#cbd5e1", highlightthickness=1)
    results_card.pack(fill="both", expand=True, padx=18, pady=8)

    banner_label = tk.Label(
        results_card,
        text="Click 'Analyze Sentiment' to run inference",
        font=("Helvetica", 14, "bold"),
        bg="#e2e8f0",
        fg="#1e293b",
        pady=10,
    )
    banner_label.pack(fill="x", pady=(0, 10))

    # Lexicon details box
    lex_frame = tk.LabelFrame(
        results_card,
        text="Phase 2 & Model 1 Rule-Based Lexicon Analysis (No Negation Handling)",
        font=("Helvetica", 10, "bold"),
        bg="#ffffff",
        fg="#334155",
        padx=12,
        pady=8,
    )
    lex_frame.pack(fill="x", pady=(0, 12))

    lex_stats_lbl = tk.Label(lex_frame, text="pos_weight_sum: 0.00  |  neg_weight_sum: 0.00  |  net_score: 0.00", font=("Courier", 10, "bold"), bg="#ffffff", fg="#0f172a")
    lex_stats_lbl.pack(anchor="w")
    lex_words_lbl = tk.Label(lex_frame, text="Matched Words: {}", font=("Courier", 10), bg="#ffffff", fg="#475569", wraplength=900, justify="left")
    lex_words_lbl.pack(anchor="w", pady=(4, 0))

    # Treeview Table for all 5 systems
    cols = ("Model / System", "P(Negative)", "P(Positive)", "Predicted Class", "Confidence")
    tree = ttk.Treeview(results_card, columns=cols, show="headings", height=6)
    style = ttk.Style()
    style.theme_use("clam")
    style.configure("Treeview", font=("Helvetica", 10), rowheight=32, background="#ffffff", fieldbackground="#ffffff")
    style.configure("Treeview.Heading", font=("Helvetica", 10, "bold"), background="#f1f5f9", foreground="#0f172a")

    col_widths = [360, 120, 120, 160, 130]
    for c, w in zip(cols, col_widths):
        tree.heading(c, text=c)
        tree.column(c, width=w, anchor="center" if c != "Model / System" else "w")
    tree.tag_configure("pos_row", background="#ecfdf5", foreground="#065f46")
    tree.tag_configure("neg_row", background="#fef2f2", foreground="#991b1b")
    tree.pack(fill="both", expand=True)

    def run_analysis():
        raw_txt = text_box.get("1.0", tk.END).strip()
        if not raw_txt:
            messagebox.showwarning("Empty Input", "Please enter a car review text to analyze.")
            return
        res = analyzer.predict(raw_txt)
        p_soft = res["models"]["Ensemble A: Weighted Soft-Voting (0.05 / 0.90 / 0.05)"]
        is_pos = p_soft[1] >= p_soft[0]
        conf = max(p_soft) * 100.0

        if is_pos:
            banner_label.config(
                text=f"FINAL ENSEMBLE VERDICT: POSITIVE SENTIMENT (1)  —  Confidence: {conf:.2f}%",
                bg="#16a34a",
                fg="#ffffff",
            )
        else:
            banner_label.config(
                text=f"FINAL ENSEMBLE VERDICT: NEGATIVE SENTIMENT (0)  —  Confidence: {conf:.2f}%",
                bg="#dc2626",
                fg="#ffffff",
            )

        r_norm = res["rule_norm"]
        lex_stats_lbl.config(
            text=(
                f"pos_weight_sum: {res['pos_sum']:+.2f}   |   neg_weight_sum: {res['neg_sum']:+.2f}   |   "
                f"net_score: {res['net_score']:+.2f}   |   Tanh rule_norm: [{r_norm[0]:+.3f}, {r_norm[1]:+.3f}, {r_norm[2]:+.3f}]"
            )
        )
        matched_str = ",  ".join(f"{k}: {v:+.2f}" for k, v in res["matched_words"].items()) or "None"
        lex_words_lbl.config(text=f"Matched Lexicon Words: {{ {matched_str} }}")

        for item in tree.get_children():
            tree.delete(item)

        for m_name, probs in res["models"].items():
            p_neg, p_pos = probs[0], probs[1]
            pred_str = "POSITIVE (1)" if p_pos >= p_neg else "NEGATIVE (0)"
            c_pct = f"{max(p_neg, p_pos)*100:.2f}%"
            tag = "pos_row" if p_pos >= p_neg else "neg_row"
            tree.insert("", tk.END, values=(m_name, f"{p_neg:.4f}", f"{p_pos:.4f}", pred_str, c_pct), tags=(tag,))

    tk.Button(
        btn_bar,
        text="Analyze Sentiment Across All Packaged Models",
        command=run_analysis,
        bg="#2563eb",
        fg="#ffffff",
        activebackground="#1d4ed8",
        activeforeground="#ffffff",
        font=("Helvetica", 11, "bold"),
        relief="flat",
        padx=16,
        pady=7,
        cursor="hand2",
    ).pack(side="left")

    tk.Button(
        btn_bar,
        text="Clear Text",
        command=lambda: text_box.delete("1.0", tk.END),
        bg="#f1f5f9",
        fg="#475569",
        font=("Helvetica", 10),
        relief="flat",
        padx=12,
        pady=7,
        cursor="hand2",
    ).pack(side="left", padx=8)

    # Pre-load with "The car is not bad" on startup
    set_preset("The car is not bad")
    root.mainloop()


if __name__ == "__main__":
    launch_sentiment_tkinter_gui()
