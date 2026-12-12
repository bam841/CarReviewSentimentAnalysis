"""
Tkinter Desktop GUI — Trilingual Car Review Sentiment Analyzer
==============================================================
Loads the pre-packaged offline 11-model + 4-ensemble bundle from
`packaged_newest_trilingual/` with ZERO re-training and ZERO internet access.

Launch:
    conda activate tf_gpu
    python car_sentiment_tkinter_app.py
"""

from __future__ import annotations

import os
import re
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk
from typing import Any, Dict, Optional, Union

import pandas as pd

from trilingual_ensemble_package import (
    MODEL_DISPLAY_NAMES,
    ORDERED_MODEL_KEYS,
    PackagedTrilingualCarSentimentAnalyzer,
)

DEFAULT_PKG_DIR = Path(__file__).resolve().parent / "packaged_newest_trilingual"

SAMPLE_REVIEWS = {
    "English (Positive)": (
        "Not a single squeak or warning chime in two years of commuting. "
        "Fuel economy beats expectations and the cabin stays remarkably quiet."
    ),
    "Tagalog (Positive)": (
        "Hindi ako binigo ng sasakyang ito kahit minsan; walang problema, "
        "malamig ang aircon at sobrang sulit para sa buong pamilya."
    ),
    "Taglish (Negation Positive)": (
        "Akala ko mabitin sa hatak paakyat ng Tagaytay, pero hindi pala hirap "
        "at walang hassle sa daily driving — super sulit talaga!"
    ),
    "Taglish (Concessive Negative)": (
        "Pogi nga ang exterior design sa showroom, pero puro sira ang gearbox "
        "at laging nasa casa. Hindi worth it ang monthly payment!"
    ),
    "English (Negation Negative)": (
        "Looks upscale parked outside, yet it is nowhere near dependable and "
        "after-sales warranty support has been anything but helpful."
    ),
}


class CarSentimentTkApp:
    def __init__(
        self,
        root: tk.Tk,
        pkg_dir: Union[Path, str] = DEFAULT_PKG_DIR,
        analyzer: Optional[PackagedTrilingualCarSentimentAnalyzer] = None,
    ):
        self.root = root
        self.pkg_dir = Path(pkg_dir)
        self.analyzer: Optional[PackagedTrilingualCarSentimentAnalyzer] = analyzer

        self.root.title("Trilingual Car Review Sentiment Analyzer (EN / Tagalog / Taglish)")
        self.root.geometry("1040x760")
        self.root.minsize(920, 660)
        self.root.configure(bg="#0f172a")

        self._configure_styles()
        self._build_ui()
        self._bring_to_front()

        if self.analyzer is not None:
            self._on_model_loaded()
            self._set_sample(SAMPLE_REVIEWS["Taglish (Negation Positive)"])
        else:
            self._load_model_async()

    def _bring_to_front(self) -> None:
        self.root.update_idletasks()
        self.root.deiconify()
        self.root.lift()
        try:
            self.root.attributes("-topmost", True)
            self.root.after(250, self._clear_topmost)
        except tk.TclError:
            pass
        self.root.focus_force()

    def _clear_topmost(self) -> None:
        try:
            if self.root.winfo_exists():
                self.root.attributes("-topmost", False)
        except tk.TclError:
            pass

    def _configure_styles(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TFrame", background="#0f172a")
        style.configure("Card.TFrame", background="#1e293b")
        style.configure("Header.TLabel", background="#0f172a", foreground="#f8fafc", font=("Segoe UI", 16, "bold"))
        style.configure("Sub.TLabel", background="#0f172a", foreground="#94a3b8", font=("Segoe UI", 9))
        style.configure("CardTitle.TLabel", background="#1e293b", foreground="#e2e8f0", font=("Segoe UI", 10, "bold"))
        style.configure("CardText.TLabel", background="#1e293b", foreground="#cbd5e1", font=("Segoe UI", 9))
        style.configure("Status.TLabel", background="#0f172a", foreground="#38bdf8", font=("Segoe UI", 9, "bold"))
        style.configure(
            "Accent.TButton",
            background="#2563eb",
            foreground="#ffffff",
            font=("Segoe UI", 10, "bold"),
            padding=(12, 6),
        )
        style.map("Accent.TButton", background=[("active", "#1d4ed8"), ("disabled", "#334155")])
        style.configure(
            "Secondary.TButton",
            background="#334155",
            foreground="#f1f5f9",
            font=("Segoe UI", 9),
            padding=(8, 4),
        )
        style.map("Secondary.TButton", background=[("active", "#475569")])
        style.configure(
            "Treeview",
            background="#0f172a",
            foreground="#e2e8f0",
            fieldbackground="#0f172a",
            rowheight=23,
            font=("Consolas", 9),
        )
        style.configure(
            "Treeview.Heading",
            background="#334155",
            foreground="#f8fafc",
            font=("Segoe UI", 9, "bold"),
        )

    def _build_ui(self) -> None:
        # Top Header
        header = ttk.Frame(self.root, padding=(16, 12, 16, 6))
        header.pack(fill="x")
        ttk.Label(header, text="Trilingual Car Review Sentiment Analyzer", style="Header.TLabel").pack(anchor="w")
        self.subtitle_var = tk.StringVar(
            value="Offline Multi-Model + 4-Ensemble Packaged Engine (English • Tagalog • Taglish | Rule-Guided + XLM-R + XLNet-Base + XLNet-Tagalog)"
        )
        ttk.Label(
            header,
            textvariable=self.subtitle_var,
            style="Sub.TLabel",
        ).pack(anchor="w")
        self.status_var = tk.StringVar(value=f"Loading packaged models from `{self.pkg_dir.name}/`...")
        ttk.Label(header, textvariable=self.status_var, style="Status.TLabel").pack(anchor="w", pady=(4, 0))

        # Input Card
        input_card = ttk.Frame(self.root, style="Card.TFrame", padding=12)
        input_card.pack(fill="x", padx=16, pady=(4, 8))

        ttk.Label(input_card, text="Enter a Car Review (English, Tagalog, or Taglish):", style="CardTitle.TLabel").pack(anchor="w")

        self.text_box = scrolledtext.ScrolledText(
            input_card,
            height=4,
            wrap="word",
            bg="#0f172a",
            fg="#f8fafc",
            insertbackground="#38bdf8",
            font=("Segoe UI", 10),
            relief="flat",
            padx=8,
            pady=6,
        )
        self.text_box.pack(fill="x", pady=(6, 8))

        # Sample Preset Row
        preset_row = ttk.Frame(input_card, style="Card.TFrame")
        preset_row.pack(fill="x", pady=(0, 8))
        ttk.Label(preset_row, text="Quick Samples:", style="CardText.TLabel").pack(side="left", padx=(0, 6))
        for name, txt in SAMPLE_REVIEWS.items():
            ttk.Button(
                preset_row,
                text=name,
                style="Secondary.TButton",
                command=lambda t=txt: self._set_sample(t),
            ).pack(side="left", padx=3)

        # Action Buttons
        btn_row = ttk.Frame(input_card, style="Card.TFrame")
        btn_row.pack(fill="x")
        self.analyze_btn = ttk.Button(
            btn_row, text="Analyze Sentiment", style="Accent.TButton", command=self._on_analyze, state="disabled"
        )
        self.analyze_btn.pack(side="left", padx=(0, 8))
        self.batch_btn = ttk.Button(
            btn_row, text="Score CSV File...", style="Secondary.TButton", command=self._on_score_csv, state="disabled"
        )
        self.batch_btn.pack(side="left", padx=(0, 8))
        ttk.Button(btn_row, text="Clear", style="Secondary.TButton", command=self._on_clear).pack(side="left")

        # Main Results Split (Left: Verdict + Rule Breakdown | Right: All 11 Models + Ensembles)
        body = ttk.Frame(self.root, padding=(16, 4, 16, 12))
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=2)
        body.columnconfigure(1, weight=3)
        body.rowconfigure(0, weight=1)

        # Left Panel: Ensemble Verdict + Rule/Sentiment-Type Features
        left_card = ttk.Frame(body, style="Card.TFrame", padding=12)
        left_card.grid(row=0, column=0, sticky="nsew", padx=(0, 8))

        ttk.Label(left_card, text="Final Ensemble Verdict (Val-Weighted Soft-Voting)", style="CardTitle.TLabel").pack(anchor="w")
        self.verdict_lbl = tk.Label(
            left_card,
            text="WAITING FOR INPUT",
            bg="#334155",
            fg="#f8fafc",
            font=("Segoe UI", 16, "bold"),
            pady=12,
        )
        self.verdict_lbl.pack(fill="x", pady=(8, 10))

        self.conf_var = tk.StringVar(value="Confidence: —   |   P(Positive): —")
        ttk.Label(left_card, textvariable=self.conf_var, style="CardTitle.TLabel").pack(anchor="w", pady=(0, 10))

        ttk.Separator(left_card, orient="horizontal").pack(fill="x", pady=6)
        ttk.Label(left_card, text="Rule-Based & Sentiment-Type Breakdown (Option 1)", style="CardTitle.TLabel").pack(anchor="w", pady=(4, 4))

        self.rule_info = scrolledtext.ScrolledText(
            left_card,
            height=14,
            wrap="word",
            bg="#0f172a",
            fg="#e2e8f0",
            font=("Consolas", 9),
            relief="flat",
            padx=8,
            pady=6,
            state="disabled",
        )
        self.rule_info.pack(fill="both", expand=True)

        # Right Panel: Per-Model & Ensemble Probability Breakdown Table
        right_card = ttk.Frame(body, style="Card.TFrame", padding=12)
        right_card.grid(row=0, column=1, sticky="nsew")

        self.right_title_var = tk.StringVar(value="All Packaged Models + 4 Ensembles Breakdown")
        ttk.Label(right_card, textvariable=self.right_title_var, style="CardTitle.TLabel").pack(anchor="w", pady=(0, 6))

        cols = ("model", "pred", "prob_pos")
        self.tree = ttk.Treeview(right_card, columns=cols, show="headings", height=18)
        self.tree.heading("model", text="Model / Ensemble")
        self.tree.heading("pred", text="Prediction")
        self.tree.heading("prob_pos", text="P(Positive)")
        self.tree.column("model", width=270, anchor="w")
        self.tree.column("pred", width=95, anchor="center")
        self.tree.column("prob_pos", width=95, anchor="center")
        self.tree.pack(fill="both", expand=True)

    def _load_model_async(self) -> None:
        def _worker():
            try:
                analyzer = PackagedTrilingualCarSentimentAnalyzer.load(self.pkg_dir)
                self.analyzer = analyzer
                self.root.after(0, self._on_model_loaded)
            except Exception as exc:
                err_msg = str(exc)
                self.root.after(0, lambda msg=err_msg: self._on_load_error(msg))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_model_loaded(self) -> None:
        if not self.root.winfo_exists():
            return
        assert self.analyzer is not None
        dev = str(self.analyzer.device).upper()
        n_models = len(self.analyzer.ordered_model_keys)
        self.right_title_var.set(f"All {n_models} Models + 4 Ensembles Breakdown")
        self.status_var.set(f"Ready — Loaded {n_models} packaged models offline on {dev} ({self.pkg_dir.name}/) | Zero retraining required")
        self.analyze_btn.configure(state="normal")
        self.batch_btn.configure(state="normal")

    def _on_load_error(self, err: str) -> None:
        if not self.root.winfo_exists():
            return
        self.status_var.set(f"Failed to load package: {err}")
        messagebox.showerror("Package Load Error", f"Could not load `{self.pkg_dir}`:\n\n{err}")

    def _set_sample(self, txt: str) -> None:
        self.text_box.delete("1.0", "end")
        self.text_box.insert("1.0", txt)
        if self.analyzer is not None:
            self._on_analyze()

    def _on_clear(self) -> None:
        self.text_box.delete("1.0", "end")
        self.verdict_lbl.configure(text="WAITING FOR INPUT", bg="#334155", fg="#f8fafc")
        self.conf_var.set("Confidence: —   |   P(Positive): —")
        self._set_rule_text("")
        for item in self.tree.get_children():
            self.tree.delete(item)

    def _set_rule_text(self, content: str) -> None:
        self.rule_info.configure(state="normal")
        self.rule_info.delete("1.0", "end")
        self.rule_info.insert("1.0", content)
        self.rule_info.configure(state="disabled")

    def _on_analyze(self) -> None:
        if self.analyzer is None:
            return
        text = self.text_box.get("1.0", "end").strip()
        if not text:
            messagebox.showwarning("Empty Review", "Please type or paste a car review first.")
            return
        res = self.analyzer.predict(text)
        self._render_result(res)

    def _render_result(self, res: Dict[str, Any]) -> None:
        pred = res["prediction"]
        p_pos = res["ensemble_weighted_prob_pos"]
        conf = res["confidence"] * 100.0
        bg_c = "#16a34a" if pred == "Positive" else "#dc2626"
        self.verdict_lbl.configure(text=f"{pred.upper()}  ({conf:.1f}%)", bg=bg_c, fg="#ffffff")
        self.conf_var.set(f"Confidence: {conf:.2f}%   |   P(Positive): {p_pos:.4f}")

        phrases_str = (
            "\n".join(f"  • \"{p}\" ({w:+.1f})" for p, w in res["matched_phrases"])
            if res["matched_phrases"]
            else "  (none matched)"
        )
        n_models = len(self.analyzer.ordered_model_keys) if self.analyzer is not None else len(ORDERED_MODEL_KEYS)
        rule_txt = (
            f"Rule Sentiment Type : {res['rule_sentiment_type']}\n"
            f"Rule Net Score      : {res['rule_net_score']:+.3f}\n"
            f"Negation Cues Count : {res['negation_cues']}\n"
            f"Contrast Words Count: {res['contrast_words']}\n\n"
            f"Matched Domain Key Phrases:\n{phrases_str}\n\n"
            f"All 4 Ensemble P(Positive):\n"
            f"  • Val-Weighted Soft-Vote : {res['ensemble_weighted_prob_pos']:.4f}\n"
            f"  • Equal Soft-Vote ({n_models})   : {res['ensemble_equal_prob_pos']:.4f}\n"
            f"  • Majority Vote ({n_models})     : {res['ensemble_majority_prob_pos']:.4f}\n"
            f"  • Rule-Augmented GB Meta : {res['ensemble_gb_prob_pos']:.4f}\n"
        )
        self._set_rule_text(rule_txt)

        for item in self.tree.get_children():
            self.tree.delete(item)

        active_keys = self.analyzer.ordered_model_keys if self.analyzer is not None else ORDERED_MODEL_KEYS
        for k in active_keys:
            disp = MODEL_DISPLAY_NAMES.get(k, k)
            pp = res["per_model_prob_pos"][disp]
            lbl = "Positive" if pp >= 0.5 else "Negative"
            self.tree.insert("", "end", values=(disp, lbl, f"{pp:.4f}"))

        self.tree.insert("", "end", values=("--- ENSEMBLES ---", "---", "---"))
        for ename, ep in [
            ("Ensemble A: Equal Soft-Voting", res["ensemble_equal_prob_pos"]),
            ("Ensemble B: Val-Weighted Soft-Voting", res["ensemble_weighted_prob_pos"]),
            ("Ensemble C: Majority Voting", res["ensemble_majority_prob_pos"]),
            ("Ensemble D: Rule-Augmented GB Meta", res["ensemble_gb_prob_pos"]),
        ]:
            self.tree.insert("", "end", values=(ename, "Positive" if ep >= 0.5 else "Negative", f"{ep:.4f}"))

    def _on_score_csv(self) -> None:
        if self.analyzer is None:
            return
        in_path = filedialog.askopenfilename(title="Select CSV with `review_text` column", filetypes=[("CSV files", "*.csv")])
        if not in_path:
            return
        try:
            df_in = pd.read_csv(in_path)
            if "review_text" not in df_in.columns:
                messagebox.showerror("Missing Column", "Selected CSV must contain a `review_text` column.")
                return
            self.status_var.set(f"Scoring {len(df_in):,} reviews from `{Path(in_path).name}`...")
            self.root.update_idletasks()
            preds = self.analyzer.predict_batch(df_in["review_text"].astype(str).tolist(), batch_size=64)
            df_in["predicted_sentiment"] = [r["prediction"] for r in preds]
            df_in["prob_positive"] = [r["ensemble_weighted_prob_pos"] for r in preds]
            df_in["rule_sentiment_type"] = [r["rule_sentiment_type"] for r in preds]
            out_path = filedialog.asksaveasfilename(
                title="Save Scored CSV",
                defaultextension=".csv",
                initialfile=f"{Path(in_path).stem}_scored.csv",
                filetypes=[("CSV files", "*.csv")],
            )
            if out_path:
                df_in.to_csv(out_path, index=False)
                self.status_var.set(f"Saved {len(df_in):,} predictions -> `{Path(out_path).name}`")
                messagebox.showinfo("Done", f"Scored {len(df_in):,} rows and saved to:\n{out_path}")
        except Exception as exc:
            messagebox.showerror("CSV Scoring Error", str(exc))


def _create_tk_root() -> tk.Tk:
    """Create a Tk root window, auto-detecting an active X11/XWayland DISPLAY on Linux if needed."""
    last_err: Optional[Exception] = None
    candidates: list[str] = []

    current_display = os.environ.get("DISPLAY")
    if current_display:
        candidates.append(current_display)

    x11_dir = Path("/tmp/.X11-unix")
    if x11_dir.is_dir():
        nums = []
        for sock in x11_dir.iterdir():
            m = re.fullmatch(r"X(\d+)", sock.name)
            if m:
                nums.append(int(m.group(1)))
        for num in sorted(set(nums), reverse=True):
            disp = f":{num}"
            if disp not in candidates:
                candidates.append(disp)

    if not candidates:
        candidates = [":0", ":1"]

    for disp in candidates:
        os.environ["DISPLAY"] = disp
        try:
            return tk.Tk()
        except tk.TclError as exc:
            last_err = exc

    raise RuntimeError(
        "Could not open a Tkinter GUI window (no reachable X11/XWayland DISPLAY). "
        f"Tried DISPLAY={candidates}. Last error: {last_err}"
    )


def launch_trilingual_tkinter_gui(
    analyzer: Optional[PackagedTrilingualCarSentimentAnalyzer] = None,
    pkg_dir: Union[Path, str] = DEFAULT_PKG_DIR,
) -> None:
    """Launch the Trilingual Tkinter desktop GUI in-process (notebook-safe & standalone-safe)."""
    pkg_path = Path(pkg_dir).resolve()
    if analyzer is None:
        if not (pkg_path / "bundle_manifest.pt").exists():
            raise FileNotFoundError(
                f"Packaged model not found at `{pkg_path}`. Run Phase 5A once to build the package."
            )
        print(f"Loading packaged 11-model + 4-ensemble bundle from `{pkg_path.name}/`...")
        analyzer = PackagedTrilingualCarSentimentAnalyzer.load(pkg_path)

    print(
        f"Opening Tkinter GUI on {str(analyzer.device).upper()} "
        f"(version={analyzer.version}) — close the window when finished."
    )
    root = _create_tk_root()
    CarSentimentTkApp(root, pkg_dir=pkg_path, analyzer=analyzer)
    root.mainloop()


def main() -> None:
    launch_trilingual_tkinter_gui(pkg_dir=DEFAULT_PKG_DIR)


if __name__ == "__main__":
    main()
