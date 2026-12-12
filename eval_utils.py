"""Evaluation utilities for English-Tagalog Car Review Sentiment Analysis.

Provides:
- Nonparametric bootstrap 95% CIs for overall and per-slice accuracy
- Worst-slice metric across language or review-style partitions
- Paired McNemar test (exact binomial + continuity-corrected chi-square)
- Structured run logging to ``runs/<name>.json`` with seed, git hash, and dataset hash
- Before/after slice comparison helper enforcing regression guards
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)


def bootstrap_accuracy_ci(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute point accuracy and nonparametric bootstrap (1 - alpha) CI.

    Resampling binary correctness indicators with replacement is exact-equivalent
    to Binomial(n, p_hat) / n, giving identical bootstrap distributions without
    allocating an (n_boot, n) index matrix.
    """
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    n = int(len(yt))
    if n == 0:
        return {
            "n": 0,
            "n_correct": 0,
            "acc": float("nan"),
            "acc_pct": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "ci_low_pct": float("nan"),
            "ci_high_pct": float("nan"),
        }

    n_correct = int(np.sum(yt == yp))
    acc = n_correct / n
    rng = np.random.default_rng(seed)
    boot_accs = rng.binomial(n, acc, size=n_boot) / n
    lo, hi = np.quantile(boot_accs, [alpha / 2.0, 1.0 - alpha / 2.0])

    return {
        "n": n,
        "n_correct": n_correct,
        "acc": round(float(acc), 6),
        "acc_pct": round(float(acc * 100.0), 2),
        "ci_low": round(float(lo), 6),
        "ci_high": round(float(hi), 6),
        "ci_low_pct": round(float(lo * 100.0), 2),
        "ci_high_pct": round(float(hi * 100.0), 2),
    }


def format_acc_ci(
    acc_pct: float,
    ci_low_pct: float,
    ci_high_pct: float,
    decimals: int = 2,
) -> str:
    """Format accuracy with 95% CI, e.g. ``96.36 [95.56, 97.11]``."""
    fmt = f"{{:.{decimals}f}}"
    return f"{fmt.format(acc_pct)} [{fmt.format(ci_low_pct)}, {fmt.format(ci_high_pct)}]"


def per_slice_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    slice_values: Sequence[str],
    y_prob: Optional[np.ndarray] = None,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, Dict[str, Any]]:
    """Compute accuracy, 95% bootstrap CI, and optional F1/log-loss per slice."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    sv = np.asarray(slice_values)
    prob_arr = None if y_prob is None else np.asarray(y_prob, dtype=np.float64)

    out: Dict[str, Dict[str, Any]] = {}
    for idx, name in enumerate(sorted(pd.unique(sv))):
        mask = sv == name
        yt_s = yt[mask]
        yp_s = yp[mask]
        stats = bootstrap_accuracy_ci(
            yt_s, yp_s, n_boot=n_boot, alpha=alpha, seed=seed + idx + 1
        )
        if len(np.unique(yt_s)) >= 2:
            stats["macro_f1"] = round(
                float(f1_score(yt_s, yp_s, average="macro", zero_division=0)), 4
            )
        else:
            stats["macro_f1"] = None
        if prob_arr is not None and len(yt_s) > 0:
            p_s = np.clip(prob_arr[mask], 1e-7, 1.0 - 1e-7)
            if p_s.ndim == 2:
                p_s = p_s / p_s.sum(axis=-1, keepdims=True)
            stats["log_loss"] = round(
                float(log_loss(yt_s, p_s, labels=[0, 1])), 4
            )
        out[str(name)] = stats
    return out


def worst_slice_metric(
    slice_metrics: Dict[str, Dict[str, Any]],
    min_n: int = 1,
) -> Optional[Dict[str, Any]]:
    """Return the slice with the lowest accuracy among slices with ``n >= min_n``."""
    eligible = [
        (name, m) for name, m in slice_metrics.items() if m.get("n", 0) >= min_n
    ]
    if not eligible:
        return None
    worst_name, worst_m = min(
        eligible, key=lambda item: (item[1]["acc"], -item[1]["n"], item[0])
    )
    return {
        "slice": worst_name,
        "n": worst_m["n"],
        "n_correct": worst_m["n_correct"],
        "acc_pct": worst_m["acc_pct"],
        "ci_low_pct": worst_m["ci_low_pct"],
        "ci_high_pct": worst_m["ci_high_pct"],
    }


def mcnemar_test(
    y_true: Sequence[int],
    pred_a: Sequence[int],
    pred_b: Sequence[int],
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Paired McNemar test comparing model A and model B on identical examples.

    Returns exact two-sided binomial p-value (valid at any sample size) alongside
    Edwards' continuity-corrected chi-square statistic and p-value.
    """
    yt = np.asarray(y_true, dtype=np.int64)
    pa = np.asarray(pred_a, dtype=np.int64)
    pb = np.asarray(pred_b, dtype=np.int64)
    if not (len(yt) == len(pa) == len(pb)):
        raise ValueError("y_true, pred_a, and pred_b must have identical lengths.")

    a_ok = pa == yt
    b_ok = pb == yt
    n_a_only = int(np.sum(a_ok & ~b_ok))  # A right, B wrong
    n_b_only = int(np.sum(~a_ok & b_ok))  # A wrong, B right
    n_disc = n_a_only + n_b_only

    acc_a_pct = float(np.mean(a_ok) * 100.0) if len(yt) else float("nan")
    acc_b_pct = float(np.mean(b_ok) * 100.0) if len(yt) else float("nan")
    diff_pct = acc_b_pct - acc_a_pct

    if n_disc == 0:
        p_exact = 1.0
        chi2_stat = 0.0
        p_chi2 = 1.0
    else:
        p_exact = float(binomtest(min(n_a_only, n_b_only), n_disc, 0.5).pvalue)
        num = max(0.0, abs(n_a_only - n_b_only) - 1.0)
        chi2_stat = float((num * num) / n_disc)
        p_chi2 = float(chi2.sf(chi2_stat, df=1))

    sig = bool(p_exact < alpha)
    if sig:
        verdict = "B > A (sig)" if diff_pct > 0 else "A > B (sig)"
    elif abs(diff_pct) < 1.0:
        verdict = "tie (<1 pt, ns)"
    else:
        verdict = "ns (p>=0.05)"

    return {
        "n": int(len(yt)),
        "acc_a_pct": round(acc_a_pct, 2),
        "acc_b_pct": round(acc_b_pct, 2),
        "diff_b_minus_a_pct": round(diff_pct, 2),
        "a_only_correct": n_a_only,
        "b_only_correct": n_b_only,
        "n_discordant": n_disc,
        "p_value_exact": float(p_exact),
        "chi2_cc": round(chi2_stat, 4),
        "p_value_chi2": float(p_chi2),
        "significant_05": sig,
        "verdict": verdict,
    }


def paired_comparison_table(
    y_true: Sequence[int],
    system_preds: Dict[str, Sequence[int]],
    pairs: Optional[Iterable[Tuple[str, str]]] = None,
    alpha: float = 0.05,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """Run paired McNemar tests across selected (model_a, model_b) pairs."""
    keys = list(system_preds.keys())
    if pairs is None:
        pairs = [
            (keys[i], keys[j])
            for i in range(len(keys))
            for j in range(i + 1, len(keys))
        ]

    records: List[Dict[str, Any]] = []
    rows: List[Dict[str, Any]] = []
    for name_a, name_b in pairs:
        if name_a not in system_preds or name_b not in system_preds:
            continue
        res = mcnemar_test(
            y_true, system_preds[name_a], system_preds[name_b], alpha=alpha
        )
        rec = {"model_a": name_a, "model_b": name_b, **res}
        records.append(rec)
        rows.append(
            {
                "Model A": name_a,
                "Model B": name_b,
                "A Acc%": res["acc_a_pct"],
                "B Acc%": res["acc_b_pct"],
                "Diff (B-A)": f"{res['diff_b_minus_a_pct']:+.2f}",
                "A-only / B-only": f"{res['a_only_correct']} / {res['b_only_correct']}",
                "McNemar p (exact)": (
                    f"{res['p_value_exact']:.2e}"
                    if res["p_value_exact"] < 1e-4
                    else f"{res['p_value_exact']:.4f}"
                ),
                "Verdict": res["verdict"],
            }
        )
    return pd.DataFrame(rows), records


def build_system_summary(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_prob: Optional[np.ndarray] = None,
    languages: Optional[Sequence[str]] = None,
    styles: Optional[Sequence[str]] = None,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute overall + per-language + per-style metrics with CIs and worst-slice."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)

    overall = bootstrap_accuracy_ci(yt, yp, n_boot=n_boot, alpha=alpha, seed=seed)
    overall["macro_f1"] = round(
        float(f1_score(yt, yp, average="macro", zero_division=0)), 4
    )
    overall["precision_macro"] = round(
        float(precision_score(yt, yp, average="macro", zero_division=0)), 4
    )
    overall["recall_macro"] = round(
        float(recall_score(yt, yp, average="macro", zero_division=0)), 4
    )
    if y_prob is not None:
        p_arr = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
        if p_arr.ndim == 2:
            p_arr = p_arr / p_arr.sum(axis=-1, keepdims=True)
        overall["log_loss"] = round(float(log_loss(yt, p_arr, labels=[0, 1])), 4)

    summary: Dict[str, Any] = {"overall": overall}

    if languages is not None:
        by_lang = per_slice_metrics(
            yt, yp, languages, y_prob=y_prob, n_boot=n_boot, alpha=alpha, seed=seed + 100
        )
        summary["by_language"] = by_lang
        summary["worst_language"] = worst_slice_metric(by_lang)

    if styles is not None:
        by_style = per_slice_metrics(
            yt, yp, styles, y_prob=y_prob, n_boot=n_boot, alpha=alpha, seed=seed + 200
        )
        summary["by_style"] = by_style
        summary["worst_style"] = worst_slice_metric(by_style)

    return summary


def get_git_metadata(cwd: Optional[str] = None) -> Dict[str, Any]:
    """Return short git commit hash and dirty status (graceful fallback if no git)."""
    try:
        git_hash = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        status_out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return {"git_hash": git_hash, "git_dirty": bool(status_out)}
    except Exception:
        return {"git_hash": "unknown", "git_dirty": None}


def file_sha256(path: str, chunk_size: int = 1 << 20) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def save_run_log(
    run_name: str,
    payload: Dict[str, Any],
    runs_dir: str = "runs",
) -> str:
    """Save a structured experiment run JSON to ``<runs_dir>/<run_name>.json``."""
    os.makedirs(runs_dir, exist_ok=True)
    out_path = os.path.join(runs_dir, f"{run_name}.json")
    record = {
        "run_name": run_name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        **payload,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, sort_keys=False)
    return out_path


def compare_runs_slices(
    before_path: str,
    after_path: str,
    model_key: str,
    split: str = "test",
    regression_threshold_pts: float = 1.0,
) -> Tuple[pd.DataFrame, List[str]]:
    """Compare before/after overall, language, and style slices for a model.

    Flags any slice regressing by more than ``regression_threshold_pts`` (Hard Rule 3).
    """
    with open(before_path, "r", encoding="utf-8") as f:
        before = json.load(f)
    with open(after_path, "r", encoding="utf-8") as f:
        after = json.load(f)

    b_s = before["models"][model_key][split]
    a_s = after["models"][model_key][split]

    rows: List[Dict[str, Any]] = []
    regressions: List[str] = []

    def _add(group: str, name: str, bm: Dict[str, Any], am: Dict[str, Any]) -> None:
        delta = round(am["acc_pct"] - bm["acc_pct"], 2)
        flag = "REGRESSION" if delta < -regression_threshold_pts else ""
        if flag:
            regressions.append(f"{group}:{name} ({delta:+.2f} pts)")
        rows.append(
            {
                "Group": group,
                "Slice": name,
                "N": am["n"],
                "Before (95% CI)": format_acc_ci(
                    bm["acc_pct"], bm["ci_low_pct"], bm["ci_high_pct"]
                ),
                "After (95% CI)": format_acc_ci(
                    am["acc_pct"], am["ci_low_pct"], am["ci_high_pct"]
                ),
                "Delta (pts)": f"{delta:+.2f}",
                "Status": flag or "OK",
            }
        )

    _add("overall", "all", b_s["overall"], a_s["overall"])
    for group_key, label in (("by_language", "language"), ("by_style", "style")):
        b_map = b_s.get(group_key, {})
        a_map = a_s.get(group_key, {})
        for k in sorted(set(b_map) & set(a_map)):
            _add(label, k, b_map[k], a_map[k])

    return pd.DataFrame(rows), regressions
