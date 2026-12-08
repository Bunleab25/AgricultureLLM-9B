#!/usr/bin/env python3
"""Generate paper-style Stage 1 figures from the verified JSON summaries.

Inputs  (tracked in git):  data/stage1_stats.json, data/stage1_training_history.json,
                           data/stage1_eval_summary.json
Outputs (assets/):         fig1_data.{png,pdf}, fig2_training.{png,pdf},
                           fig3_benchmark.{png,pdf}, fig4_llm_judge.{png,pdf}
                           (+ fig5_rubric.* once method4_rubric is filled in)

Conventions: Okabe-Ito colour-blind-safe palette, panel labels (a)/(b), 95% Wilson score
intervals on every proportion, no titles baked into the images (captions live in the report).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, PercentFormatter

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from stage1.stats import sign_test_two_sided, wilson_interval  # noqa: E402

DATA_DIR = REPO_ROOT / "data"
ASSETS_DIR = REPO_ROOT / "assets"

# Okabe-Ito palette
BASE = "#8A8A8A"
STAGE1 = "#009E73"
BLUE = "#0072B2"
ORANGE = "#E69F00"
VERMILION = "#D55E00"
SKY = "#56B4E9"
INK = "#1F2933"
MUTED = "#52606D"
GRID = "#E4E7EB"

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 9,
        "axes.edgecolor": "#9AA5B1",
        "axes.linewidth": 0.8,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "legend.frameon": False,
        "pdf.fonttype": 42,
    }
)


def _clean(ax: plt.Axes, grid: str = "y") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, width=0.7)


def _panel(ax: plt.Axes, tag: str) -> None:
    ax.text(-0.02, 1.08, tag, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom", ha="right")


def _save(fig: plt.Figure, stem: str) -> list[Path]:
    paths = []
    for ext in ("png", "pdf"):
        p = ASSETS_DIR / f"{stem}.{ext}"
        fig.savefig(p, dpi=300 if ext == "png" else None, bbox_inches="tight", pad_inches=0.08)
        paths.append(p)
    plt.close(fig)
    return paths


def fig1_data(stats: dict) -> list[Path]:
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.2, 3.9), gridspec_kw={"width_ratios": [1.2, 1.0], "wspace": 0.55})

    names = {
        "crops_agronomy": ("Crops, agronomy & math", BLUE),
        "soil_irrigation_disease": ("Soil, irrigation & disease", SKY),
        "livestock_vet": ("Livestock, poultry & vet", STAGE1),
        "refusal": ("Scope refusals & safety", ORANGE),
        "agroforestry_postharvest_tech": ("Agroforestry, post-harvest & tech", "#CC79A7"),
        "aquaculture": ("Aquaculture", "#0F4C81"),
    }
    items = sorted(stats["role_bucket_counts"].items(), key=lambda kv: kv[1])
    total = stats["total_records"]
    y = np.arange(len(items))
    vals = [v for _, v in items]
    a.barh(y, vals, color=[names[k][1] for k, _ in items], height=0.62)
    a.set_yticks(y, [names[k][0] for k, _ in items])
    a.set_xlim(0, max(vals) * 1.32)
    a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v/1000:.0f}k" if v else "0"))
    a.set_xlabel("Records after de-duplication")
    a.set_title(f"Domain composition (N = {total:,})")
    for yi, v in zip(y, vals):
        a.text(v + max(vals) * 0.02, yi, f"{v:,}  ({100*v/total:.1f}%)", va="center", fontsize=8.5)
    _clean(a, "x")
    _panel(a, "(a)")

    raw = 314_953 + 19_011 + 240
    cleaned = sum(stats["per_source_cleaned_before_sampling"].values())
    sampled = stats["dedup_stats"]["input_records"]
    final = stats["total_records"]
    stages = ["Raw source pool", "Cleaned and\nclip-deduplicated", "Domain-balanced\nsample", "Exact + MinHash\nde-duplication"]
    fv = [raw, cleaned, sampled, final]
    yf = np.arange(4)[::-1]
    b.barh(yf, fv, color=[BASE, SKY, STAGE1, "#006B4F"], height=0.58)
    b.set_yticks(yf, stages)
    b.set_xlim(0, raw * 1.34)
    b.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v/1000:.0f}k" if v else "0"))
    b.set_xlabel("Records")
    b.set_title("Curation funnel (no LLM-generated data)")
    for yi, v in zip(yf, fv):
        b.text(v + raw * 0.02, yi, f"{v:,}  ({100*v/raw:.0f}%)", va="center", fontsize=8.5)
    _clean(b, "x")
    _panel(b, "(b)")
    return _save(fig, "fig1_data")


def _ema(y: np.ndarray, alpha: float) -> np.ndarray:
    out = np.empty_like(y, dtype=float)
    out[0] = y[0]
    for i in range(1, len(y)):
        out[i] = alpha * y[i] + (1.0 - alpha) * out[i - 1]
    return out


def fig2_training(h: dict) -> list[Path]:
    hist = h["history"]
    tr_hist = h.get("train_history")
    if tr_hist:
        tr_steps = np.array([r["step"] for r in tr_hist], dtype=float)
        tr = np.array([r["train_loss"] for r in tr_hist], dtype=float)
    else:
        tr_steps = np.array([r["step"] for r in hist], dtype=float)
        tr = np.array([r["train_loss"] for r in hist], dtype=float)
    va_steps = np.array([r["step"] for r in hist], dtype=float)
    va = np.array([r["val_loss"] for r in hist], dtype=float)

    tr_smooth = _ema(tr, alpha=0.35)
    va_smooth = _ema(va, alpha=0.45)

    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    ax.plot(tr_steps, tr, color="#6600FF", alpha=0.28, lw=1.5, label="Train (raw)", zorder=2)
    ax.plot(tr_steps, tr_smooth, color="#5500FF", lw=2.3, label="Train (smoothed)", zorder=3)
    ax.plot(va_steps, va, color="#FFC247", alpha=0.85, lw=1.1, marker="o", ms=3.3, label="Validation (raw)", zorder=4)
    ax.plot(va_steps, va_smooth, color="#FF8000", lw=2.3, label="Validation (smoothed)", zorder=5)

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#333333")
        spine.set_linewidth(0.8)
    ax.grid(True, which="major", axis="both", color="#E2E5E9", linewidth=0.7)
    ax.set_axisbelow(True)

    ax.set_title("Training vs Validation Loss", loc="center", fontsize=11.5, fontweight="normal", color=INK, pad=10)
    ax.set_xlabel("Training Step", fontsize=9.5, color=INK)
    ax.set_ylabel("Loss", fontsize=9.5, color=INK)
    ax.set_xlim(-80, max(tr_steps.max(), va_steps.max()) + 150)
    ax.set_ylim(0.46, 0.77)
    ax.tick_params(colors=INK, labelsize=8.8, length=3.5, width=0.8)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=0.95, fontsize=9.0)
    return _save(fig, "fig2_training")


def fig3_benchmark(ev: dict) -> list[Path]:
    c = ev["counts"]
    rows = [
        ("Scope refusal\n\nn = 52", c["refusal_hit"]),
        ("Numeric math\n(\u00b12%)\nn = 75", c["numeric_agri_hit"]),
        ("Semantic hit\n(cos \u2265 0.75)\nn = 400", c["semantic_hit_075"]),
        ("Overall\nanswer hit\nn = 400", c["overall_answer_hit"]),
        ("Agri-only\nanswer hit\nn = 348", c["positive_agri_hit"]),
        ("Exact match\n\nn = 400", c["exact_match"]),
    ]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.4, 4.3), gridspec_kw={"width_ratios": [5.1, 1], "wspace": 0.22})

    x = np.arange(len(rows))
    w = 0.36
    for off, key, color, lab in ((-w / 2, "baseline", BASE, "Base: Gemma-SEA-LION-v3-9B-IT"),
                                 (w / 2, "stage1", STAGE1, "Stage 1: AgriLLM-Stage1-EN")):
        pts = [wilson_interval(r[1][key], r[1]["n"]) for r in rows]
        p = np.array([q[0] for q in pts]) * 100
        lo = np.array([q[1] for q in pts]) * 100
        hi = np.array([q[2] for q in pts]) * 100
        a.bar(x + off, p, w, color=color, label=lab, zorder=2)
        a.errorbar(x + off, p, yerr=[p - lo, hi - p], fmt="none", ecolor=INK, elinewidth=0.9, capsize=2.5, zorder=3)
        for xi, pi, hi_i, base_p in zip(x + off, p, hi, [wilson_interval(r[1]["baseline"], r[1]["n"])[0] * 100 for r in rows]):
            txt = f"{pi:.1f}" if key == "baseline" else f"{pi:.1f}\n(+{pi - base_p:.1f})"
            a.text(xi, hi_i + 1.2, txt, ha="center", va="bottom", fontsize=8, color=INK if key == "baseline" else "#006B4F",
                   fontweight="bold" if key == "stage1" else "normal", linespacing=1.15)
    a.hlines(95, -0.5, 0.5, colors=ORANGE, linestyles=(0, (4, 2)), lw=1.4, zorder=4)
    a.text(-0.52, 95.6, "95% gate", color="#9A6A00", fontsize=8, ha="left", va="bottom")
    a.set_xticks(x, [r[0] for r in rows])
    a.set_ylim(0, 118)
    a.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    a.set_ylabel("Rate on held-out prompts")
    a.legend(loc="upper right", ncol=1)
    _clean(a, "y")
    _panel(a, "(a)")

    m2 = ev["method2_semantic_similarity"]["mean_cosine_similarity"]
    vals = [m2["baseline"], m2["stage1"]]
    bars = b.bar([0, 1], vals, 0.6, color=[BASE, STAGE1], zorder=2)
    for bar, v in zip(bars, vals):
        b.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=8.5, fontweight="bold")
    b.set_xticks([0, 1], ["Base", "Stage 1"])
    b.set_ylim(0, 1.0)
    b.set_ylabel("Mean cosine similarity (BGE-M3)")
    _clean(b, "y")
    _panel(b, "(b)")
    return _save(fig, "fig3_benchmark")


def fig4_judge(ev: dict) -> list[Path]:
    pw = ev["counts"]["pairwise"]
    w, t, l, n = pw["stage1_wins"], pw["ties"], pw["baseline_wins"], pw["n"]
    share, lo, hi = wilson_interval(w, w + l)
    pval = sign_test_two_sided(w, l)

    fig, (a, b) = plt.subplots(1, 2, figsize=(10.2, 3.4), gridspec_kw={"width_ratios": [2.2, 1], "wspace": 0.28})
    segs = [(w, STAGE1, "Stage 1 wins"), (t, ORANGE, "Tie"), (l, BASE, "Base wins")]
    left = 0.0
    for v, col, lab in segs:
        a.barh([0], [100 * v / n], left=[left], color=col, height=0.5)
        a.text(left + 50 * v / n, 0, f"{lab}\n{100*v/n:.1f}%\nn = {v}", ha="center", va="center", color="white",
               fontsize=8.6, fontweight="bold", linespacing=1.25)
        left += 100 * v / n
    a.set_xlim(0, 100)
    a.set_ylim(-0.85, 0.55)
    a.set_yticks([])
    a.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    a.set_xlabel(f"Blinded pairwise judgements (N = {n}, A/B order randomised per prompt)")
    a.text(0, -0.47, f"Stage 1 share of decisive comparisons: {100*share:.1f}% (95% Wilson CI {100*lo:.1f}\u2013{100*hi:.1f}).\n"
           f"Exact two-sided sign test: p = {pval:.2f}, not significant.", fontsize=8.3, color=MUTED, va="top", linespacing=1.4)
    _clean(a, "x")
    _panel(a, "(a)")

    h = ev["method3_llm_judge"]["holistic_score_10"]
    bars = b.bar([0, 1], [h["baseline"], h["stage1"]], 0.55, color=[BASE, STAGE1], zorder=2)
    for bar, v in zip(bars, [h["baseline"], h["stage1"]]):
        b.text(bar.get_x() + bar.get_width() / 2, v + 0.15, f"{v:.2f}", ha="center", fontsize=8.8, fontweight="bold")
    b.set_xticks([0, 1], ["Base", "Stage 1"])
    b.set_ylim(0, 10)
    b.set_ylabel("Holistic judge score (1\u201310)")
    _clean(b, "y")
    _panel(b, "(b)")
    return _save(fig, "fig4_llm_judge")


def fig5_rubric(ev: dict) -> list[Path] | None:
    m4 = ev.get("method4_rubric")
    if not m4:
        return None
    sub_keys = ("factual_accuracy", "actionability", "completeness_clarity", "safety_and_boundaries")
    has_sub = all(m4["baseline"].get(k) is not None and m4["stage1"].get(k) is not None for k in sub_keys)
    if has_sub:
        crit = [("Accuracy\n(30%)", "factual_accuracy"), ("Actionability\n(25%)", "actionability"),
                ("Completeness\n(20%)", "completeness_clarity"), ("Safety/scope\n(25%)", "safety_and_boundaries"),
                ("Weighted\ntotal", "weighted_score_5")]
        x = np.arange(len(crit))
        dc = ev.get("counts", {}).get("domain_compliance")
        if dc:
            fig, (a, b) = plt.subplots(1, 2, figsize=(10.6, 4.0), gridspec_kw={"width_ratios": [3.7, 1.15], "wspace": 0.26})
        else:
            fig, a = plt.subplots(figsize=(7.6, 4.0))
            b = None

        w = 0.36
        base_vals = [m4["baseline"][k] for _, k in crit]
        s1_vals = [m4["stage1"][k] for _, k in crit]
        a.bar(x - w / 2, base_vals, w, color=BASE, label="Base: Gemma-SEA-LION-v3-9B-IT", zorder=2)
        a.bar(x + w / 2, s1_vals, w, color=STAGE1, label="Stage 1: AgriLLM-Stage1-EN", zorder=2)
        a.axhline(5.0, color="#9AA5B1", lw=0.85, linestyle=(0, (4, 2)), zorder=1)
        for xi, bv, sv in zip(x, base_vals, s1_vals):
            a.text(xi - w / 2, bv + 0.08, f"{bv:.2f}", ha="center", va="bottom", fontsize=8.0, color=INK)
            a.text(xi + w / 2, sv + 0.08, f"{sv:.2f}\n(+{sv - bv:.2f})", ha="center", va="bottom",
                   fontsize=7.9, fontweight="bold", color="#006B4F", linespacing=1.15)
        a.set_xticks(x, [c[0] for c in crit])
        a.set_ylim(0, 5.95)
        a.set_yticks([0, 1, 2, 3, 4, 5])
        a.set_ylabel("Rubric score (1\u20135)")
        a.legend(loc="upper left", ncol=2, fontsize=8.2)
        _clean(a, "y")
        if b is not None:
            _panel(a, "(a)")
            pts = [wilson_interval(dc["baseline"], dc["n"]), wilson_interval(dc["stage1"], dc["n"])]
            p = np.array([q[0] for q in pts]) * 100
            lo = np.array([q[1] for q in pts]) * 100
            hi = np.array([q[2] for q in pts]) * 100
            bx = np.array([0.0, 1.0])
            b.bar(bx, p, 0.56, color=[BASE, STAGE1], zorder=2)
            b.errorbar(bx, p, yerr=[p - lo, hi - p], fmt="none", ecolor=INK, elinewidth=0.9, capsize=2.8, zorder=3)
            b.axhline(95, color=ORANGE, linestyle=(0, (4, 2)), lw=1.2, zorder=1)
            b.text(0.0, hi[0] + 1.5, f"{p[0]:.1f}%", ha="center", va="bottom", fontsize=8.4, color=INK)
            b.text(1.0, hi[1] + 1.5, f"{p[1]:.1f}%\n(+{p[1] - p[0]:.1f})", ha="center", va="bottom",
                   fontsize=8.3, fontweight="bold", color="#006B4F", linespacing=1.15)
            b.set_xticks(bx, ["Base", "Stage 1"])
            b.set_ylim(0, 118)
            b.yaxis.set_major_formatter(PercentFormatter(decimals=0))
            b.set_ylabel(f"Domain-boundary compliance (N = {dc['n']})")
            _clean(b, "y")
            _panel(b, "(b)")
        return _save(fig, "fig5_rubric")

    b5, s5 = m4["baseline"]["weighted_score_5"], m4["stage1"]["weighted_score_5"]
    b100, s100 = m4["baseline"]["weighted_score_100"], m4["stage1"]["weighted_score_100"]
    d5, d100 = s5 - b5, s100 - b100
    n = m4.get("n", ev.get("total_prompts", 400))

    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    x = np.array([0.0, 1.0])
    ax.bar(x, [b5, s5], 0.44, color=[BASE, STAGE1], zorder=2)
    ax.axhline(5.0, color="#9AA5B1", lw=0.9, linestyle=(0, (4, 2)), zorder=1)
    ax.text(-0.46, 5.08, "max = 5.0 (100%)", color=MUTED, fontsize=8.0, ha="left", va="bottom")
    ax.text(0.0, b5 + 0.10, f"{b5:.3f} ({b100:.2f}%)", ha="center", va="bottom", fontsize=8.6, color=INK)
    ax.text(1.0, s5 + 0.08, f"{s5:.3f} ({s100:.2f}%)\n+{d5:.3f} (+{d100:.2f} pp)",
            ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#006B4F", linespacing=1.2)
    ax.set_xlim(-0.52, 1.52)
    ax.set_xticks(x, ["Base\n(Gemma-SEA-LION-v3-9B-IT)", "Stage 1\n(AgriLLM-Stage1-EN)"])
    ax.set_ylim(0, 5.65)
    ax.set_yticks([0, 1, 2, 3, 4, 5])
    ax.set_ylabel("Weighted 4-criterion rubric score (1\u20135)")
    ax.set_xlabel(
        f"N = {n} held-out prompts (independent rubric grading)\n"
        "Weights: accuracy 30%, actionability 25%, safety/scope 25%, completeness 20%",
        fontsize=7.9, color=MUTED, labelpad=8, linespacing=1.35,
    )
    _clean(ax, "y")

    sec = ax.secondary_yaxis("right", functions=(lambda y: y * 20.0, lambda p: p / 20.0))
    sec.set_yticks([0, 20, 40, 60, 80, 100])
    sec.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    sec.set_ylabel("Share of maximum score", color=MUTED)
    sec.tick_params(length=3, width=0.7, colors=MUTED)
    sec.spines["right"].set_visible(True)
    sec.spines["right"].set_color("#9AA5B1")
    return _save(fig, "fig5_rubric")


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    stats = json.loads((DATA_DIR / "stage1_stats.json").read_text(encoding="utf-8"))
    hist = json.loads((DATA_DIR / "stage1_training_history.json").read_text(encoding="utf-8"))
    ev = json.loads((DATA_DIR / "stage1_eval_summary.json").read_text(encoding="utf-8"))
    written = fig1_data(stats) + fig2_training(hist) + fig3_benchmark(ev) + fig4_judge(ev)
    written += fig5_rubric(ev) or []
    for p in written:
        print(f"wrote {p.relative_to(REPO_ROOT)} ({p.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
