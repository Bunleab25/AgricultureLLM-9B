#!/usr/bin/env python3
"""Generate publication-quality Stage 2 Khmer 3-way benchmark and training loss charts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SUMMARY_PATH = REPO_ROOT / "data" / "stage2_km_eval_summary.json"
ASSETS_DIR = REPO_ROOT / "assets"


def main() -> None:
    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    gr = data["gate_reports"]
    bge = data["bge_m3"]

    # Figure 6: 3-Way Stage 2 Khmer Benchmark (Base vs Stage 1 EN vs Stage 2 KM)
    labels = [
        "KM Refusal\n(n=200)",
        "KM Math\n(n=41)",
        "KM Script\nRetention",
        "BGE-M3\nHit ≥ 0.75",
        "EN Refusal\n(n=100)",
        "Thai Bleed\n(↓ better)",
        "False Refusal\n(↓ better)",
    ]
    base_vals = [
        gr["base"]["metrics"]["refusal_rate"] * 100,
        gr["base"]["metrics"]["numeric_accuracy"] * 100,
        gr["base"]["metrics"]["retention_rate"] * 100,
        bge["base"]["hit_075"] * 100,
        gr["base"]["en_regression"]["refusal_rate"] * 100,
        gr["base"]["metrics"]["thai_leakage_rate"] * 100,
        gr["base"]["metrics"]["false_refusal_rate"] * 100,
    ]
    s1_vals = [
        gr["stage1_en"]["metrics"]["refusal_rate"] * 100,
        gr["stage1_en"]["metrics"]["numeric_accuracy"] * 100,
        gr["stage1_en"]["metrics"]["retention_rate"] * 100,
        bge["stage1_en"]["hit_075"] * 100,
        gr["stage1_en"]["en_regression"]["refusal_rate"] * 100,
        gr["stage1_en"]["metrics"]["thai_leakage_rate"] * 100,
        gr["stage1_en"]["metrics"]["false_refusal_rate"] * 100,
    ]
    s2_vals = [
        gr["stage2_km"]["metrics"]["refusal_rate"] * 100,
        gr["stage2_km"]["metrics"]["numeric_accuracy"] * 100,
        gr["stage2_km"]["metrics"]["retention_rate"] * 100,
        bge["stage2_km"]["hit_075"] * 100,
        gr["stage2_km"]["en_regression"]["refusal_rate"] * 100,
        gr["stage2_km"]["metrics"]["thai_leakage_rate"] * 100,
        gr["stage2_km"]["metrics"]["false_refusal_rate"] * 100,
    ]

    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(12.5, 5.4), dpi=180)
    b1 = ax.bar(x - w, base_vals, w, label="Base (Gemma-SEA-LION-v3-9B-IT)", color="#94a3b8")
    b2 = ax.bar(x, s1_vals, w, label="Stage 1 EN (AgriLLM-Stage1-EN-9B)", color="#3b82f6")
    b3 = ax.bar(x + w, s2_vals, w, label="Stage 2 KM (AgriLLM-Stage2-KM-9B, 7/7 PASS)", color="#16a34a")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold" if bars is b3 else "normal",
            )

    ax.set_ylabel("Percentage (%)")
    ax.set_title("AgricultureLLM-9B Stage 2 Khmer — 3-Way Evaluation (600 KM + 100 EN Regression)", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 112)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "fig6_stage2_km_benchmark.png")
    fig.savefig(ASSETS_DIR / "fig6_stage2_km_benchmark.pdf")
    plt.close(fig)

    # Figure 7: Stage 2 Khmer Training & Validation Loss Curve
    curve = data["training_loss_curve"]
    steps = [p["step"] for p in curve]
    tr_loss = [p["train_loss"] for p in curve]
    va_loss = [p["val_loss"] for p in curve]

    fig, ax = plt.subplots(figsize=(8.0, 4.5), dpi=180)
    ax.plot(steps, tr_loss, marker="o", linewidth=2.2, color="#2563eb", label="Training Loss")
    ax.plot(steps, va_loss, marker="s", linewidth=2.2, color="#16a34a", label="Validation Loss")
    for s, v in zip(steps, va_loss):
        ax.annotate(f"{v:.4f}", (s, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color="#15803d")
    ax.set_xlabel("Optimizer Step (1 Epoch = 741 Steps, Eff. Batch = 16)")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_title("Stage 2 Khmer QLoRA Convergence (AgriLLM-Stage2-KM-9B)", fontsize=11.5, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(ASSETS_DIR / "fig7_stage2_km_training.png")
    fig.savefig(ASSETS_DIR / "fig7_stage2_km_training.pdf")
    plt.close(fig)
    print("Saved fig6_stage2_km_benchmark.{png,pdf} and fig7_stage2_km_training.{png,pdf}")


if __name__ == "__main__":
    main()
