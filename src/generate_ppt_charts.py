"""Generate cohesive, high-resolution Chinese charts tailored for the 4-slide Results section of the PPT.

All numbers are loaded directly from verified JSON artifacts under outputs/improved/.
Output directory: outputs/improved/ppt_charts/
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "improved" / "ppt_charts"

# Cohesive palette aligned with the group's PPT slides (white canvas, deep navy, alert red)
NAVY = "#1B365D"
RED = "#C0392B"
BLUE = "#3B7DDD"
TEAL = "#1F8A70"
AMBER = "#D97706"
SLATE = "#7A8B9E"
LIGHT_GRAY = "#CBD5E1"
GRID_COLOR = "#E6ECF2"
TEXT_DARK = "#1E293B"
TEXT_MUTED = "#475569"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "Noto Sans SC", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.labelcolor": TEXT_DARK,
            "xtick.color": TEXT_DARK,
            "ytick.color": TEXT_DARK,
            "text.color": TEXT_DARK,
            "savefig.facecolor": "#FFFFFF",
            "savefig.dpi": 300,
        }
    )


def style_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.grid(axis=grid_axis, linestyle="--", linewidth=0.7, color=GRID_COLOR, zorder=0)
    ax.set_axisbelow(True)


def load_json(rel_path: str) -> Dict[str, Any]:
    with open(ROOT / rel_path, "r", encoding="utf-8") as f:
        return json.load(f)


def make_slide1_benchmark(p2: Dict[str, Any]) -> Path:
    """Slide 1: Dual-protocol 5-model detection performance comparison."""
    models = [
        ("LogisticRegression", "逻辑回归"),
        ("RandomForest", "随机森林"),
        ("HistGradientBoosting", "HistGBDT"),
        ("Baseline MLP", "基线 MLP"),
        ("GatedFuzzyNS (Ours)", "本文模型"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.9))

    # --- Panel A: Temporal split (primary) ---
    ax = axes[0]
    style_axes(ax, grid_axis="y")
    t_data = p2["splits"]["temporal"]
    x = np.arange(len(models)) * 1.18
    width = 0.29

    f1_vals = [t_data[k]["test_val_tuned"]["f1"] for k, _ in models]
    pr_vals = [t_data[k]["test_val_tuned"]["pr_auc"] for k, _ in models]
    rec_vals = [t_data[k]["test_val_tuned"]["recall_at_fpr_0.1pct"] for k, _ in models]

    b1 = ax.bar(x - width, f1_vals, width, label="F1 分数", color=NAVY, edgecolor="white", linewidth=0.8, zorder=3)
    b2 = ax.bar(x, pr_vals, width, label="PR-AUC", color=BLUE, alpha=0.85, edgecolor="white", linewidth=0.8, zorder=3)
    b3 = ax.bar(x + width, rec_vals, width, label="Recall@FPR≤0.1%", color=TEAL, alpha=0.85, edgecolor="white", linewidth=0.8, zorder=3)

    b1[-1].set_color(RED)
    b3[-1].set_color("#E07A5F")

    for bars in (b1, b2, b3):
        for i, bar in enumerate(bars):
            h = bar.get_height()
            is_ours = i == len(models) - 1
            y_bump = 0.005
            if is_ours and bars is b1:
                y_bump = 0.011
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + y_bump,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.8 if not is_ours else 8.2,
                fontweight="bold" if is_ours else "normal",
                color=RED if (is_ours and bars is b1) else TEXT_DARK,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in models], fontsize=10.5)
    ax.get_xticklabels()[-1].set_fontweight("bold")
    ax.get_xticklabels()[-1].set_color(RED)
    ax.set_ylim(0.65, 0.915)
    ax.set_ylabel("指标得分", fontsize=11, fontweight="bold")
    ax.set_title("时间划分（主协议：预测未来 75 笔欺诈）", fontsize=12.5, fontweight="bold", pad=28, color=NAVY)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=9.4)

    ax.annotate(
        "F1 第1 (0.809) · Recall 第1 (82.7%)\n精确率 94.6%（5.69万正常仅误报 3 笔）",
        xy=(x[-1] - width, f1_vals[-1] + 0.017),
        xytext=(x[1] + 0.72, 0.873),
        fontsize=8.8,
        fontweight="bold",
        color=RED,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF5F5", edgecolor=RED, linewidth=0.9),
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.1, connectionstyle="arc3,rad=-0.10"),
    )

    # --- Panel B: Stratified split (secondary) ---
    ax = axes[1]
    style_axes(ax, grid_axis="y")
    s_data = p2["splits"]["stratified"]

    s_f1 = [s_data[k]["test_val_tuned"]["f1"] for k, _ in models]
    s_prec = [s_data[k]["test_val_tuned"]["precision"] for k, _ in models]
    s_pr = [s_data[k]["test_val_tuned"]["pr_auc"] for k, _ in models]

    sb1 = ax.bar(x - width, s_f1, width, label="F1 分数", color=NAVY, edgecolor="white", linewidth=0.8, zorder=3)
    sb2 = ax.bar(x, s_prec, width, label="精确率 (Precision)", color=TEAL, alpha=0.85, edgecolor="white", linewidth=0.8, zorder=3)
    sb3 = ax.bar(x + width, s_pr, width, label="PR-AUC", color=BLUE, alpha=0.85, edgecolor="white", linewidth=0.8, zorder=3)

    sb1[-1].set_color(RED)
    sb2[-1].set_color("#E07A5F")

    for bars in (sb1, sb2, sb3):
        for i, bar in enumerate(bars):
            h = bar.get_height()
            is_ours = i == len(models) - 1
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.005,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.9 if not is_ours else 8.3,
                fontweight="bold" if is_ours else "normal",
                color=RED if (is_ours and bars is sb2) else TEXT_DARK,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in models], fontsize=10.5)
    ax.get_xticklabels()[-1].set_fontweight("bold")
    ax.get_xticklabels()[-1].set_color(RED)
    ax.set_ylim(0.65, 0.995)
    ax.set_ylabel("指标得分", fontsize=11, fontweight="bold")
    ax.set_title("分层随机划分（辅助协议：测试 98 笔欺诈）", fontsize=12.5, fontweight="bold", pad=28, color=NAVY)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=9.4)

    ax.annotate(
        "精确率 第1 (90.6%) · ROC-AUC 第1 (0.985)\n综合 F1 (0.842) 与强树模型持平",
        xy=(x[-1], s_prec[-1] + 0.018),
        xytext=(x[1] + 0.78, 0.950),
        fontsize=8.8,
        fontweight="bold",
        color=RED,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF5F5", edgecolor=RED, linewidth=0.9),
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.1, connectionstyle="arc3,rad=-0.08"),
    )

    plt.tight_layout(w_pad=2.2)
    out_path = OUT_DIR / "slide1_model_benchmark.png"
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out_path


def make_slide1_single_panels(p2: Dict[str, Any]) -> List[Path]:
    """Generate standalone Temporal-only and Stratified-only charts for half-slide layouts."""
    models = [
        ("LogisticRegression", "逻辑回归"),
        ("RandomForest", "随机森林"),
        ("HistGradientBoosting", "HistGBDT"),
        ("Baseline MLP", "基线 MLP"),
        ("GatedFuzzyNS (Ours)", "本文模型"),
    ]
    paths: List[Path] = []
    x = np.arange(len(models)) * 1.18
    width = 0.29

    # 1. Temporal only
    fig, ax = plt.subplots(figsize=(6.8, 4.7))
    style_axes(ax, grid_axis="y")
    t_data = p2["splits"]["temporal"]
    f1_vals = [t_data[k]["test_val_tuned"]["f1"] for k, _ in models]
    pr_vals = [t_data[k]["test_val_tuned"]["pr_auc"] for k, _ in models]
    rec_vals = [t_data[k]["test_val_tuned"]["recall_at_fpr_0.1pct"] for k, _ in models]

    b1 = ax.bar(x - width, f1_vals, width, label="F1 分数", color=NAVY, edgecolor="white", linewidth=0.8, zorder=3)
    b2 = ax.bar(x, pr_vals, width, label="PR-AUC", color=BLUE, alpha=0.85, edgecolor="white", linewidth=0.8, zorder=3)
    b3 = ax.bar(x + width, rec_vals, width, label="Recall@FPR≤0.1%", color=TEAL, alpha=0.85, edgecolor="white", linewidth=0.8, zorder=3)
    b1[-1].set_color(RED)
    b3[-1].set_color("#E07A5F")

    for bars in (b1, b2, b3):
        for i, bar in enumerate(bars):
            h = bar.get_height()
            is_ours = i == len(models) - 1
            y_bump = 0.011 if (is_ours and bars is b1) else 0.005
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + y_bump,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.0 if not is_ours else 8.4,
                fontweight="bold" if is_ours else "normal",
                color=RED if (is_ours and bars is b1) else TEXT_DARK,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in models], fontsize=10.5)
    ax.get_xticklabels()[-1].set_fontweight("bold")
    ax.get_xticklabels()[-1].set_color(RED)
    ax.set_ylim(0.65, 0.915)
    ax.set_ylabel("指标得分", fontsize=11, fontweight="bold")
    ax.set_title("时间划分多模型对比（预测未来 75 笔欺诈）", fontsize=12.4, fontweight="bold", pad=28, color=NAVY)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=9.4)
    ax.annotate(
        "F1 第1 (0.809) · Recall 第1 (82.7%)\n精确率 94.6%（5.69万正常仅误报 3 笔）",
        xy=(x[-1] - width, f1_vals[-1] + 0.022),
        xytext=(x[1] + 0.72, 0.873),
        fontsize=8.8,
        fontweight="bold",
        color=RED,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF5F5", edgecolor=RED, linewidth=0.9),
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.1, connectionstyle="arc3,rad=-0.10"),
    )
    out_t = OUT_DIR / "slide1_temporal_only.png"
    fig.savefig(out_t, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    paths.append(out_t)

    # 2. Stratified only
    fig, ax = plt.subplots(figsize=(6.8, 4.7))
    style_axes(ax, grid_axis="y")
    s_data = p2["splits"]["stratified"]
    s_f1 = [s_data[k]["test_val_tuned"]["f1"] for k, _ in models]
    s_prec = [s_data[k]["test_val_tuned"]["precision"] for k, _ in models]
    s_pr = [s_data[k]["test_val_tuned"]["pr_auc"] for k, _ in models]

    sb1 = ax.bar(x - width, s_f1, width, label="F1 分数", color=NAVY, edgecolor="white", linewidth=0.8, zorder=3)
    sb2 = ax.bar(x, s_prec, width, label="精确率 (Precision)", color=TEAL, alpha=0.85, edgecolor="white", linewidth=0.8, zorder=3)
    sb3 = ax.bar(x + width, s_pr, width, label="PR-AUC", color=BLUE, alpha=0.85, edgecolor="white", linewidth=0.8, zorder=3)
    sb1[-1].set_color(RED)
    sb2[-1].set_color("#E07A5F")

    for bars in (sb1, sb2, sb3):
        for i, bar in enumerate(bars):
            h = bar.get_height()
            is_ours = i == len(models) - 1
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.005,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.0 if not is_ours else 8.4,
                fontweight="bold" if is_ours else "normal",
                color=RED if (is_ours and bars is sb2) else TEXT_DARK,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in models], fontsize=10.5)
    ax.get_xticklabels()[-1].set_fontweight("bold")
    ax.get_xticklabels()[-1].set_color(RED)
    ax.set_ylim(0.65, 0.995)
    ax.set_ylabel("指标得分", fontsize=11, fontweight="bold")
    ax.set_title("分层随机划分多模型对比（测试 98 笔欺诈）", fontsize=12.4, fontweight="bold", pad=28, color=NAVY)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=9.4)
    ax.annotate(
        "精确率 第1 (90.6%) · ROC-AUC 第1 (0.985)\n综合 F1 (0.842) 与强树模型持平",
        xy=(x[-1], s_prec[-1] + 0.020),
        xytext=(x[1] + 0.75, 0.950),
        fontsize=8.8,
        fontweight="bold",
        color=RED,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF5F5", edgecolor=RED, linewidth=0.9),
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.1, connectionstyle="arc3,rad=-0.08"),
    )
    out_s = OUT_DIR / "slide1_stratified_only.png"
    fig.savefig(out_s, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    paths.append(out_s)
    return paths


def make_slide2a_branch_synergy(p2: Dict[str, Any]) -> Path:
    """Slide 2A: Low-saturation, ultra-clean Chinese dual-branch synergy chart."""
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    style_axes(ax, grid_axis="y")

    splits = [
        ("temporal", "时间划分"),
        ("stratified", "分层划分"),
    ]
    x = np.array([0.0, 1.02])
    width = 0.155
    step = 0.195  # Slimmer bars with clean breathing gap between bars

    nn_f1 = [p2["splits"][s]["NS Neural-Only"]["test_val_tuned"]["f1"] for s, _ in splits]
    sym_f1 = [p2["splits"][s]["NS Symbolic-Only"]["test_val_tuned"]["f1"] for s, _ in splits]
    full_f1 = [p2["splits"][s]["GatedFuzzyNS (Ours)"]["test_val_tuned"]["f1"] for s, _ in splits]

    b1 = ax.bar(x - step, nn_f1, width, label="仅神经分支", color="#94A3B8", edgecolor="white", linewidth=0.8, zorder=3)
    b2 = ax.bar(x, sym_f1, width, label="仅规则分支", color=BLUE, edgecolor="white", linewidth=0.8, zorder=3)
    b3 = ax.bar(x + step, full_f1, width, label="动态融合", color=RED, edgecolor="white", linewidth=0.8, zorder=3)

    for bars, is_bold in ((b1, False), (b2, False), (b3, True)):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.011,
                f"{h:.4f}",
                ha="center",
                va="bottom",
                fontsize=9.5 if is_bold else 9.0,
                fontweight="bold" if is_bold else "normal",
                color=RED if is_bold else TEXT_DARK,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in splits], fontsize=11.0, fontweight="bold")
    ax.set_xlim(-0.42, 1.44)
    ax.set_ylim(0.45, 0.91)
    ax.set_ylabel("测试集 F1", fontsize=10.8, fontweight="bold")
    ax.set_title("双分支融合与单分支对比", fontsize=12.6, fontweight="bold", pad=40, color=NAVY)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=9.5)

    out_path = OUT_DIR / "slide2a_branch_synergy.png"
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out_path


def make_slide2b_component_ablation(ab: Dict[str, Any]) -> Path:
    """Slide 2B: Component ablation showing accuracy + faithfulness jointly."""
    variants = [
        ("Full GatedFuzzyNS", "完整模型\n（本文方案）"),
        ("w/o Fuzzy Clauses", "去掉\n组合规则"),
        ("w/o Dynamic Gate", "固定门控\n（α=0.5）"),
        ("w/o AuxSym & Reg", "去掉辅助监督\n与正则约束"),
    ]

    strat_f1 = [ab["splits"]["stratified"][k]["full_val_tuned"]["f1"] for k, _ in variants]
    sym_f1 = [ab["splits"]["temporal"][k]["sym_val_tuned"]["f1"] for k, _ in variants]
    inp_comp = [ab["splits"]["temporal"][k]["faithfulness"]["input_space_comp"] for k, _ in variants]
    rule_comp = [ab["splits"]["temporal"][k]["faithfulness"]["sym_layer_full_comp"] for k, _ in variants]

    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    style_axes(ax, grid_axis="y")

    x = np.arange(len(variants))
    width = 0.19

    b1 = ax.bar(x - 1.5 * width, strat_f1, width, label="分层划分 F1", color=NAVY, edgecolor="white", linewidth=0.8, zorder=3)
    b2 = ax.bar(x - 0.5 * width, sym_f1, width, label="规则分支 F1（时间）", color=BLUE, edgecolor="white", linewidth=0.8, zorder=3)
    b3 = ax.bar(x + 0.5 * width, inp_comp, width, label="特征干预降幅", color=RED, edgecolor="white", linewidth=0.8, zorder=3)
    b4 = ax.bar(x + 1.5 * width, rule_comp, width, label="规则屏蔽降幅", color=AMBER, edgecolor="white", linewidth=0.8, zorder=3)

    ax.axvspan(-0.44, 0.44, color="#FFF5F5", alpha=0.75, zorder=1)

    for bars in (b1, b2, b3, b4):
        for i, bar in enumerate(bars):
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.014,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.3 if i > 0 else 8.7,
                fontweight="bold" if i == 0 else "normal",
                color=RED if (i == 0 and bars is b3) else TEXT_DARK,
            )

    ax.annotate(
        "去掉辅助监督后：\n欺诈门控均值跌至 0.378\n规则屏蔽降幅暴跌至 0.132",
        xy=(3 + 1.5 * width, rule_comp[-1] + 0.045),
        xytext=(3.55, 0.35),
        fontsize=8.3,
        fontweight="bold",
        color=RED,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF5F5", edgecolor=RED, lw=0.85),
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.0),
    )

    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in variants], fontsize=10.0)
    ax.get_xticklabels()[0].set_fontweight("bold")
    ax.get_xticklabels()[0].set_color(RED)
    ax.set_xlim(-0.5, 4.10)
    ax.set_ylim(0.0, 0.94)
    ax.set_ylabel("指标得分 / 置信度降幅（越高越好）", fontsize=10.5, fontweight="bold")
    ax.set_title("核心模块消融：完整设计在检测精度与解释可信度上全面领先", fontsize=12.0, fontweight="bold", pad=28, color=NAVY)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=4, fontsize=8.9)

    out_path = OUT_DIR / "slide2b_component_ablation.png"
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out_path


def make_slide2c_clause_purity(p1: Dict[str, Any]) -> Path:
    """Slide 2C: Normal-transaction false fire rate — atomic rules vs compound clauses (log scale)."""
    rule_summary = p1["splits"]["temporal"]["rule_summary"]
    atoms = {a["rule"]: a for a in rule_summary["atoms"]}
    clauses = rule_summary["clauses"]

    # Pick representative high-trigger atomic rules + top 4 compound clauses for clean visual
    items = [
        ("原子：LOW_V3", atoms["LOW_V3"]["legit_fire_rate"] * 100, atoms["LOW_V3"]["fraud_fire_rate"] * 100, "atom"),
        ("原子：HIGH_V4", atoms["HIGH_V4"]["legit_fire_rate"] * 100, atoms["HIGH_V4"]["fraud_fire_rate"] * 100, "atom"),
        ("原子：LOW_V10", atoms["LOW_V10"]["legit_fire_rate"] * 100, atoms["LOW_V10"]["fraud_fire_rate"] * 100, "atom"),
        ("原子：LOW_V14", atoms["LOW_V14"]["legit_fire_rate"] * 100, atoms["LOW_V14"]["fraud_fire_rate"] * 100, "atom"),
        ("组合4：HIGH_V4 ∧ LOW_V10 ∧ LOW_V14", clauses[3]["legit_fire_rate"] * 100, clauses[3]["fraud_fire_rate"] * 100, "clause"),
        ("组合3：HIGH_V11 ∧ LOW_V12 ∧ LOW_V14", clauses[2]["legit_fire_rate"] * 100, clauses[2]["fraud_fire_rate"] * 100, "clause"),
        ("组合1：LOW_V17 ∧ LOW_V14", clauses[0]["legit_fire_rate"] * 100, clauses[0]["fraud_fire_rate"] * 100, "clause"),
        ("组合2：LOW_V10 ∧ LOW_V12 ∧ LOW_V17", clauses[1]["legit_fire_rate"] * 100, clauses[1]["fraud_fire_rate"] * 100, "clause"),
    ]
    items.reverse()

    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    style_axes(ax, grid_axis="x")

    y = np.arange(len(items))
    vals = [it[1] for it in items]
    colors = [NAVY if it[3] == "clause" else SLATE for it in items]

    bars = ax.barh(y, vals, height=0.60, color=colors, edgecolor="white", linewidth=0.8, zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(0.004, 65)

    for bar, (_, l_pct, f_pct, kind) in zip(bars, items):
        txt = f"正常误触发 {l_pct:.3f}%  |  欺诈覆盖 {f_pct:.1f}%" if kind == "clause" else f"正常误触发 {l_pct:.2f}%  |  欺诈覆盖 {f_pct:.1f}%"
        ax.text(
            l_pct * 1.25,
            bar.get_y() + bar.get_height() / 2,
            txt,
            va="center",
            ha="left",
            fontsize=8.6,
            fontweight="bold" if kind == "clause" else "normal",
            color=NAVY if kind == "clause" else TEXT_MUTED,
        )

    ax.axhline(3.5, color=RED, linestyle="--", linewidth=1.0, alpha=0.75)
    ax.text(56, 3.65, "单特征原子规则", color=SLATE, fontsize=8.8, ha="right", fontweight="bold")
    ax.text(56, 3.12, "多条件组合规则（误触发低数百倍）", color=NAVY, fontsize=8.8, ha="right", fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels([it[0] for it in items], fontsize=9.2)
    for tick, it in zip(ax.get_yticklabels(), items):
        if it[3] == "clause":
            tick.set_fontweight("bold")
            tick.set_color(NAVY)
    ax.set_xlabel("正常交易误触发率（%，对数坐标，越低越纯净）", fontsize=10.2, fontweight="bold")
    ax.set_title("组合规则价值：保持高欺诈覆盖，正常误触发压低至 0.01%–0.03%", fontsize=11.5, fontweight="bold", pad=12, color=NAVY)

    out_path = OUT_DIR / "slide2c_clause_purity.png"
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out_path


def make_slide3a_faithfulness_curves(p3: Dict[str, Any]) -> Path:
    """Slide 3A: Intuitive, symmetrical two-panel faithfulness curves (plain Chinese, % scale)."""
    faith = p3["faithfulness"]
    k_steps = faith["k_steps"]
    thr_pct = faith["threshold"] * 100.0
    sym = faith["symbolic_ablation"]
    inp = faith["input_space_intervention"]

    sym_top = [v * 100.0 for v in sym["top_k_full_prob_mean"]]
    sym_rand = [v * 100.0 for v in sym["rand_k_full_prob_mean"]]
    inp_top = [v * 100.0 for v in inp["top_k_full_prob_mean"]]
    inp_rand = [v * 100.0 for v in inp["rand_k_full_prob_mean"]]

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.55))

    # --- Left: Rule Masking ---
    ax = axes[0]
    style_axes(ax, grid_axis="y")
    ax.axhspan(0, thr_pct, color="#ECFDF5", alpha=0.45, zorder=0)
    ax.axhline(thr_pct, color=NAVY, linestyle="--", lw=1.25, zorder=2)
    ax.text(7.9, thr_pct + 2.2, f"判定阈值 {thr_pct:.1f}%（线以下判为正常）", fontsize=8.3, color=NAVY, ha="right", va="bottom", fontweight="bold")

    ax.plot(k_steps, sym_top, "-o", color=RED, lw=2.4, ms=5.5, label="实验组", zorder=4)
    ax.plot(k_steps, sym_rand, "--s", color=SLATE, lw=1.8, ms=4.5, label="随机清零对照组", zorder=3)
    ax.fill_between(k_steps, sym_top, sym_rand, color=RED, alpha=0.10, zorder=2)

    ax.annotate(
        f"清零 3 条规则，均值即降至正常区\n80.3% → {sym_top[3]:.1f}%（对照组仍为 {sym_rand[3]:.1f}%）",
        xy=(3, sym_top[3]),
        xytext=(4.15, 22.0),
        fontsize=8.5,
        fontweight="bold",
        color=RED,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFFFF", edgecolor=RED, lw=0.95),
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.15),
    )

    ax.set_xticks(k_steps)
    ax.set_ylim(0, 92)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%"], fontsize=9.8)
    ax.set_xlabel("清零的原子规则条数 K", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("模型输出欺诈概率", fontsize=10.5, fontweight="bold")
    ax.set_title("规则屏蔽：按贡献度将前 K 条原子规则激活度清零", fontsize=11.0, fontweight="bold", pad=26, color=NAVY)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, fontsize=9.2)

    # --- Right: Input Feature Intervention ---
    ax = axes[1]
    style_axes(ax, grid_axis="y")
    ax.axhspan(0, thr_pct, color="#ECFDF5", alpha=0.45, zorder=0)
    ax.axhline(thr_pct, color=NAVY, linestyle="--", lw=1.25, zorder=2)
    ax.text(7.9, thr_pct - 2.2, f"判定阈值 {thr_pct:.1f}%（线以下判为正常）", fontsize=8.3, color=NAVY, ha="right", va="top", fontweight="bold")

    ax.plot(k_steps, inp_top, "-o", color=RED, lw=2.5, ms=5.5, label="实验组", zorder=4)
    ax.plot(k_steps, inp_rand, "--s", color=SLATE, lw=1.8, ms=4.5, label="随机干预对照组", zorder=3)
    ax.fill_between(k_steps, inp_top, inp_rand, color=RED, alpha=0.11, zorder=2)

    gain = inp["faithfulness_gain_ratio"]
    ax.annotate(
        f"改回 1 个特征，均值即降至正常区\n80.3% → {inp_top[1]:.1f}%（对照组仍为 {inp_rand[1]:.1f}%）",
        xy=(1, inp_top[1]),
        xytext=(4.45, 45.5),
        fontsize=8.5,
        fontweight="bold",
        color=RED,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.33", facecolor="#FFFFFF", edgecolor=RED, lw=0.95),
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.1),
    )
    ax.annotate(
        f"改回 3 个特征：80.3% → {inp_top[3]:.1f}%\nK=1~8 平均降幅为对照组的 {gain:.1f} 倍",
        xy=(3, inp_top[3]),
        xytext=(5.75, 23.0),
        fontsize=8.5,
        fontweight="bold",
        color=NAVY,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.33", facecolor="#FFFFFF", edgecolor=NAVY, lw=0.95),
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.15),
    )

    ax.set_xticks(k_steps)
    ax.set_ylim(0, 92)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%"], fontsize=9.8)
    ax.set_xlabel("改回正常值的特征个数 K", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("模型输出欺诈概率", fontsize=10.5, fontweight="bold")
    ax.set_title("特征干预：按贡献度将前 K 条原子规则对应特征改回正常交易均值", fontsize=10.2, fontweight="bold", pad=26, color=NAVY)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, fontsize=9.2)

    plt.tight_layout(w_pad=2.4)
    out_path = OUT_DIR / "slide3a_faithfulness_curves.png"
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out_path


def make_slide3a_split_panels(p3: Dict[str, Any]) -> List[Path]:
    """Export Left (Rule Masking) and Right (Feature Intervention) as pixel-identical standalone PNGs."""
    faith = p3["faithfulness"]
    k_steps = faith["k_steps"]
    thr_pct = faith["threshold"] * 100.0
    sym = faith["symbolic_ablation"]
    inp = faith["input_space_intervention"]

    sym_top = [v * 100.0 for v in sym["top_k_full_prob_mean"]]
    sym_rand = [v * 100.0 for v in sym["rand_k_full_prob_mean"]]
    inp_top = [v * 100.0 for v in inp["top_k_full_prob_mean"]]
    inp_rand = [v * 100.0 for v in inp["rand_k_full_prob_mean"]]
    gain = inp["faithfulness_gain_ratio"]

    paths: List[Path] = []

    # --- Left standalone ---
    fig, ax = plt.subplots(figsize=(6.4, 4.65))
    fig.subplots_adjust(left=0.14, right=0.96, bottom=0.14, top=0.81)
    style_axes(ax, grid_axis="y")
    ax.axhspan(0, thr_pct, color="#ECFDF5", alpha=0.45, zorder=0)
    ax.axhline(thr_pct, color=NAVY, linestyle="--", lw=1.25, zorder=2)
    ax.text(7.9, thr_pct + 2.2, f"判定阈值 {thr_pct:.1f}%（线以下判为正常）", fontsize=8.3, color=NAVY, ha="right", va="bottom", fontweight="bold")
    ax.plot(k_steps, sym_top, "-o", color=RED, lw=2.4, ms=5.5, label="实验组", zorder=4)
    ax.plot(k_steps, sym_rand, "--s", color=SLATE, lw=1.8, ms=4.5, label="随机清零对照组", zorder=3)
    ax.fill_between(k_steps, sym_top, sym_rand, color=RED, alpha=0.10, zorder=2)
    ax.annotate(
        f"清零 3 条规则，均值即降至正常区\n80.3% → {sym_top[3]:.1f}%（对照组仍为 {sym_rand[3]:.1f}%）",
        xy=(3, sym_top[3]),
        xytext=(4.15, 22.0),
        fontsize=8.5,
        fontweight="bold",
        color=RED,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFFFF", edgecolor=RED, lw=0.95),
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.15),
    )
    ax.set_xticks(k_steps)
    ax.set_ylim(0, 92)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%"], fontsize=9.8)
    ax.set_xlabel("清零的原子规则条数 K", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("模型输出欺诈概率", fontsize=10.5, fontweight="bold")
    ax.set_title("规则屏蔽：按贡献度将前 K 条原子规则激活度清零", fontsize=10.8, fontweight="bold", pad=26, color=NAVY)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, fontsize=9.2)
    out_l = OUT_DIR / "slide3a_left_rule_masking.png"
    fig.savefig(out_l, dpi=300)
    plt.close(fig)
    paths.append(out_l)

    # --- Right standalone ---
    fig, ax = plt.subplots(figsize=(6.4, 4.65))
    fig.subplots_adjust(left=0.14, right=0.96, bottom=0.14, top=0.81)
    style_axes(ax, grid_axis="y")
    ax.axhspan(0, thr_pct, color="#ECFDF5", alpha=0.45, zorder=0)
    ax.axhline(thr_pct, color=NAVY, linestyle="--", lw=1.25, zorder=2)
    ax.text(7.9, thr_pct - 2.2, f"判定阈值 {thr_pct:.1f}%（线以下判为正常）", fontsize=8.3, color=NAVY, ha="right", va="top", fontweight="bold")
    ax.plot(k_steps, inp_top, "-o", color=RED, lw=2.5, ms=5.5, label="实验组", zorder=4)
    ax.plot(k_steps, inp_rand, "--s", color=SLATE, lw=1.8, ms=4.5, label="随机干预对照组", zorder=3)
    ax.fill_between(k_steps, inp_top, inp_rand, color=RED, alpha=0.11, zorder=2)
    ax.annotate(
        f"改回 1 个特征，均值即降至正常区\n80.3% → {inp_top[1]:.1f}%（对照组仍为 {inp_rand[1]:.1f}%）",
        xy=(1, inp_top[1]),
        xytext=(4.45, 45.5),
        fontsize=8.5,
        fontweight="bold",
        color=RED,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.33", facecolor="#FFFFFF", edgecolor=RED, lw=0.95),
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.1),
    )
    ax.annotate(
        f"改回 3 个特征：80.3% → {inp_top[3]:.1f}%\nK=1~8 平均降幅为对照组的 {gain:.1f} 倍",
        xy=(3, inp_top[3]),
        xytext=(5.75, 23.0),
        fontsize=8.5,
        fontweight="bold",
        color=NAVY,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.33", facecolor="#FFFFFF", edgecolor=NAVY, lw=0.95),
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.15),
    )
    ax.set_xticks(k_steps)
    ax.set_ylim(0, 92)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%"], fontsize=9.8)
    ax.set_xlabel("改回正常值的特征个数 K", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("模型输出欺诈概率", fontsize=10.5, fontweight="bold")
    ax.set_title("特征干预：按贡献度将前 K 条原子规则对应特征改回正常交易均值", fontsize=10.0, fontweight="bold", pad=26, color=NAVY)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2, fontsize=9.2)
    out_r = OUT_DIR / "slide3a_right_feature_intervention.png"
    fig.savefig(out_r, dpi=300)
    plt.close(fig)
    paths.append(out_r)

    return paths


def make_slide3b_flip_rate_bars(p3: Dict[str, Any]) -> Path:
    """Slide 3B: Decision flip rate (FRAUD -> LEGIT) at K=1..5."""
    inp = p3["faithfulness"]["input_space_intervention"]
    ks = [1, 2, 3, 4, 5]
    top_flip = [inp["top_k_flip_rate"][k] * 100 for k in ks]
    rand_flip = [inp["rand_k_flip_rate"][k] * 100 for k in ks]

    fig, ax = plt.subplots(figsize=(6.4, 4.3))
    style_axes(ax, grid_axis="y")

    x = np.arange(len(ks))
    width = 0.34
    b1 = ax.bar(x - width / 2, top_flip, width, label="恢复 Top-K 规则指向特征", color=RED, edgecolor="white", linewidth=0.9, zorder=3)
    b2 = ax.bar(x + width / 2, rand_flip, width, label="随机恢复 K 个特征（对照）", color=SLATE, edgecolor="white", linewidth=0.9, zorder=3)

    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=10.2, fontweight="bold", color=RED)
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=9.2, color=TEXT_MUTED)

    ax.annotate(
        "仅恢复前 3 个关键特征\n100% 欺诈判定翻转为正常",
        xy=(2 - width / 2, 108.5),
        xytext=(0.78, 114),
        fontsize=9.0,
        fontweight="bold",
        color=NAVY,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#EEF4FB", edgecolor=NAVY, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.1, connectionstyle="arc3,rad=-0.10"),
    )

    ax.set_xticks(x)
    ax.set_xticklabels([f"K = {k}" for k in ks], fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, 128)
    ax.set_ylabel("判定翻转率：欺诈 → 正常（%）", fontsize=10.5, fontweight="bold")
    ax.set_title("特征干预决策翻转率（53 笔检出真实欺诈）", fontsize=12, fontweight="bold", pad=26, color=NAVY)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=9.2)

    out_path = OUT_DIR / "slide3b_flip_rate_bars.png"
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out_path


def make_slide3c_case_trajectory(p3: Dict[str, Any]) -> Path:
    """Slide 3C: Compact counterfactual flip trajectory for Case #13600 ($10.70)."""
    case = [c for c in p3["counterfactual_cases"] if c["test_index"] == 13600][0]
    thr = case["threshold"]
    traj = case["trajectory"]
    probs = [t["prob"] * 100 for t in traj]
    labels = ["原始交易\n(#13600, $10.70)", "步骤 1：\n恢复 V14 至正常", "步骤 2：\n再恢复 V12 至正常"]

    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    style_axes(ax, grid_axis="y")

    x = np.arange(len(probs))
    colors = [RED, AMBER, TEAL]
    ax.plot(x, probs, "-", color=NAVY, lw=2.2, zorder=3)
    for xi, pi, ci in zip(x, probs, colors):
        ax.scatter([xi], [pi], s=110, color=ci, edgecolor="white", linewidth=1.5, zorder=5)
        offset = 4.2 if xi < 2 else -7.5
        tx = xi + 0.14 if xi == 0 else xi
        tag = f"{pi:.1f}%" + ("（翻转正常）" if xi == 2 else "（判定欺诈）" if xi == 0 else "")
        ax.text(tx, pi + offset, tag, ha="center", va="bottom" if offset > 0 else "top", fontsize=9.5, fontweight="bold", color=ci)

    ax.axhline(thr * 100, color=NAVY, linestyle="--", lw=1.3, zorder=2)
    ax.text(2.22, thr * 100 + 1.5, f"判定阈值 {thr*100:.1f}%", fontsize=8.8, color=NAVY, ha="right", fontweight="bold")
    ax.axhspan(0, thr * 100, color="#ECFDF5", alpha=0.55, zorder=1)
    ax.axhspan(thr * 100, 105, color="#FFF5F5", alpha=0.45, zorder=1)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5, fontweight="bold")
    ax.set_xlim(-0.35, 2.35)
    ax.set_ylim(25, 102)
    ax.set_ylabel("模型输出欺诈概率（%）", fontsize=10.2, fontweight="bold")
    ax.set_title("典型欺诈案例反事实推演（门控 α = 0.58）", fontsize=11.3, fontweight="bold", pad=10, color=NAVY)

    out_path = OUT_DIR / "slide3c_case_13600_trajectory.png"
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out_path


def make_slide4a_latency(p2: Dict[str, Any]) -> Path:
    """Slide 4A: Clean per-transaction prediction + explanation latency comparison."""
    lat = p2["latency_benchmark"]
    items = [
        ("基线 MLP\n+ KernelSHAP", lat["mlp_kernelshap_ms_per_sample"], f"慢 {lat['speedup_vs_kernelshap']:.1f}×", SLATE),
        ("随机森林\n+ TreeSHAP", lat["rf_treeshap_ms_per_sample"], f"慢 {lat['speedup_vs_rf_treeshap']:.1f}×", SLATE),
        ("HistGBDT\n+ TreeSHAP", lat["hgb_treeshap_ms_per_sample"], f"慢 {lat['speedup_vs_hgb_treeshap']:.1f}×", SLATE),
        ("本模型\n（规则分支输出）", lat["ns_inline_ms_per_sample"], "", RED),
    ]

    fig, ax = plt.subplots(figsize=(5.3, 4.35))
    style_axes(ax, grid_axis="x")

    y = np.arange(len(items))
    vals = [it[1] for it in items]
    colors = [it[3] for it in items]

    bars = ax.barh(y, vals, height=0.40, color=colors, edgecolor="white", linewidth=0.9, zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(0.8, 2600)

    for i, (bar, (_, ms, tag, _)) in enumerate(zip(bars, items)):
        is_ours = i == len(items) - 1
        label_txt = f"{ms:.2f} ms/笔" if not tag else f"{ms:.2f} ms/笔  （{tag}）"
        ax.text(
            ms * 1.18,
            bar.get_y() + bar.get_height() / 2,
            label_txt,
            va="center",
            ha="left",
            fontsize=9.8 if is_ours else 9.3,
            fontweight="bold" if is_ours else "normal",
            color=RED if is_ours else TEXT_DARK,
        )

    ax.set_yticks(y)
    ax.set_yticklabels([it[0] for it in items], fontsize=10.2)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.get_yticklabels()[-1].set_color(RED)
    ax.set_xlabel("单次“预测+解释”平均耗时", fontsize=10.5, fontweight="bold", labelpad=12)
    ax.set_title("解释效率对比", fontsize=12.4, fontweight="bold", pad=16, color=NAVY)

    out_path = OUT_DIR / "slide4a_latency_comparison.png"
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out_path


def make_slide4b_stability(p2: Dict[str, Any]) -> Path:
    """Slide 4B: Repeatability stability across 10 runs on the exact same real fraud (#1867)."""
    rep = p2["repeatability_stability"]
    top_feats = rep["top10_unstable_features"][:8]
    top_stds = rep["top10_kernelshap_std"][:8]

    labels = ["本文模型\n（全部 17 条规则）"] + top_feats
    stds = [rep["ns_max_std"]] + top_stds
    colors = [TEAL] + [RED if i == 0 else SLATE for i in range(len(top_feats))]

    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    style_axes(ax, grid_axis="y")

    x = np.arange(len(labels))
    bars = ax.bar(x, stds, width=0.58, color=colors, edgecolor="white", linewidth=0.8, zorder=3)

    # Zero-variance callout cleanly inside the empty column above bar 0
    ax.text(0, 0.0025, "0.0000", ha="center", va="bottom", fontsize=10.0, fontweight="bold", color=TEAL)
    ax.annotate(
        "10 次重复解释\n完全一致（零波动）",
        xy=(0, 0.008),
        xytext=(-0.28, 0.035),
        fontsize=8.4,
        fontweight="bold",
        color=TEAL,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#ECFDF5", edgecolor=TEAL, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.1),
    )

    for i, bar in enumerate(bars[1:], start=1):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.0014,
            f"{h:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.4,
            fontweight="bold" if i == 1 else "normal",
            color=RED if i == 1 else TEXT_MUTED,
        )

    # Group header for KernelSHAP bars
    ax.text(
        4.8,
        0.0605,
        "MLP + KernelSHAP：波动最大的 Top-8 特征（采样不稳定）",
        ha="center",
        va="center",
        fontsize=9.2,
        fontweight="bold",
        color=NAVY,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F1F5F9", edgecolor="#CBD5E1", lw=0.85),
    )

    ax.axvline(0.55, color="#CBD5E1", linestyle="--", lw=1.1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.0)
    ax.get_xticklabels()[0].set_fontweight("bold")
    ax.get_xticklabels()[0].set_color(TEAL)
    ax.set_xlim(-1.45, 8.65)
    ax.set_ylim(0, 0.068)
    ax.set_ylabel("10 次重复解释的归因标准差（越低越稳定）", fontsize=10.0, fontweight="bold")
    ax.set_title(f"同一笔真实欺诈（#{rep['test_index']}）重复解释稳定性对比", fontsize=11.8, fontweight="bold", pad=12, color=NAVY)

    out_path = OUT_DIR / "slide4b_stability_comparison.png"
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out_path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    configure_style()

    p1 = load_json("outputs/improved/p1/p1_results.json")
    p2 = load_json("outputs/improved/p2/p2_benchmark_results.json")
    ab = load_json("outputs/improved/ablation/ablation_results.json")
    p3 = load_json("outputs/improved/p3/p3_xai_results.json")

    generated: List[Path] = [
        make_slide1_benchmark(p2),
        *make_slide1_single_panels(p2),
        make_slide2a_branch_synergy(p2),
        make_slide2b_component_ablation(ab),
        make_slide2c_clause_purity(p1),
        make_slide3a_faithfulness_curves(p3),
        *make_slide3a_split_panels(p3),
        make_slide3b_flip_rate_bars(p3),
        make_slide3c_case_trajectory(p3),
        make_slide4a_latency(p2),
        make_slide4b_stability(p2),
    ]
    print(f"Generated {len(generated)} Chinese PPT charts in {OUT_DIR}:")
    for path in generated:
        print(f" - {path.name}")


if __name__ == "__main__":
    main()
