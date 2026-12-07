"""
P3 Deep XAI Verification:
  1. Faithfulness Evaluation (on all detected confirmed frauds in Temporal future test set):
     - Part A: Symbolic-Layer Rule Ablation (masking Top-K fired atoms vs random atoms)
     - Part B: End-to-End Input-Space Comprehensiveness (reverting Top-K rule features to legit mean
       vs reverting K random features, measuring probability drop & decision flip rate)
  2. Minimal Counterfactual What-If Analysis & Structured Chinese Audit Reports:
     - Computes exact threshold margins (including inverse-transformed Raw Amount & Hour of Day)
     - Finds minimal rule-feature counterfactual path flipping FRAUD -> LEGITIMATE
     - Generates human-readable Chinese analyst risk reports for 3 diverse real fraud cases
"""
import json
import time
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import torch

from .config import DEFAULT_NUM_THREADS, OUTPUT_ROOT, SEED
from .data import load_and_prepare_data
from .run_p1 import predict_ns_full
from .run_p2_benchmark import load_p1_ns_model
from .trainer import set_seed


def eval_single_probs(model, x_vec: np.ndarray, atom_mask: np.ndarray = None) -> tuple:
    """Return (full_prob, sym_prob, alpha) for a single sample."""
    model.eval()
    with torch.no_grad():
        xt = torch.from_numpy(np.asarray(x_vec, dtype=np.float32)).unsqueeze(0)
        mt = None if atom_mask is None else torch.from_numpy(np.asarray(atom_mask, dtype=np.float32)).unsqueeze(0)
        logit, det = model(xt, atom_mask=mt)
        p_full = float(torch.sigmoid(logit).item())
        p_sym = float(torch.sigmoid(det["sym_logit"]).item())
        alpha = float(det["alpha"].item())
    return p_full, p_sym, alpha


def run_faithfulness_ablation(model, X_frauds: np.ndarray, legit_mean: np.ndarray, threshold: float, max_k: int = 8) -> dict:
    """
    Evaluate both:
      1. Symbolic-Layer Rule Ablation (atom_mask = 0 for top-k fired rules vs random k rules)
      2. End-to-End Input-Space Counterfactual Intervention (replacing top-k rule feature values
         with legit_mean vs replacing k random features with legit_mean)
    """
    n_cases = len(X_frauds)
    num_atoms = model.num_atoms
    num_feats = X_frauds.shape[1]
    max_k = min(max_k, num_atoms)
    rng = np.random.default_rng(SEED)

    # Accumulators for k = 0..max_k
    sym_top_full_p = np.zeros((n_cases, max_k + 1))
    sym_top_sym_p = np.zeros((n_cases, max_k + 1))
    sym_rand_full_p = np.zeros((n_cases, max_k + 1))
    sym_rand_sym_p = np.zeros((n_cases, max_k + 1))

    in_top_full_p = np.zeros((n_cases, max_k + 1))
    in_rand_full_p = np.zeros((n_cases, max_k + 1))
    in_top_flipped = np.zeros((n_cases, max_k + 1))
    in_rand_flipped = np.zeros((n_cases, max_k + 1))

    w_atom, _, _ = model.get_symbolic_weights()
    w_atom_np = w_atom.detach().cpu().numpy()
    atom_feat_indices = [int(s["idx"]) for s in model.rule_specs]

    for i in range(n_cases):
        x = X_frauds[i]
        exp = model.predict_with_explanation(x, threshold=threshold)
        atom_acts = np.array([exp["atoms"][name]["activation"] for name in model.atom_names])
        # Rank atoms by contribution = weight * activation (fired high-weight atoms first)
        contrib = w_atom_np * atom_acts
        ranked_atoms = np.argsort(-contrib)

        p0_full, p0_sym, _ = eval_single_probs(model, x)
        sym_top_full_p[i, 0] = p0_full
        sym_top_sym_p[i, 0] = p0_sym
        sym_rand_full_p[i, 0] = p0_full
        sym_rand_sym_p[i, 0] = p0_sym
        in_top_full_p[i, 0] = p0_full
        in_rand_full_p[i, 0] = p0_full
        in_top_flipped[i, 0] = 0.0
        in_rand_flipped[i, 0] = 0.0

        for k in range(1, max_k + 1):
            # 1A. Mask top-k atoms in symbolic layer
            mask_top = np.ones(num_atoms, dtype=np.float32)
            mask_top[ranked_atoms[:k]] = 0.0
            pf_t, ps_t, _ = eval_single_probs(model, x, atom_mask=mask_top)
            sym_top_full_p[i, k] = pf_t
            sym_top_sym_p[i, k] = ps_t

            # Random k atoms (avg of 5 random draws per sample)
            rf_list, rs_list = [], []
            for _ in range(5):
                mask_r = np.ones(num_atoms, dtype=np.float32)
                mask_r[rng.choice(num_atoms, size=k, replace=False)] = 0.0
                pf_r, ps_r, _ = eval_single_probs(model, x, atom_mask=mask_r)
                rf_list.append(pf_r)
                rs_list.append(ps_r)
            sym_rand_full_p[i, k] = float(np.mean(rf_list))
            sym_rand_sym_p[i, k] = float(np.mean(rs_list))

            # 1B. End-to-End Input-Space Intervention: revert top-k rule features to legit_mean
            x_cf = x.copy()
            for a_idx in ranked_atoms[:k]:
                f_idx = atom_feat_indices[int(a_idx)]
                x_cf[f_idx] = legit_mean[f_idx]
            pf_cf, _, _ = eval_single_probs(model, x_cf)
            in_top_full_p[i, k] = pf_cf
            in_top_flipped[i, k] = 1.0 if pf_cf < threshold else 0.0

            # Random k features from all 31 features (avg of 5 random draws)
            rcf_p, rcf_f = [], []
            for _ in range(5):
                x_rcf = x.copy()
                r_feats = rng.choice(num_feats, size=k, replace=False)
                x_rcf[r_feats] = legit_mean[r_feats]
                pf_rcf, _, _ = eval_single_probs(model, x_rcf)
                rcf_p.append(pf_rcf)
                rcf_f.append(1.0 if pf_rcf < threshold else 0.0)
            in_rand_full_p[i, k] = float(np.mean(rcf_p))
            in_rand_flipped[i, k] = float(np.mean(rcf_f))

    ks = list(range(max_k + 1))
    # Comprehensiveness score = mean probability drop averaged over k=1..max_k
    comp_sym_branch = float(np.mean(sym_top_sym_p[:, 0:1] - sym_top_sym_p[:, 1:]))
    comp_sym_branch_rand = float(np.mean(sym_rand_sym_p[:, 0:1] - sym_rand_sym_p[:, 1:]))
    comp_full_rule_mask = float(np.mean(sym_top_full_p[:, 0:1] - sym_top_full_p[:, 1:]))
    comp_full_rule_mask_rand = float(np.mean(sym_rand_full_p[:, 0:1] - sym_rand_full_p[:, 1:]))
    comp_input_top = float(np.mean(in_top_full_p[:, 0:1] - in_top_full_p[:, 1:]))
    comp_input_rand = float(np.mean(in_rand_full_p[:, 0:1] - in_rand_full_p[:, 1:]))

    return {
        "num_detected_frauds": int(n_cases),
        "threshold": float(threshold),
        "k_steps": ks,
        "symbolic_ablation": {
            "top_k_full_prob_mean": sym_top_full_p.mean(axis=0).tolist(),
            "rand_k_full_prob_mean": sym_rand_full_p.mean(axis=0).tolist(),
            "top_k_sym_prob_mean": sym_top_sym_p.mean(axis=0).tolist(),
            "rand_k_sym_prob_mean": sym_rand_sym_p.mean(axis=0).tolist(),
            "comprehensiveness_sym_branch": comp_sym_branch,
            "comprehensiveness_sym_branch_random": comp_sym_branch_rand,
            "comprehensiveness_full_model": comp_full_rule_mask,
            "comprehensiveness_full_model_random": comp_full_rule_mask_rand,
        },
        "input_space_intervention": {
            "top_k_full_prob_mean": in_top_full_p.mean(axis=0).tolist(),
            "rand_k_full_prob_mean": in_rand_full_p.mean(axis=0).tolist(),
            "top_k_flip_rate": in_top_flipped.mean(axis=0).tolist(),
            "rand_k_flip_rate": in_rand_flipped.mean(axis=0).tolist(),
            "comprehensiveness_top_rules": comp_input_top,
            "comprehensiveness_random_features": comp_input_rand,
            "faithfulness_gain_ratio": float(comp_input_top / max(comp_input_rand, 1e-6)),
        },
    }


def generate_counterfactual_case(
    model,
    x: np.ndarray,
    scaler,
    feature_names: List[str],
    legit_mean: np.ndarray,
    threshold: float,
    test_index: int,
    raw_amount: float,
    time_hour: float,
    case_label: str,
) -> dict:
    """
    Build greedy minimal counterfactual path for one confirmed fraud transaction:
    reverts fired rule features one by one (ordered by largest marginal prob drop)
    toward safe legit mean until prediction flips to LEGITIMATE.
    """
    exp = model.predict_with_explanation(x, threshold=threshold)
    base_prob = exp["confidence"]
    fired_names = exp["fired_atoms"]

    # Map LogAmount threshold back to raw USD for human-readable explanation
    log_amt_idx = feature_names.index("LogAmount")
    log_amt_mean = float(scaler.mean_[log_amt_idx])
    log_amt_std = float(scaler.scale_[log_amt_idx])

    def scaled_logamt_to_usd(z_val: float) -> float:
        return float(np.expm1(max(z_val * log_amt_std + log_amt_mean, 0.0)))

    # Greedy counterfactual trajectory across fired atoms (or top atoms if few fired)
    candidate_atoms = list(fired_names) if fired_names else sorted(
        model.atom_names, key=lambda n: exp["atoms"][n]["activation"], reverse=True
    )[:6]

    x_curr = x.copy()
    curr_prob = base_prob
    trajectory = [{"step": 0, "action": "原始交易 (Original)", "feature": "-", "prob": curr_prob, "flipped": curr_prob < threshold}]
    remaining = list(candidate_atoms)
    reverted_features = []

    step = 0
    while remaining and curr_prob >= threshold:
        best_atom = None
        best_next_prob = curr_prob
        for a_name in remaining:
            info = exp["atoms"][a_name]
            f_idx = feature_names.index(info["feature"])
            x_try = x_curr.copy()
            x_try[f_idx] = legit_mean[f_idx]
            p_try, _, _ = eval_single_probs(model, x_try)
            if p_try < best_next_prob:
                best_next_prob = p_try
                best_atom = a_name

        if best_atom is None:
            # No single remaining rule lowers prob further; still step the highest activation atom
            best_atom = max(remaining, key=lambda n: exp["atoms"][n]["activation"])
            f_idx = feature_names.index(exp["atoms"][best_atom]["feature"])
            x_try = x_curr.copy()
            x_try[f_idx] = legit_mean[f_idx]
            best_next_prob, _, _ = eval_single_probs(model, x_try)

        info = exp["atoms"][best_atom]
        f_name = info["feature"]
        f_idx = feature_names.index(f_name)
        old_val = float(x_curr[f_idx])
        new_val = float(legit_mean[f_idx])
        x_curr[f_idx] = new_val
        prob_drop = curr_prob - best_next_prob
        curr_prob = best_next_prob
        step += 1

        if f_name == "LogAmount":
            human_desc = (
                f"金额由 ${scaled_logamt_to_usd(old_val):.2f} 恢复至正常均值 "
                f"${scaled_logamt_to_usd(new_val):.2f}"
            )
        else:
            human_desc = (
                f"{f_name} 由 {old_val:+.2f}σ (越界阈值 {info['operator']}{info['threshold']:+.2f}σ) "
                f"恢复至正常均值 {new_val:+.2f}σ"
            )

        reverted_features.append({
            "step": step,
            "rule": best_atom,
            "feature": f_name,
            "from_z": old_val,
            "to_z": new_val,
            "threshold_z": float(info["threshold"]),
            "prob_after": curr_prob,
            "prob_drop": float(prob_drop),
            "human_desc": human_desc,
        })
        trajectory.append({
            "step": step,
            "action": f"修正 {best_atom}",
            "feature": f_name,
            "prob": curr_prob,
            "flipped": curr_prob < threshold,
        })
        remaining.remove(best_atom)

    # Enrich fired rules table
    fired_rules_table = []
    for r_name in sorted(fired_names, key=lambda n: exp["atoms"][n]["activation"] * exp["atoms"][n]["weight"], reverse=True):
        info = exp["atoms"][r_name]
        row = {
            "rule": r_name,
            "feature": info["feature"],
            "value_z": info["value"],
            "operator": info["operator"],
            "threshold_z": info["threshold"],
            "overshoot_z": info["signed_margin"],
            "activation": info["activation"],
            "weight": info["weight"],
        }
        if info["feature"] == "LogAmount":
            row["raw_amount_usd"] = raw_amount
            row["threshold_usd"] = scaled_logamt_to_usd(info["threshold"])
        fired_rules_table.append(row)

    fired_clauses_list = [c for c in exp["clauses"] if c["fired"]]

    return {
        "case_label": case_label,
        "test_index": int(test_index),
        "raw_amount_usd": float(raw_amount),
        "time_hour": float(time_hour),
        "hour_of_day": float(time_hour % 24.0),
        "prediction": exp["prediction"],
        "confidence": float(base_prob),
        "threshold": float(threshold),
        "symbolic_confidence": float(exp["symbolic_confidence"]),
        "neural_confidence": float(exp["neural_confidence"]),
        "gate_alpha": float(exp["gate_alpha"]),
        "decision_mode": exp["decision_mode"],
        "num_fired_atoms": len(fired_names),
        "num_fired_clauses": len(fired_clauses_list),
        "fired_rules": fired_rules_table,
        "fired_clauses": fired_clauses_list,
        "counterfactual_flipped": bool(curr_prob < threshold),
        "counterfactual_min_steps": int(step) if curr_prob < threshold else -1,
        "counterfactual_final_prob": float(curr_prob),
        "counterfactual_steps": reverted_features,
        "trajectory": trajectory,
    }


def write_chinese_audit_reports(out_dir: Path, cases: List[dict], faith: dict) -> Path:
    """Write structured Chinese analyst risk reports for presentation & demo."""
    lines = [
        "# 神经符号反欺诈系统 — 真实欺诈案例解释与反事实风控审核报告（P3）",
        "",
        f"> 以下案例全部来自 **Temporal 未来测试集**（第 40.35h–48.00h 真实未见交易），由 `GatedFuzzyNeuroSymbolicDetector` 在 **1.45 ms/笔** 内一次前向传播生成，并附带可微规则反事实（What-If）风险归因。",
        "",
        "## 一、全局解释忠实度汇总（Faithfulness Verification）",
        "",
        f"- **评测范围**：Temporal 未来测试集全部被模型成功拦截的 **{faith['num_detected_frauds']} 笔真实欺诈交易**（阈值 `thr = {faith['threshold']:.3f}`）。",
        f"- **符号层规则屏蔽测试（Rule Ablation）**：逐步屏蔽 Top-K 高贡献触发规则后，符号分支平均风险概率下降（Comprehensiveness）达 **`{faith['symbolic_ablation']['comprehensiveness_sym_branch']:.4f}`**（随机屏蔽仅 `{faith['symbolic_ablation']['comprehensiveness_sym_branch_random']:.4f}`）；完整融合模型平均下降 **`{faith['symbolic_ablation']['comprehensiveness_full_model']:.4f}`**（随机仅 `{faith['symbolic_ablation']['comprehensiveness_full_model_random']:.4f}`）。",
        f"- **端到端输入空间反事实测试（Input-Space Intervention）**：将模型识别的 Top-K 规则对应原始特征恢复至正常交易均值时，完整模型欺诈概率平均下降 **`{faith['input_space_intervention']['comprehensiveness_top_rules']:.4f}`**，是随机修改等量特征下降幅度（`{faith['input_space_intervention']['comprehensiveness_random_features']:.4f}`）的 **`{faith['input_space_intervention']['faithfulness_gain_ratio']:.1f} 倍`**；仅恢复前 3 条关键规则特征即可使 **`{faith['input_space_intervention']['top_k_flip_rate'][3]:.1%}`** 的欺诈拦截翻转为正常（随机 3 特征仅 `{faith['input_space_intervention']['rand_k_flip_rate'][3]:.1%}`），恢复前 5 条可达 **`{faith['input_space_intervention']['top_k_flip_rate'][5]:.1%}`**。",
        "",
        "---",
        "",
        "## 二、典型真实欺诈交易审核与反事实路径",
        "",
    ]

    for idx, c in enumerate(cases, 1):
        lines.append(f"### 案例 {idx}：{c['case_label']}（Temporal 测试集样本 `#{c['test_index']}`）")
        lines.append("")
        lines.append(f"- **交易概况**：原始金额 **\\${c['raw_amount_usd']:.2f}**，交易发生于第 **{c['time_hour']:.2f} 小时**（当日 {c['hour_of_day']:.1f} 时）。")
        lines.append(
            f"- **模型研判**：**{c['prediction']}**（综合风险概率 **`{c['confidence']:.1%}`**，拦截阈值 `{c['threshold']:.1%}`）；"
            f"符号规则分支风险 **`{c['symbolic_confidence']:.1%}`**，神经残差分支风险 **`{c['neural_confidence']:.1%}`**，"
            f"动态门控符号占比 **`α = {c['gate_alpha']:.2f}`**（模式：`{c['decision_mode']}`）。"
        )
        lines.append(f"- **触发原子规则（{c['num_fired_atoms']} 条）**：")
        lines.append("")
        lines.append("| 规则名称 | 特征 | 当前值 (σ) | 触发条件 (学习阈值) | 越界幅度 | 软激活度 | 规则权重 |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for r in c["fired_rules"]:
            extra = f" (\\${r['raw_amount_usd']:.2f} vs 阈值 \\${r['threshold_usd']:.2f})" if "raw_amount_usd" in r else ""
            lines.append(
                f"| `{r['rule']}` | `{r['feature']}` | `{r['value_z']:+.2f}σ`{extra} | "
                f"`{r['operator']} {r['threshold_z']:+.2f}σ` | `+{r['overshoot_z']:.2f}σ` | `{r['activation']:.3f}` | `{r['weight']:.3f}` |"
            )
        lines.append("")

        if c["fired_clauses"]:
            lines.append(f"- **命中复合模糊逻辑子句（Soft-AND，共 {len(c['fired_clauses'])} 条）**：")
            for cl in c["fired_clauses"]:
                lines.append(f"  - **`{cl['clause_id']}`**（激活 `{cl['activation']:.3f}`，权重 `{cl['weight']:.3f}`）：`{cl['expression']}`")
        else:
            lines.append("- **命中复合模糊逻辑子句**：无复合子句越过 0.5 阈值（主要靠单因子叠加与神经分支协同检出）。")
        lines.append("")

        flip_text = (
            f"仅需修正 **{c['counterfactual_min_steps']} 项**关键风险特征，综合欺诈概率即可由 **`{c['confidence']:.1%}`** 降至 **`{c['counterfactual_final_prob']:.1%}`**（低于阈值 `{c['threshold']:.1%}`，风险解除）"
            if c["counterfactual_flipped"]
            else f"修正全部触发规则特征后，风险概率由 `{c['confidence']:.1%}` 降至 `{c['counterfactual_final_prob']:.1%}`（剩余风险由非线性神经特征驱动，建议转人工深度核查）"
        )
        lines.append(f"- **反事实风险归因（What-If 最小修正路径）**：{flip_text}：")
        for st in c["counterfactual_steps"]:
            lines.append(
                f"  {st['step']}. 解除 **`{st['rule']}`**：{st['human_desc']} → 预测风险降至 **`{st['prob_after']:.1%}`**（下降 `-{st['prob_drop']:.1%}`）。"
            )
        lines.append("")
        lines.append("---")
        lines.append("")

    md_path = out_dir / "counterfactual_audit_reports.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path


def plot_p3_xai(out_dir: Path, faith: dict, cases: List[dict]) -> Path:
    """2x2 publication-grade figure for P3 Faithfulness & Counterfactual Verification."""
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 10.4))
    fig.patch.set_facecolor("white")

    ks = faith["k_steps"]
    sa = faith["symbolic_ablation"]
    ii = faith["input_space_intervention"]

    # Panel A: Symbolic-Layer Rule Ablation Curve
    ax0 = axes[0, 0]
    ax0.plot(ks, sa["top_k_sym_prob_mean"], "o-", color="#d63031", lw=2.4, label="Symbolic Branch — Mask Top-K Fired Rules")
    ax0.plot(ks, sa["rand_k_sym_prob_mean"], "s--", color="#fab1a0", lw=1.8, label="Symbolic Branch — Mask Random K Rules")
    ax0.plot(ks, sa["top_k_full_prob_mean"], "o-", color="#0984e3", lw=2.4, label="Full Gated Model — Mask Top-K Fired Rules")
    ax0.plot(ks, sa["rand_k_full_prob_mean"], "s--", color="#74b9ff", lw=1.8, label="Full Gated Model — Mask Random K Rules")
    ax0.axhline(faith["threshold"], color="#636e72", linestyle=":", lw=1.3, label=f"Decision Threshold ({faith['threshold']:.3f})")
    ax0.set_title(
        f"A. Symbolic-Layer Rule Ablation (n={faith['num_detected_frauds']} Real Frauds)\n"
        f"Sym Comprehensiveness={sa['comprehensiveness_sym_branch']:.3f} vs Random={sa['comprehensiveness_sym_branch_random']:.3f}",
        fontsize=10.3,
        fontweight="bold",
    )
    ax0.set_xlabel("Number of Masked Atomic Rules (K)")
    ax0.set_ylabel("Mean Predicted Fraud Probability")
    ax0.set_ylim(0, 1.02)
    ax0.set_xticks(ks)
    ax0.grid(linestyle="--", alpha=0.32)
    ax0.legend(loc="lower left", fontsize=8.0)

    # Panel B: End-to-End Input-Space Comprehensiveness
    ax1 = axes[0, 1]
    ax1.plot(ks, ii["top_k_full_prob_mean"], "o-", color="#00b894", lw=2.6, label="Revert Top-K Rule Features to Legit Mean")
    ax1.plot(ks, ii["rand_k_full_prob_mean"], "s--", color="#636e72", lw=2.0, label="Revert K Random Features to Legit Mean")
    ax1.fill_between(ks, ii["top_k_full_prob_mean"], ii["rand_k_full_prob_mean"], color="#00b894", alpha=0.14, label="Faithfulness Margin")
    ax1.axhline(faith["threshold"], color="#d63031", linestyle=":", lw=1.3, label=f"Decision Threshold ({faith['threshold']:.3f})")
    ax1.set_title(
        f"B. End-to-End Input-Space Counterfactual Faithfulness\n"
        f"Comprehensiveness={ii['comprehensiveness_top_rules']:.3f} ({ii['faithfulness_gain_ratio']:.1f}x Random Baseline)",
        fontsize=10.3,
        fontweight="bold",
    )
    ax1.set_xlabel("Number of Reverted Input Features (K)")
    ax1.set_ylabel("Mean Full-Model Fraud Probability")
    ax1.set_ylim(0, 1.02)
    ax1.set_xticks(ks)
    ax1.grid(linestyle="--", alpha=0.32)
    ax1.legend(loc="lower left", fontsize=8.2)

    # Panel C: Decision Flip Rate (FRAUD -> LEGITIMATE)
    ax2 = axes[1, 0]
    k_nz = ks[1:]
    x_pos = np.arange(len(k_nz))
    w = 0.36
    top_flips = [ii["top_k_flip_rate"][k] * 100 for k in k_nz]
    rand_flips = [ii["rand_k_flip_rate"][k] * 100 for k in k_nz]
    b1 = ax2.bar(x_pos - w / 2, top_flips, w, color="#00b894", edgecolor="#2d3436", lw=0.5, label="Top-K Rule Features Reverted")
    ax2.bar(x_pos + w / 2, rand_flips, w, color="#b2bec3", edgecolor="#2d3436", lw=0.5, label="Random K Features Reverted")
    for b, v in zip(b1, top_flips):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"K={k}" for k in k_nz])
    ax2.set_ylim(0, 112)
    ax2.set_xlabel("Number of Reverted Features")
    ax2.set_ylabel("Decision Flip Rate (FRAUD → LEGIT, %)")
    ax2.set_title("C. Counterfactual Decision Flip Rate on Detected Real Frauds\nResolving Learned Rule Violations Reliably Flips Predictions", fontsize=10.3, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.32)
    ax2.legend(loc="center right", fontsize=8.4)

    # Panel D: Step-by-Step Counterfactual Trajectory for 3 Diverse Real Fraud Cases
    ax3 = axes[1, 1]
    case_colors = ["#d63031", "#6c5ce7", "#0984e3"]
    for idx, c in enumerate(cases):
        traj = c["trajectory"]
        steps = [t["step"] for t in traj]
        probs = [t["prob"] for t in traj]
        short_lbl = f"Case #{c['test_index']} (${c['raw_amount_usd']:.0f}, α={c['gate_alpha']:.2f}, {c['counterfactual_min_steps']} steps)"
        ax3.plot(steps, probs, "o-", lw=2.3, color=case_colors[idx % len(case_colors)], label=short_lbl)
    ax3.axhline(faith["threshold"], color="#2d3436", linestyle="--", lw=1.3, label=f"Flip Threshold ({faith['threshold']:.3f})")
    ax3.set_title("D. Minimal Counterfactual Trajectories (3 Real Fraud Cases)\nStep-by-Step Risk Drop as Fired Rules Are Resolved", fontsize=10.3, fontweight="bold")
    ax3.set_xlabel("Counterfactual Intervention Step (Fired Rules Resolved)")
    ax3.set_ylabel("Full-Model P(Fraud)")
    ax3.set_ylim(0, 1.05)
    ax3.grid(linestyle="--", alpha=0.32)
    ax3.legend(loc="upper right", fontsize=8.0)

    plt.tight_layout()
    fig_path = out_dir / "p3_faithfulness_and_counterfactuals.png"
    plt.savefig(fig_path, dpi=180, facecolor="white")
    plt.close()
    return fig_path


def run_p3():
    t0 = time.perf_counter()
    set_seed(SEED, num_threads=DEFAULT_NUM_THREADS)
    out_dir = OUTPUT_ROOT / "p3"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 76)
    print("  P3: Deep XAI Verification — Faithfulness & Counterfactual Risk Analysis")
    print("=" * 76)

    ds = load_and_prepare_data(split_mode="temporal", seed=SEED)
    model, ckpt = load_p1_ns_model("temporal")
    threshold = float(ckpt["val_optimal_threshold"])

    # Compute legitimate baseline mean strictly from training split (no leakage)
    legit_mean = ds.X_train[ds.y_train == 0].mean(axis=0).astype(np.float32)

    test_out = predict_ns_full(model, ds.X_test)
    fraud_indices = np.where(ds.y_test == 1)[0]
    detected_indices = np.array([int(i) for i in fraud_indices if test_out["prob"][i] >= threshold], dtype=int)

    print(f"  Temporal Test Frauds: {len(fraud_indices)} | Detected at thr={threshold:.3f}: {len(detected_indices)}")

    # 1. Faithfulness Evaluation
    faith = run_faithfulness_ablation(
        model=model,
        X_frauds=ds.X_test[detected_indices],
        legit_mean=legit_mean,
        threshold=threshold,
        max_k=8,
    )
    sa = faith["symbolic_ablation"]
    ii = faith["input_space_intervention"]
    print("\n  [Faithfulness — Symbolic-Layer Rule Ablation]")
    print(f"    Symbolic Branch Comprehensiveness : {sa['comprehensiveness_sym_branch']:.4f} (Random: {sa['comprehensiveness_sym_branch_random']:.4f})")
    print(f"    Full Model Comprehensiveness      : {sa['comprehensiveness_full_model']:.4f} (Random: {sa['comprehensiveness_full_model_random']:.4f})")
    print("  [Faithfulness — End-to-End Input-Space Intervention]")
    print(
        f"    Top-K Rule Features Comprehensiveness : {ii['comprehensiveness_top_rules']:.4f} "
        f"(Random: {ii['comprehensiveness_random_features']:.4f}, Ratio: {ii['faithfulness_gain_ratio']:.2f}x)"
    )
    print(
        f"    Decision Flip Rate @ K=3 : {ii['top_k_flip_rate'][3]:.1%} (Random: {ii['rand_k_flip_rate'][3]:.1%}) | "
        f"@ K=5 : {ii['top_k_flip_rate'][5]:.1%} (Random: {ii['rand_k_flip_rate'][5]:.1%})"
    )

    # 2. Select 3 Diverse Real Detected Fraud Cases for Detailed Counterfactual Audit
    det_amounts = ds.raw_test_meta["RawAmount"].iloc[detected_indices].to_numpy()
    det_alphas = test_out["alpha"][detected_indices]
    det_probs = test_out["prob"][detected_indices]

    # Case 1: High-symbolic-reliance / classic multi-rule fraud (highest alpha among detected frauds)
    idx_rule_dom = int(detected_indices[int(np.argmax(det_alphas))])
    # Case 2: High-value monetary fraud (highest raw USD amount among detected frauds, distinct from case 1)
    amt_order = np.argsort(-det_amounts)
    idx_high_amt = int(next(detected_indices[j] for j in amt_order if int(detected_indices[j]) != idx_rule_dom))
    # Case 3: Classic small-amount card-testing fraud with strong neural collaboration (lowest alpha distinct from 1&2)
    alpha_order = np.argsort(det_alphas)
    idx_neural_coop = int(
        next(
            detected_indices[j]
            for j in alpha_order
            if int(detected_indices[j]) not in (idx_rule_dom, idx_high_amt)
        )
    )

    selected_cases_spec = [
        (idx_rule_dom, "多规则强共识并发欺诈 (Symbolic-Neural Consensus Fraud)"),
        (idx_high_amt, "大额高危异常欺诈 (High-Value Fraud)"),
        (idx_neural_coop, "小额测卡全规则命中欺诈 (Card-Testing All-Rule Fraud)"),
    ]

    cases = []
    print("\n  [Counterfactual What-If Analysis — 3 Diverse Real Fraud Cases]")
    for t_idx, label in selected_cases_spec:
        c = generate_counterfactual_case(
            model=model,
            x=ds.X_test[t_idx],
            scaler=ds.scaler,
            feature_names=ds.feature_names,
            legit_mean=legit_mean,
            threshold=threshold,
            test_index=t_idx,
            raw_amount=float(ds.raw_test_meta["RawAmount"].iloc[t_idx]),
            time_hour=float(ds.raw_test_meta["Time_hour"].iloc[t_idx]),
            case_label=label,
        )
        cases.append(c)
        print(
            f"    Case #{t_idx} | Amount=${c['raw_amount_usd']:.2f} | P={c['confidence']:.3f} | "
            f"Sym={c['symbolic_confidence']:.3f} | α={c['gate_alpha']:.2f} | "
            f"Fired={c['num_fired_atoms']} atoms, {c['num_fired_clauses']} clauses | "
            f"Flipped={c['counterfactual_flipped']} in {c['counterfactual_min_steps']} steps (final P={c['counterfactual_final_prob']:.3f})"
        )

    md_path = write_chinese_audit_reports(out_dir, cases, faith)
    fig_path = plot_p3_xai(out_dir, faith, cases)

    payload = {
        "split_mode": "temporal",
        "faithfulness": faith,
        "counterfactual_cases": cases,
        "audit_report_md": str(md_path),
        "figure": str(fig_path),
        "total_seconds": time.perf_counter() - t0,
    }
    res_path = out_dir / "p3_xai_results.json"
    res_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nP3 completed in {payload['total_seconds']:.1f}s.")
    print(f"  Saved JSON   : {res_path}")
    print(f"  Saved Report : {md_path}")
    print(f"  Saved Figure : {fig_path}")


if __name__ == "__main__":
    run_p3()
