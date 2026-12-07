"""
Component Ablation Study for GatedFuzzyNeuroSymbolicDetector.

Directly isolates the contribution of each architectural innovation on 100% real data:
  1. Full GatedFuzzyNS (Ours)             : 11 Atoms + 6 Fuzzy-AND Clauses + Dynamic Gate + AuxSym/Entropy Reg
  2. w/o Fuzzy Clauses (Atoms-Only)       : Removes compound AND clauses (tests rule combinations!)
  3. w/o Dynamic Gate (Static 0.5 Fusion) : Replaces alpha(x) with fixed 0.5/0.5 fusion
  4. w/o AuxSym & Entropy Reg             : Trains with primary FocalLoss only (no symbolic/entropy regularizers)

Evaluated across BOTH Temporal (primary) and Stratified splits on:
  - Full-model accuracy (PR-AUC, ROC-AUC, F1@0.5, F1@Opt)
  - Standalone symbolic-branch accuracy (Sym-Only PR-AUC, F1)
  - Rule weight balance & dynamic gate separation
  - Temporal Faithfulness (Symbolic-layer & Input-space Comprehensiveness)
"""
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from .config import DEFAULT_BATCH_SIZE, DEFAULT_EPOCHS, DEFAULT_LR, DEFAULT_NUM_THREADS, OUTPUT_ROOT, SEED
from .data import load_and_prepare_data
from .losses import FocalLossWithLogits
from .metrics import evaluate_binary_predictions, find_optimal_threshold
from .models.neuro_symbolic import GatedFuzzyNeuroSymbolicDetector, select_rule_specs_from_train_stats
from .run_p1 import predict_ns_full
from .run_p2_benchmark import load_p1_ns_model
from .run_p3_xai import run_faithfulness_ablation
from .trainer import set_seed, train_torch_model


def plot_ablation(out_dir: Path, res_temporal: dict, res_stratified: dict) -> Path:
    """Create clean 1x3 comparison chart for the architectural component ablation study."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2))
    fig.patch.set_facecolor("white")

    variants = [
        "Full GatedFuzzyNS",
        "w/o Fuzzy Clauses",
        "w/o Dynamic Gate",
        "w/o AuxSym & Reg",
    ]
    short_names = ["Full Model\n(Ours)", "w/o Fuzzy\nClauses", "w/o Dynamic\nGate (0.5)", "w/o AuxSym\n& Entropy Reg"]
    x = np.arange(len(variants))
    w = 0.26

    # Panel A: Full-Model PR-AUC & F1@Opt on Temporal Future Test Set
    ax0 = axes[0]
    t_pr = [res_temporal[v]["full_val_tuned"]["pr_auc"] for v in variants]
    t_f1_05 = [res_temporal[v]["full_at_0.5"]["f1"] for v in variants]
    t_f1_opt = [res_temporal[v]["full_val_tuned"]["f1"] for v in variants]

    b1 = ax0.bar(x - w, t_pr, w, label="PR-AUC", color="#00b894", edgecolor="#2d3436", lw=0.5)
    b2 = ax0.bar(x, t_f1_opt, w, label="F1 (Val-Opt)", color="#0984e3", edgecolor="#2d3436", lw=0.5)
    b3 = ax0.bar(x + w, t_f1_05, w, label="F1 (@0.5)", color="#74b9ff", edgecolor="#2d3436", lw=0.5)
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax0.text(b.get_x() + b.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax0.set_xticks(x)
    ax0.set_xticklabels(short_names, fontsize=8.5)
    ax0.set_ylim(0.55, 0.90)
    ax0.set_ylabel("Score")
    ax0.set_title("A. Temporal Future Test — Full Model\nImpact of Removing Each Component", fontsize=10.3, fontweight="bold")
    ax0.grid(axis="y", linestyle="--", alpha=0.32)
    ax0.legend(loc="lower left", fontsize=8.0)

    # Panel B: Standalone Symbolic-Branch PR-AUC (Temporal & Stratified)
    ax1 = axes[1]
    sym_t = [res_temporal[v]["sym_val_tuned"]["pr_auc"] for v in variants]
    sym_s = [res_stratified[v]["sym_val_tuned"]["pr_auc"] for v in variants]
    w2 = 0.34
    b4 = ax1.bar(x - w2 / 2, sym_t, w2, label="Temporal Sym-Only PR-AUC", color="#e17055", edgecolor="#2d3436", lw=0.5)
    b5 = ax1.bar(x + w2 / 2, sym_s, w2, label="Stratified Sym-Only PR-AUC", color="#fdcb6e", edgecolor="#2d3436", lw=0.5)
    for b in list(b4) + list(b5):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names, fontsize=8.5)
    ax1.set_ylim(0.0, 0.92)
    ax1.set_ylabel("Symbolic-Only PR-AUC")
    ax1.set_title("B. Standalone Symbolic Branch Strength\nClauses & AuxSym Drive Rule Predictive Power", fontsize=10.3, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.32)
    ax1.legend(loc="lower left", fontsize=8.0)

    # Panel C: Faithfulness (Symbolic-Layer & Input-Space Comprehensiveness) on Temporal
    ax2 = axes[2]
    f_sym = [res_temporal[v]["faithfulness"]["sym_layer_full_comp"] for v in variants]
    f_inp = [res_temporal[v]["faithfulness"]["input_space_comp"] for v in variants]
    b6 = ax2.bar(x - w2 / 2, f_inp, w2, label="Input-Space Comprehensiveness", color="#6c5ce7", edgecolor="#2d3436", lw=0.5)
    b7 = ax2.bar(x + w2 / 2, f_sym, w2, label="Symbolic-Layer Rule-Mask Drop", color="#00cec9", edgecolor="#2d3436", lw=0.5)
    for b in list(b6) + list(b7):
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 0.01, f"{h:.3f}", ha="center", va="bottom", fontsize=7.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_names, fontsize=8.5)
    ax2.set_ylim(0.0, max(f_inp) + 0.12)
    ax2.set_ylabel("Mean Fraud Prob Drop (Higher = More Faithful)")
    ax2.set_title("C. Explanation Faithfulness (Temporal Test)\nHigher Drop = Rules Truly Drive Predictions", fontsize=10.3, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.32)
    ax2.legend(loc="upper right", fontsize=8.0)

    plt.tight_layout()
    fig_path = out_dir / "ablation_summary.png"
    plt.savefig(fig_path, dpi=180, facecolor="white")
    plt.close()
    return fig_path


def run_ablation():
    t0 = time.perf_counter()
    set_seed(SEED, num_threads=DEFAULT_NUM_THREADS)
    out_dir = OUTPUT_ROOT / "ablation"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("  Architectural Component Ablation Study (Clauses, Gate, Regularizers)")
    print("=" * 78)

    criterion = FocalLossWithLogits(alpha=0.75, gamma=2.0)

    def default_aux_loss(model, out_tuple, targets):
        _, details = out_tuple
        return model.compute_auxiliary_loss(
            details=details,
            targets=targets,
            base_criterion=criterion,
            lambda_sym=0.45,
            lambda_entropy=0.0004,
            lambda_gate=0.0008,
            lambda_clause_l1=0.00005,
            lambda_clause_div=0.0002,
        )

    variant_specs = [
        ("Full GatedFuzzyNS", {"use_clauses": True, "use_dynamic_gate": True, "use_aux": True, "load_p1": True}),
        ("w/o Fuzzy Clauses", {"use_clauses": False, "use_dynamic_gate": True, "use_aux": True, "load_p1": False}),
        ("w/o Dynamic Gate", {"use_clauses": True, "use_dynamic_gate": False, "use_aux": True, "load_p1": False}),
        ("w/o AuxSym & Reg", {"use_clauses": True, "use_dynamic_gate": True, "use_aux": False, "load_p1": False}),
    ]

    all_results = {"splits": {}}

    for split_mode in ["temporal", "stratified"]:
        print(f"\n==================== SPLIT: {split_mode.upper()} ====================")
        ds = load_and_prepare_data(split_mode=split_mode, seed=SEED)
        rule_specs = select_rule_specs_from_train_stats(
            feature_names=ds.feature_names,
            train_feature_stats=ds.train_feature_stats,
            top_k_pca=9,
            include_domain_features=("LogAmount", "Hour_cos"),
        )
        legit_mean = ds.X_train[ds.y_train == 0].mean(axis=0).astype(np.float32)

        split_res = {}
        for v_name, cfg in variant_specs:
            t_v = time.perf_counter()
            if cfg["load_p1"]:
                model, ckpt = load_p1_ns_model(split_mode)
                train_sec = 0.0
                best_epoch = -1
            else:
                model = GatedFuzzyNeuroSymbolicDetector(
                    input_dim=ds.X_train.shape[1],
                    rule_specs=rule_specs,
                    num_clauses=6,
                    dropout=0.25,
                    use_clauses=cfg["use_clauses"],
                    use_dynamic_gate=cfg["use_dynamic_gate"],
                )
                model, train_info = train_torch_model(
                    model=model,
                    X_train=ds.X_train,
                    y_train=ds.y_train,
                    X_val=ds.X_val,
                    y_val=ds.y_val,
                    criterion=criterion,
                    epochs=DEFAULT_EPOCHS,
                    batch_size=DEFAULT_BATCH_SIZE,
                    lr=DEFAULT_LR,
                    patience=10,
                    seed=SEED,
                    aux_loss_fn=default_aux_loss if cfg["use_aux"] else None,
                    tag=f"{split_mode}:{v_name}",
                )
                train_sec = time.perf_counter() - t_v
                best_epoch = train_info["best_epoch"]

            val_out = predict_ns_full(model, ds.X_val)
            test_out = predict_ns_full(model, ds.X_test)

            opt_thr, _ = find_optimal_threshold(ds.y_val, val_out["prob"])
            sym_thr, _ = find_optimal_threshold(ds.y_val, val_out["sym_prob"])

            m_full_05 = evaluate_binary_predictions(ds.y_test, test_out["prob"], 0.5)
            m_full_opt = evaluate_binary_predictions(ds.y_test, test_out["prob"], opt_thr)
            m_sym_opt = evaluate_binary_predictions(ds.y_test, test_out["sym_prob"], sym_thr)

            rsum = model.get_rule_summary()
            fraud_mask = ds.y_test == 1
            legit_mask = ds.y_test == 0

            entry = {
                "train_seconds": train_sec,
                "best_epoch": best_epoch,
                "val_optimal_threshold": opt_thr,
                "full_at_0.5": m_full_05,
                "full_val_tuned": m_full_opt,
                "sym_val_tuned": m_sym_opt,
                "atom_norm_entropy": rsum["atom_weight_normalized_entropy"],
                "max_atom_weight": rsum["max_atom_weight"],
                "gate_legit_mean": float(test_out["alpha"][legit_mask].mean()),
                "gate_fraud_mean": float(test_out["alpha"][fraud_mask].mean()),
            }

            if split_mode == "temporal":
                fraud_indices = np.where(ds.y_test == 1)[0]
                det_idx = np.array([int(i) for i in fraud_indices if test_out["prob"][i] >= opt_thr], dtype=int)
                if len(det_idx) > 0:
                    faith = run_faithfulness_ablation(
                        model=model,
                        X_frauds=ds.X_test[det_idx],
                        legit_mean=legit_mean,
                        threshold=opt_thr,
                        max_k=6,
                    )
                    entry["faithfulness"] = {
                        "num_detected_frauds": int(len(det_idx)),
                        "sym_layer_full_comp": faith["symbolic_ablation"]["comprehensiveness_full_model"],
                        "sym_layer_sym_comp": faith["symbolic_ablation"]["comprehensiveness_sym_branch"],
                        "input_space_comp": faith["input_space_intervention"]["comprehensiveness_top_rules"],
                        "input_space_flip_k3": faith["input_space_intervention"]["top_k_flip_rate"][3],
                    }
                else:
                    entry["faithfulness"] = {
                        "num_detected_frauds": 0,
                        "sym_layer_full_comp": 0.0,
                        "sym_layer_sym_comp": 0.0,
                        "input_space_comp": 0.0,
                        "input_space_flip_k3": 0.0,
                    }

            split_res[v_name] = entry

        print(f"\n  Ablation Summary ({split_mode.upper()} Test Set):")
        print(
            f"  {'Variant':<22} {'PR-AUC':>8} {'ROC-AUC':>8} {'F1@0.5':>8} {'F1@Opt':>8} "
            f"{'SymPR':>8} {'SymF1':>8} {'MaxW':>7} {'α(L/F)':>11}"
        )
        print("  " + "-" * 96)
        for v_name, e in split_res.items():
            f_opt = e["full_val_tuned"]
            f_05 = e["full_at_0.5"]
            s_opt = e["sym_val_tuned"]
            print(
                f"  {v_name:<22} {f_opt['pr_auc']:>8.4f} {f_opt['roc_auc']:>8.4f} {f_05['f1']:>8.4f} "
                f"{f_opt['f1']:>8.4f} {s_opt['pr_auc']:>8.4f} {s_opt['f1']:>8.4f} "
                f"{e['max_atom_weight']:>7.3f} {e['gate_legit_mean']:.2f}/{e['gate_fraud_mean']:.2f}"
            )
            if split_mode == "temporal":
                fa = e["faithfulness"]
                print(
                    f"     -> Faithfulness (n={fa['num_detected_frauds']}): "
                    f"SymMaskDrop={fa['sym_layer_full_comp']:.4f} | InputComp={fa['input_space_comp']:.4f} | Flip@K3={fa['input_space_flip_k3']:.1%}"
                )

        all_results["splits"][split_mode] = split_res

    fig_path = plot_ablation(out_dir, all_results["splits"]["temporal"], all_results["splits"]["stratified"])
    all_results["figure"] = str(fig_path)
    all_results["total_seconds"] = time.perf_counter() - t0

    res_path = out_dir / "ablation_results.json"
    res_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nAblation completed in {all_results['total_seconds']:.1f}s. Saved to {res_path}")


if __name__ == "__main__":
    run_ablation()
