"""P0 Verification Runner: Leak-free real-data pipeline, Focal Loss vs Weighted BCE, Threshold Tuning."""
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import precision_recall_curve

from .config import DEFAULT_BATCH_SIZE, DEFAULT_EPOCHS, DEFAULT_LR, DEFAULT_NUM_THREADS, OUTPUT_ROOT, SEED
from .data import load_and_prepare_data
from .losses import FocalLossWithLogits, WeightedBCEWithLogits
from .metrics import evaluate_binary_predictions, find_optimal_threshold
from .models.baseline_nn import BaselineMLP
from .trainer import predict_proba, set_seed, train_torch_model


def plot_p0_summary(
    out_dir: Path,
    temporal_data,
    curves_data: dict,
):
    """Generate clean 2-panel academic figure for P0: (A) Top feature directions; (B) PR curves on Temporal Test."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    fig.patch.set_facecolor("white")

    # Panel A: Top 12 fraud-correlated features on Temporal Train split (confirming V4 is positive!)
    ax0 = axes[0]
    stats = temporal_data.train_feature_stats
    top_feats = sorted(stats.keys(), key=lambda k: stats[k]["abs_corr"], reverse=True)[:12][::-1]
    corrs = [stats[f]["corr_with_fraud"] for f in top_feats]
    colors = ["#d63031" if c > 0 else "#0984e3" for c in corrs]
    bars = ax0.barh(top_feats, corrs, color=colors, alpha=0.88, edgecolor="#2d3436", linewidth=0.5)
    ax0.axvline(0, color="#2d3436", linewidth=1.0)
    ax0.set_title("A. Train-Set Feature Correlation with Fraud\n(Red: High=Fraud [e.g. V4, V11], Blue: Low=Fraud)", fontsize=10.5, fontweight="bold")
    ax0.set_xlabel("Pearson Correlation with Fraud Label (Train Split Only)")
    ax0.grid(axis="x", linestyle="--", alpha=0.35)
    for bar, val in zip(bars, corrs):
        offset = 0.008 if val >= 0 else -0.008
        ha = "left" if val >= 0 else "right"
        ax0.text(val + offset, bar.get_y() + bar.get_height() / 2, f"{val:+.3f}", va="center", ha=ha, fontsize=8.5)
    ax0.set_xlim(min(corrs) - 0.07, max(corrs) + 0.07)

    # Panel B: Precision-Recall Curves on Temporal Test Split (100% Real Data, No SMOTE)
    ax1 = axes[1]
    palette = {"FocalLoss": "#00b894", "WeightedBCE": "#6c5ce7"}
    for name, (y_true, probs, pr_auc, opt_p, opt_r) in curves_data.items():
        prec, rec, _ = precision_recall_curve(y_true, probs)
        ax1.plot(rec, prec, lw=2.2, color=palette.get(name, "#2d3436"), label=f"MLP + {name} (PR-AUC={pr_auc:.4f})")
        ax1.scatter([opt_r], [opt_p], s=65, color=palette.get(name, "#2d3436"), edgecolors="black", zorder=5)

    baseline_rate = temporal_data.y_test.mean()
    ax1.axhline(baseline_rate, color="#636e72", linestyle=":", lw=1.2, label=f"Random Baseline ({baseline_rate:.4%})")
    ax1.set_title("B. Precision-Recall Curves (Temporal Future Test Set)\n100% Real Training Data (No SMOTE) + Val-Tuned Threshold", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Recall (Fraud Detection Rate)")
    ax1.set_ylabel("Precision")
    ax1.set_xlim(0, 1.02)
    ax1.set_ylim(0, 1.02)
    ax1.grid(linestyle="--", alpha=0.35)
    ax1.legend(loc="lower left", fontsize=8.8)

    plt.tight_layout()
    fig_path = out_dir / "p0_data_and_loss_verification.png"
    plt.savefig(fig_path, dpi=180, facecolor="white")
    plt.close()
    return fig_path


def run_p0():
    t0 = time.perf_counter()
    set_seed(SEED, num_threads=DEFAULT_NUM_THREADS)
    out_dir = OUTPUT_ROOT / "p0"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("  P0: Leak-Free Real-Data Pipeline & Native Imbalanced Loss Verification")
    print("=" * 72)

    all_results = {
        "config": {
            "seed": SEED,
            "batch_size": DEFAULT_BATCH_SIZE,
            "epochs": DEFAULT_EPOCHS,
            "lr": DEFAULT_LR,
            "num_threads": DEFAULT_NUM_THREADS,
            "synthetic_oversampling": "None (100% real training data)",
        },
        "splits": {},
    }

    temporal_curves = {}
    temporal_dataset_ref = None

    for split_mode in ["temporal", "stratified"]:
        print(f"\n--- Split Mode: {split_mode.upper()} ---")
        ds = load_and_prepare_data(split_mode=split_mode, seed=SEED)
        if split_mode == "temporal":
            temporal_dataset_ref = ds

        for part, info in ds.split_summary.items():
            print(
                f"  {part:<5}: n={info['samples']:>7,} | frauds={info['frauds']:>3} "
                f"({info['fraud_rate']:.4%}) | time=[{info['time_start_hour']:.2f}h, {info['time_end_hour']:.2f}h]"
            )

        top10 = sorted(ds.train_feature_stats.items(), key=lambda kv: kv[1]["abs_corr"], reverse=True)[:10]
        print("  Top 10 train fraud signals:", ", ".join(f"{k}({v['corr_with_fraud']:+.3f})" for k, v in top10))

        split_res = {
            "split_summary": ds.split_summary,
            "feature_count": len(ds.feature_names),
            "feature_names": ds.feature_names,
            "top_train_signals": {k: v for k, v in top10},
            "experiments": {},
        }

        loss_configs = {
            "FocalLoss": FocalLossWithLogits(alpha=0.75, gamma=2.0),
            "WeightedBCE": WeightedBCEWithLogits(pos_weight=25.0),
        }

        for loss_name, criterion in loss_configs.items():
            t_exp = time.perf_counter()
            model = BaselineMLP(input_dim=ds.X_train.shape[1])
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
                seed=SEED,
                tag=f"{split_mode}:{loss_name}",
            )
            val_probs = predict_proba(model, ds.X_val)
            test_probs = predict_proba(model, ds.X_test)

            opt_thr, val_best_f1 = find_optimal_threshold(ds.y_val, val_probs)
            metrics_default = evaluate_binary_predictions(ds.y_test, test_probs, threshold=0.50)
            metrics_tuned = evaluate_binary_predictions(ds.y_test, test_probs, threshold=opt_thr)
            exp_sec = time.perf_counter() - t_exp

            print(
                f"  => [{split_mode} | {loss_name}] ({exp_sec:.1f}s) "
                f"Test PR-AUC={metrics_tuned['pr_auc']:.4f} | ROC-AUC={metrics_tuned['roc_auc']:.4f}"
            )
            print(
                f"     thr=0.500 -> P={metrics_default['precision']:.4f}, R={metrics_default['recall']:.4f}, F1={metrics_default['f1']:.4f}"
            )
            print(
                f"     thr={opt_thr:.3f} -> P={metrics_tuned['precision']:.4f}, R={metrics_tuned['recall']:.4f}, "
                f"F1={metrics_tuned['f1']:.4f}, Recall@FPR0.1%={metrics_tuned['recall_at_fpr_0.1pct']:.4f}"
            )

            split_res["experiments"][loss_name] = {
                "train_seconds": exp_sec,
                "best_epoch": train_info["best_epoch"],
                "best_val_pr_auc": train_info["best_val_pr_auc"],
                "val_optimal_threshold": opt_thr,
                "val_optimal_f1": val_best_f1,
                "test_at_0.5": metrics_default,
                "test_at_val_tuned": metrics_tuned,
            }

            if split_mode == "temporal":
                temporal_curves[loss_name] = (
                    ds.y_test,
                    test_probs,
                    metrics_tuned["pr_auc"],
                    metrics_tuned["precision"],
                    metrics_tuned["recall"],
                )

        all_results["splits"][split_mode] = split_res

    fig_path = plot_p0_summary(out_dir, temporal_dataset_ref, temporal_curves)
    all_results["total_seconds"] = time.perf_counter() - t0
    all_results["figure"] = str(fig_path)

    res_path = out_dir / "p0_results.json"
    res_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nP0 completed in {all_results['total_seconds']:.1f}s. Saved results to {res_path}")


if __name__ == "__main__":
    run_p0()
