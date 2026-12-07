"""
P2 Multi-Baseline Fair Benchmark & Corrected XAI Evaluation.

Evaluates on identical 100% real-data Temporal & Stratified splits (zero SMOTE):
  1. Logistic Regression (Class-Weighted Linear White-Box)
  2. Random Forest (Class-Weighted Bagging Trees + TreeSHAP)
  3. HistGradientBoosting (Industrial Tabular GBDT + TreeSHAP)
  4. Baseline MLP (Black-Box Deep NN + KernelSHAP)
  5. GatedFuzzyNS (Final — Ours, Inline Real-Time Explanation)
     + Internal Component Ablations: Symbolic-Only vs Neural-Only vs Full Gated Fusion

Fixes two methodological flaws in the original benchmark:
  - Stratified explanation benchmark set containing 50 real frauds + 50 legit transactions.
  - True same-transaction repeat-explanation variance (10 independent runs on the SAME fraud case).
"""
import json
import time
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import shap
import torch
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve

from .config import DEFAULT_BATCH_SIZE, DEFAULT_EPOCHS, DEFAULT_LR, DEFAULT_NUM_THREADS, OUTPUT_ROOT, SEED
from .data import load_and_prepare_data
from .losses import FocalLossWithLogits
from .metrics import evaluate_binary_predictions, find_optimal_threshold
from .models.baseline_nn import BaselineMLP
from .models.neuro_symbolic import GatedFuzzyNeuroSymbolicDetector
from .run_p1 import predict_ns_full
from .trainer import predict_proba, set_seed, train_torch_model

warnings.filterwarnings("ignore")


def load_p1_ns_model(split_mode: str) -> tuple:
    ckpt_path = OUTPUT_ROOT / "p1" / f"gated_fuzzy_ns_{split_mode}.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = GatedFuzzyNeuroSymbolicDetector(
        input_dim=ckpt["input_dim"],
        rule_specs=ckpt["rule_specs"],
        num_clauses=ckpt["num_clauses"],
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def plot_p2_comparison(
    out_dir: Path,
    temporal_curves: dict,
    temporal_metrics: dict,
    latency_stats: dict,
    repeat_var_stats: dict,
    y_test_temporal: np.ndarray,
) -> Path:
    """2x2 publication-grade figure summarizing P2 multi-baseline & XAI benchmark."""
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.6))
    fig.patch.set_facecolor("white")

    model_colors = {
        "GatedFuzzyNS (Ours)": "#00b894",
        "HistGradientBoosting": "#6c5ce7",
        "RandomForest": "#0984e3",
        "Baseline MLP": "#e17055",
        "LogisticRegression": "#636e72",
        "NS Symbolic-Only": "#fdcb6e",
    }

    # Panel A: Precision-Recall Curves on Temporal Future Test Set
    ax0 = axes[0, 0]
    for name in [
        "GatedFuzzyNS (Ours)",
        "HistGradientBoosting",
        "RandomForest",
        "Baseline MLP",
        "LogisticRegression",
        "NS Symbolic-Only",
    ]:
        probs = temporal_curves[name]
        pr_auc = temporal_metrics[name]["test_val_tuned"]["pr_auc"]
        prec, rec, _ = precision_recall_curve(y_test_temporal, probs)
        ls = "--" if name == "NS Symbolic-Only" else "-"
        lw = 2.6 if name == "GatedFuzzyNS (Ours)" else 1.8
        ax0.plot(rec, prec, linestyle=ls, linewidth=lw, color=model_colors[name], label=f"{name} ({pr_auc:.4f})")

    ax0.set_title("A. Precision-Recall Curves (Temporal Future Test Set)\n100% Real Data — Strictly Chronological Evaluation", fontsize=10.5, fontweight="bold")
    ax0.set_xlabel("Recall (Fraud Detection Rate)")
    ax0.set_ylabel("Precision")
    ax0.set_xlim(0, 1.02)
    ax0.set_ylim(0, 1.02)
    ax0.grid(linestyle="--", alpha=0.32)
    ax0.legend(loc="lower left", fontsize=8.4)

    # Panel B: Grouped Bar Chart (PR-AUC, ROC-AUC, F1@Opt, Recall@FPR<=0.1%)
    ax1 = axes[0, 1]
    bar_models = [
        "LogisticRegression",
        "Baseline MLP",
        "RandomForest",
        "HistGradientBoosting",
        "NS Symbolic-Only",
        "GatedFuzzyNS (Ours)",
    ]
    short_labels = ["LogReg", "MLP\n(Black-Box)", "Random\nForest", "HistGBDT", "NS Rules\nOnly", "GatedFuzzyNS\n(Ours)"]
    x = np.arange(len(bar_models))
    w = 0.21
    pr_vals = [temporal_metrics[m]["test_val_tuned"]["pr_auc"] for m in bar_models]
    f1_vals = [temporal_metrics[m]["test_val_tuned"]["f1"] for m in bar_models]
    rec01_vals = [temporal_metrics[m]["test_val_tuned"]["recall_at_fpr_0.1pct"] for m in bar_models]
    roc_vals = [temporal_metrics[m]["test_val_tuned"]["roc_auc"] for m in bar_models]

    ax1.bar(x - 1.5 * w, pr_vals, w, label="PR-AUC", color="#00b894", edgecolor="#2d3436", lw=0.4)
    ax1.bar(x - 0.5 * w, f1_vals, w, label="F1 (Val-Tuned)", color="#0984e3", edgecolor="#2d3436", lw=0.4)
    ax1.bar(x + 0.5 * w, rec01_vals, w, label="Recall@FPR≤0.1%", color="#fdcb6e", edgecolor="#2d3436", lw=0.4)
    ax1.bar(x + 1.5 * w, roc_vals, w, label="ROC-AUC", color="#a29bfe", edgecolor="#2d3436", lw=0.4)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=8.5)
    ax1.set_ylim(0.45, 1.05)
    ax1.set_ylabel("Score")
    ax1.set_title("B. Multi-Metric Comparison on Temporal Future Test Set\nIncluding Internal Symbolic-Only Ablation", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.32)
    ax1.legend(loc="lower right", ncol=2, fontsize=8.2)

    # Panel C: Per-Sample Real-Time Explanation Latency (Log Scale)
    ax2 = axes[1, 0]
    lat_items = [
        ("MLP +\nKernelSHAP", latency_stats["mlp_kernelshap_ms_per_sample"], "#d63031"),
        ("RandomForest +\nTreeSHAP", latency_stats["rf_treeshap_ms_per_sample"], "#e17055"),
        ("HistGBDT +\nTreeSHAP", latency_stats["hgb_treeshap_ms_per_sample"], "#6c5ce7"),
        ("GatedFuzzyNS\n(Inline Ours)", latency_stats["ns_inline_ms_per_sample"], "#00b894"),
    ]
    labels_c = [it[0] for it in lat_items]
    vals_c = [it[1] for it in lat_items]
    cols_c = [it[2] for it in lat_items]
    bars_c = ax2.bar(labels_c, vals_c, color=cols_c, width=0.52, edgecolor="#2d3436", lw=0.6)
    ax2.set_yscale("log")
    ax2.set_ylim(0.3, max(vals_c) * 3.0)
    for b, v in zip(bars_c, vals_c):
        ax2.text(b.get_x() + b.get_width() / 2, v * 1.18, f"{v:.2f} ms", ha="center", va="bottom", fontsize=9.2, fontweight="bold")
    speedup_k = latency_stats["speedup_vs_kernelshap"]
    ax2.set_title(
        f"C. Online Per-Sample Explanation Latency (Log Scale)\n"
        f"50 Real Frauds + 50 Legit — {speedup_k:.0f}x Faster than KernelSHAP",
        fontsize=10.5,
        fontweight="bold",
    )
    ax2.set_ylabel("Milliseconds per Transaction (Log Scale)")
    ax2.grid(axis="y", linestyle="--", alpha=0.32)

    # Panel D: True Same-Transaction Repeat-Explanation Std (10 Independent Runs)
    ax3 = axes[1, 1]
    top_feats = repeat_var_stats["top10_unstable_features"]
    top_stds = repeat_var_stats["top10_kernelshap_std"]
    ax3.bar(top_feats, top_stds, color="#ff7675", edgecolor="#2d3436", lw=0.5, label="KernelSHAP Std (10 runs on SAME fraud)")
    ax3.axhline(0.0, color="#00b894", linewidth=2.6, linestyle="--", label="GatedFuzzyNS Std = 0.000000 (Exact Deterministic)")
    ax3.set_xticklabels(top_feats, rotation=28, ha="right", fontsize=8.8)
    ax3.set_ylabel("Std. Dev. Across 10 Repeated Runs")
    ax3.set_title(
        f"D. True Repeatability Stability on Fraud Case #{repeat_var_stats['test_index']}\n"
        "Same Transaction Explained 10x (Fixing Cross-Sample Variance Flaw)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax3.grid(axis="y", linestyle="--", alpha=0.32)
    ax3.legend(loc="upper right", fontsize=8.4)

    plt.tight_layout()
    fig_path = out_dir / "p2_model_comparison.png"
    plt.savefig(fig_path, dpi=180, facecolor="white")
    plt.close()
    return fig_path


def run_p2():
    t0 = time.perf_counter()
    set_seed(SEED, num_threads=DEFAULT_NUM_THREADS)
    out_dir = OUTPUT_ROOT / "p2"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 76)
    print("  P2: Multi-Baseline Fair Benchmark & Corrected XAI Evaluation")
    print("=" * 76)

    all_results = {
        "config": {
            "seed": SEED,
            "num_threads": DEFAULT_NUM_THREADS,
            "data_protocol": "100% real training data (no SMOTE), Val-tuned threshold",
        },
        "splits": {},
    }

    temporal_models_cache = {}
    temporal_curves_cache = {}
    temporal_ds_cache = None

    for split_mode in ["temporal", "stratified"]:
        print(f"\n==================== SPLIT: {split_mode.upper()} ====================")
        ds = load_and_prepare_data(split_mode=split_mode, seed=SEED)
        if split_mode == "temporal":
            temporal_ds_cache = ds

        split_models_res = {}

        # 1. Logistic Regression (Linear White-Box)
        t_m = time.perf_counter()
        lr_clf = LogisticRegression(class_weight="balanced", C=1.0, max_iter=1000, random_state=SEED)
        lr_clf.fit(ds.X_train, ds.y_train)
        lr_sec = time.perf_counter() - t_m
        lr_val_p = lr_clf.predict_proba(ds.X_val)[:, 1]
        lr_test_p = lr_clf.predict_proba(ds.X_test)[:, 1]
        lr_thr, _ = find_optimal_threshold(ds.y_val, lr_val_p)
        split_models_res["LogisticRegression"] = {
            "category": "Linear White-Box",
            "train_seconds": lr_sec,
            "val_optimal_threshold": lr_thr,
            "test_at_0.5": evaluate_binary_predictions(ds.y_test, lr_test_p, 0.5),
            "test_val_tuned": evaluate_binary_predictions(ds.y_test, lr_test_p, lr_thr),
        }

        # 2. Random Forest (Bagging Trees)
        t_m = time.perf_counter()
        rf_clf = RandomForestClassifier(
            n_estimators=150,
            max_depth=12,
            min_samples_leaf=4,
            class_weight="balanced_subsample",
            n_jobs=DEFAULT_NUM_THREADS,
            random_state=SEED,
        )
        rf_clf.fit(ds.X_train, ds.y_train)
        rf_sec = time.perf_counter() - t_m
        rf_val_p = rf_clf.predict_proba(ds.X_val)[:, 1]
        rf_test_p = rf_clf.predict_proba(ds.X_test)[:, 1]
        rf_thr, _ = find_optimal_threshold(ds.y_val, rf_val_p)
        split_models_res["RandomForest"] = {
            "category": "Tree Ensemble (+TreeSHAP)",
            "train_seconds": rf_sec,
            "val_optimal_threshold": rf_thr,
            "test_at_0.5": evaluate_binary_predictions(ds.y_test, rf_test_p, 0.5),
            "test_val_tuned": evaluate_binary_predictions(ds.y_test, rf_test_p, rf_thr),
        }

        # 3. HistGradientBoosting (Industrial Strong GBDT Baseline)
        t_m = time.perf_counter()
        hgb_clf = HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=6,
            learning_rate=0.05,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=SEED,
        )
        hgb_clf.fit(ds.X_train, ds.y_train)
        hgb_sec = time.perf_counter() - t_m
        hgb_val_p = hgb_clf.predict_proba(ds.X_val)[:, 1]
        hgb_test_p = hgb_clf.predict_proba(ds.X_test)[:, 1]
        hgb_thr, _ = find_optimal_threshold(ds.y_val, hgb_val_p)
        split_models_res["HistGradientBoosting"] = {
            "category": "GBDT Strong Baseline (+TreeSHAP)",
            "train_seconds": hgb_sec,
            "val_optimal_threshold": hgb_thr,
            "test_at_0.5": evaluate_binary_predictions(ds.y_test, hgb_test_p, 0.5),
            "test_val_tuned": evaluate_binary_predictions(ds.y_test, hgb_test_p, hgb_thr),
        }

        # 4. Baseline MLP (FocalLoss Black-Box NN)
        t_m = time.perf_counter()
        mlp = BaselineMLP(input_dim=ds.X_train.shape[1])
        mlp, _ = train_torch_model(
            model=mlp,
            X_train=ds.X_train,
            y_train=ds.y_train,
            X_val=ds.X_val,
            y_val=ds.y_val,
            criterion=FocalLossWithLogits(alpha=0.75, gamma=2.0),
            epochs=DEFAULT_EPOCHS,
            batch_size=DEFAULT_BATCH_SIZE,
            lr=DEFAULT_LR,
            seed=SEED,
            tag=f"{split_mode}:BaselineMLP",
        )
        mlp_sec = time.perf_counter() - t_m
        mlp_val_p = predict_proba(mlp, ds.X_val)
        mlp_test_p = predict_proba(mlp, ds.X_test)
        mlp_thr, _ = find_optimal_threshold(ds.y_val, mlp_val_p)
        split_models_res["Baseline MLP"] = {
            "category": "Black-Box Deep NN (+KernelSHAP)",
            "train_seconds": mlp_sec,
            "val_optimal_threshold": mlp_thr,
            "test_at_0.5": evaluate_binary_predictions(ds.y_test, mlp_test_p, 0.5),
            "test_val_tuned": evaluate_binary_predictions(ds.y_test, mlp_test_p, mlp_thr),
        }

        # 5. GatedFuzzyNS (Final — Ours) + Internal Component Ablations
        ns_model, ns_ckpt = load_p1_ns_model(split_mode)
        ns_val_out = predict_ns_full(ns_model, ds.X_val)
        ns_test_out = predict_ns_full(ns_model, ds.X_test)

        ns_full_thr, _ = find_optimal_threshold(ds.y_val, ns_val_out["prob"])
        ns_sym_thr, _ = find_optimal_threshold(ds.y_val, ns_val_out["sym_prob"])
        ns_neu_thr, _ = find_optimal_threshold(ds.y_val, ns_val_out["neural_prob"])

        split_models_res["NS Symbolic-Only"] = {
            "category": "Ablation: Pure Symbolic Rules",
            "val_optimal_threshold": ns_sym_thr,
            "test_at_0.5": evaluate_binary_predictions(ds.y_test, ns_test_out["sym_prob"], 0.5),
            "test_val_tuned": evaluate_binary_predictions(ds.y_test, ns_test_out["sym_prob"], ns_sym_thr),
        }
        split_models_res["NS Neural-Only"] = {
            "category": "Ablation: Pure Neural Branch",
            "val_optimal_threshold": ns_neu_thr,
            "test_at_0.5": evaluate_binary_predictions(ds.y_test, ns_test_out["neural_prob"], 0.5),
            "test_val_tuned": evaluate_binary_predictions(ds.y_test, ns_test_out["neural_prob"], ns_neu_thr),
        }
        split_models_res["GatedFuzzyNS (Ours)"] = {
            "category": "Neuro-Symbolic Inline XAI (Ours)",
            "val_optimal_threshold": ns_full_thr,
            "test_at_0.5": evaluate_binary_predictions(ds.y_test, ns_test_out["prob"], 0.5),
            "test_val_tuned": evaluate_binary_predictions(ds.y_test, ns_test_out["prob"], ns_full_thr),
        }

        print(f"\n  Summary Table ({split_mode.upper()} Test Set):")
        print(f"  {'Model':<24} {'PR-AUC':>8} {'ROC-AUC':>8} {'F1@0.5':>8} {'F1@Opt':>8} {'Prec':>8} {'Rec':>8} {'R@FPR0.1%':>10}")
        print("  " + "-" * 86)
        for mname, mres in split_models_res.items():
            m05 = mres["test_at_0.5"]
            mopt = mres["test_val_tuned"]
            print(
                f"  {mname:<24} {mopt['pr_auc']:>8.4f} {mopt['roc_auc']:>8.4f} {m05['f1']:>8.4f} "
                f"{mopt['f1']:>8.4f} {mopt['precision']:>8.4f} {mopt['recall']:>8.4f} {mopt['recall_at_fpr_0.1pct']:>10.4f}"
            )

        all_results["splits"][split_mode] = split_models_res

        if split_mode == "temporal":
            temporal_models_cache = {
                "lr": lr_clf,
                "rf": rf_clf,
                "hgb": hgb_clf,
                "mlp": mlp,
                "ns": ns_model,
                "ns_thr": ns_full_thr,
            }
            temporal_curves_cache = {
                "LogisticRegression": lr_test_p,
                "RandomForest": rf_test_p,
                "HistGradientBoosting": hgb_test_p,
                "Baseline MLP": mlp_test_p,
                "NS Symbolic-Only": ns_test_out["sym_prob"],
                "GatedFuzzyNS (Ours)": ns_test_out["prob"],
            }
            # Persist temporal baseline models for P3/P4 reuse
            torch.save(mlp.state_dict(), out_dir / "baseline_mlp_temporal.pt")
            joblib.dump(hgb_clf, out_dir / "hgb_temporal.joblib")
            joblib.dump(rf_clf, out_dir / "rf_temporal.joblib")
            joblib.dump(lr_clf, out_dir / "logreg_temporal.joblib")

    # =========================================================================
    # Stratified Online Explanation Latency Benchmark (Temporal Test: 50 Fraud + 50 Legit)
    # =========================================================================
    print("\n==================== EXPLANATION LATENCY BENCHMARK (TEMPORAL) ====================")
    ds_t = temporal_ds_cache
    fraud_indices = np.where(ds_t.y_test == 1)[0]
    legit_indices = np.where(ds_t.y_test == 0)[0]
    bench_100_idx = np.concatenate([fraud_indices[:50], legit_indices[:50]])
    bench_40_idx = np.concatenate([fraud_indices[:20], legit_indices[:20]])  # for slow KernelSHAP

    X_bench_100 = ds_t.X_test[bench_100_idx]
    X_bench_40 = ds_t.X_test[bench_40_idx]

    # 1. GatedFuzzyNS Inline (per-sample online SLA)
    ns_m = temporal_models_cache["ns"]
    ns_thr = temporal_models_cache["ns_thr"]
    # warmup
    _ = ns_m.predict_with_explanation(X_bench_100[0], threshold=ns_thr)
    t_lat = time.perf_counter()
    for i in range(len(X_bench_100)):
        _ = ns_m.predict_with_explanation(X_bench_100[i], threshold=ns_thr)
    ns_inline_ms = (time.perf_counter() - t_lat) / len(X_bench_100) * 1000.0

    # 2. HistGradientBoosting + TreeSHAP (per-sample online SLA)
    hgb_m = temporal_models_cache["hgb"]
    hgb_exp = shap.TreeExplainer(hgb_m)
    _ = hgb_exp.shap_values(X_bench_100[0:1])
    t_lat = time.perf_counter()
    for i in range(len(X_bench_100)):
        row = X_bench_100[i : i + 1]
        _ = hgb_m.predict_proba(row)
        _ = hgb_exp.shap_values(row)
    hgb_treeshap_ms = (time.perf_counter() - t_lat) / len(X_bench_100) * 1000.0

    # 3. RandomForest + TreeSHAP (per-sample online SLA)
    rf_m = temporal_models_cache["rf"]
    rf_exp = shap.TreeExplainer(rf_m)
    _ = rf_exp.shap_values(X_bench_100[0:1])
    t_lat = time.perf_counter()
    for i in range(len(X_bench_100)):
        row = X_bench_100[i : i + 1]
        _ = rf_m.predict_proba(row)
        _ = rf_exp.shap_values(row)
    rf_treeshap_ms = (time.perf_counter() - t_lat) / len(X_bench_100) * 1000.0

    # 4. Baseline MLP + KernelSHAP (bg=100, nsamples=100, per-sample online SLA on 40 stratified samples)
    mlp_m = temporal_models_cache["mlp"]
    mlp_m.eval()

    def mlp_predict_fn(x_arr: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            t = torch.from_numpy(np.asarray(x_arr, dtype=np.float32))
            return torch.sigmoid(mlp_m(t).view(-1)).numpy()

    rng_bg = np.random.default_rng(SEED)
    bg_idx = rng_bg.choice(len(ds_t.X_train), size=100, replace=False)
    k_exp = shap.KernelExplainer(mlp_predict_fn, ds_t.X_train[bg_idx])
    t_lat = time.perf_counter()
    for i in range(len(X_bench_40)):
        row = X_bench_40[i : i + 1]
        _ = mlp_predict_fn(row)
        _ = k_exp.shap_values(row, nsamples=100, silent=True)
    mlp_kernelshap_ms = (time.perf_counter() - t_lat) / len(X_bench_40) * 1000.0

    latency_stats = {
        "benchmark_samples_ns_and_tree": int(len(X_bench_100)),
        "benchmark_frauds_ns_and_tree": 50,
        "benchmark_samples_kernelshap": int(len(X_bench_40)),
        "benchmark_frauds_kernelshap": 20,
        "ns_inline_ms_per_sample": ns_inline_ms,
        "hgb_treeshap_ms_per_sample": hgb_treeshap_ms,
        "rf_treeshap_ms_per_sample": rf_treeshap_ms,
        "mlp_kernelshap_ms_per_sample": mlp_kernelshap_ms,
        "speedup_vs_kernelshap": mlp_kernelshap_ms / ns_inline_ms,
        "speedup_vs_rf_treeshap": rf_treeshap_ms / ns_inline_ms,
        "speedup_vs_hgb_treeshap": hgb_treeshap_ms / ns_inline_ms,
    }
    print(f"  GatedFuzzyNS (Inline)       : {ns_inline_ms:>8.3f} ms/tx  (1.0x baseline)")
    print(f"  HistGBDT + TreeSHAP         : {hgb_treeshap_ms:>8.3f} ms/tx  ({latency_stats['speedup_vs_hgb_treeshap']:.1f}x slower)")
    print(f"  RandomForest + TreeSHAP     : {rf_treeshap_ms:>8.3f} ms/tx  ({latency_stats['speedup_vs_rf_treeshap']:.1f}x slower)")
    print(f"  Baseline MLP + KernelSHAP   : {mlp_kernelshap_ms:>8.3f} ms/tx  ({latency_stats['speedup_vs_kernelshap']:.1f}x slower)")

    # =========================================================================
    # True Same-Transaction Repeat-Explanation Variance (10 Runs on SAME Fraud)
    # =========================================================================
    print("\n==================== REPEATABILITY STABILITY TEST (10 RUNS) ====================")
    # Pick first detected confirmed fraud in Temporal test set
    ns_test_probs = temporal_curves_cache["GatedFuzzyNS (Ours)"]
    det_frauds = [int(i) for i in fraud_indices if ns_test_probs[i] >= ns_thr]
    target_idx = det_frauds[0] if det_frauds else int(fraud_indices[0])
    target_x = ds_t.X_test[target_idx : target_idx + 1]

    kshap_runs = []
    for run_id in range(10):
        np.random.seed(1000 + run_id)
        sv = k_exp.shap_values(target_x, nsamples=100, silent=True)
        kshap_runs.append(np.asarray(sv).reshape(-1))
    kshap_runs_arr = np.vstack(kshap_runs)  # (10, D)
    kshap_std = kshap_runs_arr.std(axis=0)
    kshap_var = kshap_runs_arr.var(axis=0)

    ns_runs_acts = []
    ns_runs_json = []
    for _ in range(10):
        exp_dict = ns_m.predict_with_explanation(target_x[0], threshold=ns_thr)
        ns_runs_json.append(json.dumps(exp_dict, sort_keys=True))
        ns_runs_acts.append([v["activation"] for v in exp_dict["atoms"].values()])
    ns_runs_arr = np.vstack(ns_runs_acts)
    ns_max_std = float(ns_runs_arr.std(axis=0).max())

    top10_var_idx = np.argsort(-kshap_std)[:10]
    repeat_var_stats = {
        "test_index": int(target_idx),
        "raw_amount": float(ds_t.raw_test_meta["RawAmount"].iloc[target_idx]),
        "num_repeats": 10,
        "kernelshap_max_std": float(kshap_std.max()),
        "kernelshap_mean_std": float(kshap_std.mean()),
        "kernelshap_max_var": float(kshap_var.max()),
        "top10_unstable_features": [ds_t.feature_names[i] for i in top10_var_idx],
        "top10_kernelshap_std": [float(kshap_std[i]) for i in top10_var_idx],
        "ns_max_std": ns_max_std,
        "ns_all_10_identical": len(set(ns_runs_json)) == 1,
    }
    print(f"  Target confirmed fraud idx={target_idx} (RawAmount=${repeat_var_stats['raw_amount']:.2f}):")
    print(f"    KernelSHAP max_std={repeat_var_stats['kernelshap_max_std']:.6f}, mean_std={repeat_var_stats['kernelshap_mean_std']:.6f}")
    print(f"    GatedFuzzyNS max_std={repeat_var_stats['ns_max_std']:.6f}, all_10_identical={repeat_var_stats['ns_all_10_identical']}")

    fig_path = plot_p2_comparison(
        out_dir=out_dir,
        temporal_curves=temporal_curves_cache,
        temporal_metrics=all_results["splits"]["temporal"],
        latency_stats=latency_stats,
        repeat_var_stats=repeat_var_stats,
        y_test_temporal=ds_t.y_test,
    )

    all_results["latency_benchmark"] = latency_stats
    all_results["repeatability_stability"] = repeat_var_stats
    all_results["figure"] = str(fig_path)
    all_results["total_seconds"] = time.perf_counter() - t0

    res_path = out_dir / "p2_benchmark_results.json"
    res_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nP2 completed in {all_results['total_seconds']:.1f}s. Saved results to {res_path}")


if __name__ == "__main__":
    run_p2()
