"""P1 Runner: Train & analyze GatedFuzzyNeuroSymbolicDetector on Temporal & Stratified real splits."""
import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import torch

from .config import DEFAULT_BATCH_SIZE, DEFAULT_EPOCHS, DEFAULT_LR, DEFAULT_NUM_THREADS, OUTPUT_ROOT, SEED
from .data import load_and_prepare_data
from .losses import FocalLossWithLogits
from .metrics import evaluate_binary_predictions, find_optimal_threshold
from .models.neuro_symbolic import GatedFuzzyNeuroSymbolicDetector, select_rule_specs_from_train_stats
from .trainer import set_seed, train_torch_model


def predict_ns_full(model: GatedFuzzyNeuroSymbolicDetector, X: np.ndarray, batch_size: int = 4096) -> dict:
    """Batch inference returning final probs, symbolic-only probs, neural-only probs, gate alpha, and activations."""
    model.eval()
    n = len(X)
    probs = np.empty(n, dtype=np.float64)
    sym_probs = np.empty(n, dtype=np.float64)
    neural_probs = np.empty(n, dtype=np.float64)
    alphas = np.empty(n, dtype=np.float64)
    atom_acts = np.empty((n, model.num_atoms), dtype=np.float32)
    clause_acts = np.empty((n, model.num_clauses), dtype=np.float32)

    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            xb = torch.from_numpy(X[start:end])
            logits, details = model(xb)
            probs[start:end] = torch.sigmoid(logits.view(-1)).cpu().numpy()
            sym_probs[start:end] = torch.sigmoid(details["sym_logit"].view(-1)).cpu().numpy()
            neural_probs[start:end] = torch.sigmoid(details["neural_logit"].view(-1)).cpu().numpy()
            alphas[start:end] = details["alpha"].view(-1).cpu().numpy()
            atom_acts[start:end] = details["atom_acts"].cpu().numpy()
            clause_acts[start:end] = details["clause_acts"].cpu().numpy()

    return {
        "prob": probs,
        "sym_prob": sym_probs,
        "neural_prob": neural_probs,
        "alpha": alphas,
        "atom_acts": atom_acts,
        "clause_acts": clause_acts,
    }


def plot_p1_analysis(out_dir: Path, temporal_res: dict, temporal_preds: dict, y_test: np.ndarray):
    """Create a 2x2 publication-grade diagnostic chart for P1 on the Temporal future test split."""
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2))
    fig.patch.set_facecolor("white")

    rule_summary = temporal_res["rule_summary"]
    atoms = rule_summary["atoms"]
    atom_names = [a["rule"] for a in atoms]
    atom_weights = [a["weight"] for a in atoms]
    atom_dirs = [a["direction"] for a in atoms]

    # Panel A: Learned Atomic Rule Weights (Anti-Collapse Verification)
    ax0 = axes[0, 0]
    order = np.argsort(atom_weights)
    ordered_names = [atom_names[i] for i in order]
    ordered_weights = [atom_weights[i] for i in order]
    ordered_colors = ["#d63031" if atom_dirs[i] > 0 else "#0984e3" for i in order]
    bars = ax0.barh(ordered_names, ordered_weights, color=ordered_colors, alpha=0.88, edgecolor="#2d3436", linewidth=0.5)
    uniform_w = 1.0 / len(atoms)
    ax0.axvline(uniform_w, color="#636e72", linestyle="--", lw=1.2, label=f"Uniform ({uniform_w:.3f})")
    for b, w in zip(bars, ordered_weights):
        ax0.text(w + 0.003, b.get_y() + b.get_height() / 2, f"{w:.3f}", va="center", fontsize=8.5)
    ax0.set_xlim(0, max(ordered_weights) + 0.045)
    ax0.set_title(
        f"A. Learned Atomic Rule Weights (Entropy={rule_summary['atom_weight_normalized_entropy']:.3f})\n"
        "Red: HIGH (>thr) | Blue: LOW (<thr) — Zero Weight Collapse",
        fontsize=10.5,
        fontweight="bold",
    )
    ax0.set_xlabel("Softmax Rule Weight")
    ax0.grid(axis="x", linestyle="--", alpha=0.3)
    ax0.legend(loc="lower right", fontsize=8.5)

    # Panel B: Fire-Rates on Real Fraud vs Legit Transactions (Atoms + Fuzzy Clauses)
    ax1 = axes[0, 1]
    fraud_mask = y_test == 1
    legit_mask = y_test == 0

    atom_fire_fraud = (temporal_preds["atom_acts"][fraud_mask] >= 0.5).mean(axis=0)
    atom_fire_legit = (temporal_preds["atom_acts"][legit_mask] >= 0.5).mean(axis=0)
    clause_fire_fraud = (temporal_preds["clause_acts"][fraud_mask] >= 0.5).mean(axis=0)
    clause_fire_legit = (temporal_preds["clause_acts"][legit_mask] >= 0.5).mean(axis=0)

    # Show top 6 atoms by fraud-legit gap + all 6 fuzzy clauses
    atom_gap = atom_fire_fraud - atom_fire_legit
    top_atom_idx = np.argsort(-atom_gap)[:6]
    labels_b = [atom_names[i] for i in top_atom_idx] + [c["clause_id"] for c in rule_summary["clauses"]]
    f_rates = list(atom_fire_fraud[top_atom_idx]) + list(clause_fire_fraud)
    l_rates = list(atom_fire_legit[top_atom_idx]) + list(clause_fire_legit)

    y_pos = np.arange(len(labels_b))
    h = 0.36
    ax1.barh(y_pos + h / 2, f_rates, height=h, color="#e17055", label=f"Real Fraud (n={int(fraud_mask.sum())})")
    ax1.barh(y_pos - h / 2, l_rates, height=h, color="#74b9ff", label=f"Legitimate (n={int(legit_mask.sum()):,})")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels_b, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 1.08)
    ax1.axhline(5.5, color="#2d3436", linestyle=":", lw=1.0)
    ax1.set_title("B. Rule & Fuzzy-AND Clause Fire Rates (Temporal Test)\nTop 6 Atoms (Upper) vs 6 Soft-AND Clauses (Lower)", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Activation Fire Rate (activation >= 0.5)")
    ax1.grid(axis="x", linestyle="--", alpha=0.3)
    ax1.legend(loc="lower right", fontsize=8.5)

    # Panel C: Dynamic Gate alpha(x) Distribution (Fraud vs Legit)
    ax2 = axes[1, 0]
    alphas_f = temporal_preds["alpha"][fraud_mask]
    alphas_l = temporal_preds["alpha"][legit_mask]
    bins = np.linspace(0.0, 1.0, 26)
    ax2.hist(alphas_l, bins=bins, density=True, alpha=0.55, color="#0984e3", label=f"Legitimate (mean={alphas_l.mean():.3f})")
    ax2.hist(alphas_f, bins=bins, density=True, alpha=0.65, color="#d63031", label=f"Real Fraud (mean={alphas_f.mean():.3f})")
    ax2.axvline(0.5, color="#2d3436", linestyle="--", lw=1.2, label="Symbolic/Neural Boundary (0.5)")
    ax2.set_title("C. Dynamic Gate α(x) Distribution (Symbolic Reliance Ratio)\nHigh α: Rule-Dominated | Low α: Neural-Assisted Anomaly", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Gate Weight α(x) on Symbolic Branch")
    ax2.set_ylabel("Density")
    ax2.grid(linestyle="--", alpha=0.3)
    ax2.legend(loc="upper left", fontsize=8.5)

    # Panel D: Single Confirmed Fraud Transaction Inline Explanation
    ax3 = axes[1, 1]
    ex = temporal_res["example_fraud_explanation"]
    ex_atoms = ex["atoms"]
    ex_names = list(ex_atoms.keys())
    ex_acts = [ex_atoms[k]["activation"] for k in ex_names]
    ex_colors = ["#00b894" if ex_atoms[k]["fired"] else "#b2bec3" for k in ex_names]
    ax3.bar(range(len(ex_names)), ex_acts, color=ex_colors, edgecolor="#2d3436", linewidth=0.5)
    ax3.axhline(0.5, color="#d63031", linestyle="--", lw=1.1, label="Firing Threshold (0.5)")
    ax3.set_xticks(range(len(ex_names)))
    ax3.set_xticklabels(ex_names, rotation=32, ha="right", fontsize=8.2)
    ax3.set_ylim(0, 1.12)
    ax3.set_ylabel("Soft Rule Activation")
    ax3.set_title(
        f"D. Confirmed Fraud Case #{temporal_res['example_test_index']} (Raw Amount=${temporal_res['example_raw_amount']:.2f})\n"
        f"P(Fraud)={ex['confidence']:.3f} | Sym={ex['symbolic_confidence']:.3f} | α={ex['gate_alpha']:.2f} ({ex['decision_mode']})",
        fontsize=10.2,
        fontweight="bold",
    )
    ax3.grid(axis="y", linestyle="--", alpha=0.3)
    ax3.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout()
    fig_path = out_dir / "p1_architecture_analysis.png"
    plt.savefig(fig_path, dpi=180, facecolor="white")
    plt.close()
    return fig_path


def run_p1():
    t0 = time.perf_counter()
    set_seed(SEED, num_threads=DEFAULT_NUM_THREADS)
    out_dir = OUTPUT_ROOT / "p1"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 74)
    print("  P1: Gated Fuzzy-Logic Neuro-Symbolic Detector (100% Real Data)")
    print("=" * 74)

    criterion = FocalLossWithLogits(alpha=0.75, gamma=2.0)

    def aux_loss_fn(model, out_tuple, targets):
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

    all_results = {
        "architecture": "GatedFuzzyNeuroSymbolicDetector",
        "loss": "FocalLoss(alpha=0.75, gamma=2.0) + AuxSym(0.45) + Entropy(4e-4) + GatePrior(8e-4) + ClauseArity(5e-5) + ClauseDiv(2e-4)",
        "config": {
            "seed": SEED,
            "batch_size": DEFAULT_BATCH_SIZE,
            "epochs": DEFAULT_EPOCHS,
            "lr": DEFAULT_LR,
            "num_threads": DEFAULT_NUM_THREADS,
            "top_k_pca_atoms": 9,
            "num_fuzzy_clauses": 6,
        },
        "splits": {},
    }

    temporal_preds_cache = None
    temporal_y_test_cache = None

    for split_mode in ["temporal", "stratified"]:
        print(f"\n--- Split Mode: {split_mode.upper()} ---")
        ds = load_and_prepare_data(split_mode=split_mode, seed=SEED)
        rule_specs = select_rule_specs_from_train_stats(
            feature_names=ds.feature_names,
            train_feature_stats=ds.train_feature_stats,
            top_k_pca=9,
            include_domain_features=("LogAmount", "Hour_cos"),
        )
        print("  Auto-discovered rule atoms (train-only):")
        print("   ", ", ".join(f"{s['name']}({s['operator']}{s['init_threshold']:.2f})" for s in rule_specs))

        t_exp = time.perf_counter()
        model = GatedFuzzyNeuroSymbolicDetector(
            input_dim=ds.X_train.shape[1],
            rule_specs=rule_specs,
            num_clauses=6,
            dropout=0.25,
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
            aux_loss_fn=aux_loss_fn,
            tag=f"{split_mode}:GatedFuzzyNS",
        )
        train_sec = time.perf_counter() - t_exp

        val_out = predict_ns_full(model, ds.X_val)
        test_out = predict_ns_full(model, ds.X_test)

        # Tune thresholds strictly on validation split
        opt_thr_full, val_f1_full = find_optimal_threshold(ds.y_val, val_out["prob"])
        opt_thr_sym, val_f1_sym = find_optimal_threshold(ds.y_val, val_out["sym_prob"])

        metrics_full_05 = evaluate_binary_predictions(ds.y_test, test_out["prob"], threshold=0.50)
        metrics_full_opt = evaluate_binary_predictions(ds.y_test, test_out["prob"], threshold=opt_thr_full)
        metrics_sym_opt = evaluate_binary_predictions(ds.y_test, test_out["sym_prob"], threshold=opt_thr_sym)

        rule_summary = model.get_rule_summary()

        # Benchmark single-sample real-time inference + explanation latency (200 stratified samples)
        fraud_idx = np.where(ds.y_test == 1)[0]
        legit_idx = np.where(ds.y_test == 0)[0]
        bench_idx = np.concatenate([fraud_idx[:50], legit_idx[:150]])
        t_lat = time.perf_counter()
        for idx in bench_idx:
            _ = model.predict_with_explanation(ds.X_test[idx], threshold=opt_thr_full)
        ns_ms_per_sample = (time.perf_counter() - t_lat) / len(bench_idx) * 1000.0

        # Determinism check across 20 repeated calls on a confirmed detected fraud transaction
        detected_frauds = [int(i) for i in fraud_idx if test_out["prob"][i] >= opt_thr_full]
        ex_idx = detected_frauds[0] if detected_frauds else int(fraud_idx[0])
        ex_runs = [
            json.dumps(model.predict_with_explanation(ds.X_test[ex_idx], threshold=opt_thr_full), sort_keys=True)
            for _ in range(20)
        ]
        deterministic_20 = len(set(ex_runs)) == 1
        ex_explanation = json.loads(ex_runs[0])
        ex_raw_amount = float(ds.raw_test_meta["RawAmount"].iloc[ex_idx])
        ex_time_hour = float(ds.raw_test_meta["Time_hour"].iloc[ex_idx])

        # Gate alpha summary
        fraud_mask = ds.y_test == 1
        legit_mask = ds.y_test == 0
        gate_stats = {
            "overall_mean": float(test_out["alpha"].mean()),
            "legit_mean": float(test_out["alpha"][legit_mask].mean()),
            "fraud_mean": float(test_out["alpha"][fraud_mask].mean()),
            "fraud_median": float(np.median(test_out["alpha"][fraud_mask])),
            "fraud_rule_dominated_pct": float((test_out["alpha"][fraud_mask] >= 0.5).mean()),
        }

        # Clause fire-rate statistics on fraud vs legit
        for m, c_info in enumerate(rule_summary["clauses"]):
            c_info["fraud_fire_rate"] = float((test_out["clause_acts"][fraud_mask, m] >= 0.5).mean())
            c_info["legit_fire_rate"] = float((test_out["clause_acts"][legit_mask, m] >= 0.5).mean())

        for k, a_info in enumerate(rule_summary["atoms"]):
            a_info["fraud_fire_rate"] = float((test_out["atom_acts"][fraud_mask, k] >= 0.5).mean())
            a_info["legit_fire_rate"] = float((test_out["atom_acts"][legit_mask, k] >= 0.5).mean())

        print(f"\n  => [{split_mode} | GatedFuzzyNS] ({train_sec:.1f}s)")
        print(
            f"     Full Model     : PR-AUC={metrics_full_opt['pr_auc']:.4f} | ROC-AUC={metrics_full_opt['roc_auc']:.4f} | "
            f"F1@0.5={metrics_full_05['f1']:.4f} | F1@opt({opt_thr_full:.3f})={metrics_full_opt['f1']:.4f} "
            f"(P={metrics_full_opt['precision']:.4f}, R={metrics_full_opt['recall']:.4f})"
        )
        print(
            f"     Symbolic-Only  : PR-AUC={metrics_sym_opt['pr_auc']:.4f} | ROC-AUC={metrics_sym_opt['roc_auc']:.4f} | "
            f"F1@opt({opt_thr_sym:.3f})={metrics_sym_opt['f1']:.4f}"
        )
        print(
            f"     Entropy/Weights: AtomNormH={rule_summary['atom_weight_normalized_entropy']:.3f} "
            f"(max_w={rule_summary['max_atom_weight']:.3f}) | ClauseMix={rule_summary['clause_mix_ratio']:.3f}"
        )
        print(
            f"     Gate α(x)      : LegitMean={gate_stats['legit_mean']:.3f} | FraudMean={gate_stats['fraud_mean']:.3f} | "
            f"FraudRuleDom={gate_stats['fraud_rule_dominated_pct']:.1%}"
        )
        print(
            f"     Latency/Determ : {ns_ms_per_sample:.3f} ms/sample | 20-run identical={deterministic_20}"
        )
        print("     Learned Fuzzy-AND Clauses:")
        for c in rule_summary["clauses"]:
            print(
                f"       {c['clause_id']} (w={c['weight']:.3f}, FraudFire={c['fraud_fire_rate']:.1%}, "
                f"LegitFire={c['legit_fire_rate']:.2%}): {c['expression']}"
            )

        # Save reusable checkpoint + metadata for P2, P3, P4
        ckpt_path = out_dir / f"gated_fuzzy_ns_{split_mode}.pt"
        torch.save(
            {
                "state_dict": model.state_dict(),
                "input_dim": ds.X_train.shape[1],
                "feature_names": ds.feature_names,
                "rule_specs": rule_specs,
                "num_clauses": 6,
                "val_optimal_threshold": opt_thr_full,
                "val_optimal_sym_threshold": opt_thr_sym,
                "split_mode": split_mode,
            },
            ckpt_path,
        )
        joblib.dump(ds.scaler, out_dir / f"scaler_{split_mode}.joblib")

        split_payload = {
            "train_seconds": train_sec,
            "best_epoch": train_info["best_epoch"],
            "best_val_pr_auc": train_info["best_val_pr_auc"],
            "val_optimal_threshold": opt_thr_full,
            "val_optimal_f1": val_f1_full,
            "val_optimal_sym_threshold": opt_thr_sym,
            "val_optimal_sym_f1": val_f1_sym,
            "test_full_at_0.5": metrics_full_05,
            "test_full_at_val_tuned": metrics_full_opt,
            "test_symbolic_only_at_val_tuned": metrics_sym_opt,
            "rule_summary": rule_summary,
            "gate_stats": gate_stats,
            "latency_ms_per_sample": ns_ms_per_sample,
            "deterministic_20_runs": deterministic_20,
            "example_test_index": ex_idx,
            "example_raw_amount": ex_raw_amount,
            "example_time_hour": ex_time_hour,
            "example_fraud_explanation": ex_explanation,
            "checkpoint": str(ckpt_path),
        }
        all_results["splits"][split_mode] = split_payload

        if split_mode == "temporal":
            temporal_preds_cache = test_out
            temporal_y_test_cache = ds.y_test

    fig_path = plot_p1_analysis(
        out_dir=out_dir,
        temporal_res=all_results["splits"]["temporal"],
        temporal_preds=temporal_preds_cache,
        y_test=temporal_y_test_cache,
    )
    all_results["figure"] = str(fig_path)
    all_results["total_seconds"] = time.perf_counter() - t0

    res_path = out_dir / "p1_results.json"
    res_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nP1 completed in {all_results['total_seconds']:.1f}s. Saved results to {res_path}")


if __name__ == "__main__":
    run_p1()
