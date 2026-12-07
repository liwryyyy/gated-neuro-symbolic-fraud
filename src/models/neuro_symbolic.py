"""
P1 Core Innovation: Gated Fuzzy-Logic Neuro-Symbolic Fraud Detector.

Key architectural components:
1. AdaptiveRuleAtomLayer:
   - Data-driven direction initialization strictly from training statistics (fixing V4/V11 signs).
   - Learnable per-rule threshold (tau_k) AND learnable steepness/inverse-temperature (s_k).
   - Exact alignment between soft activation a_k(x) > 0.5 and crisp rule firing d_k*(x_j - tau_k) > 0.
2. FuzzyLogicClauseLayer:
   - Differentiable Product T-norm soft-AND clauses over atomic rules:
     c_m(x) = prod_k (1 - u_{m,k} * (1 - a_k(x)))
   - Learns sparse multi-condition compound fraud rules (e.g., LOW_V14 AND LOW_V17 AND HIGH_V4).
3. Monotonic Entropy-Regularized Symbolic Scorer:
   - Strictly non-negative softmax weights over atoms and clauses + positive logit scale.
   - Shannon entropy regularization prevents single-rule weight collapse.
4. Dynamic Gated Residual Fusion:
   - z_final(x) = alpha(x) * z_sym(x) + (1 - alpha(x)) * z_neural(x)
   - Outputs per-transaction symbolic reliance ratio alpha(x) in (0, 1).
   - Trained with auxiliary symbolic supervision + gate sparsity prior so symbolic rules
     genuinely drive decisions rather than being bypassed by the neural backbone.
"""
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def select_rule_specs_from_train_stats(
    feature_names: List[str],
    train_feature_stats: Dict[str, Dict[str, float]],
    top_k_pca: int = 9,
    include_domain_features: Tuple[str, ...] = ("LogAmount", "Hour_cos"),
) -> List[Dict[str, object]]:
    """
    Build leak-free rule atom specifications strictly from training-split statistics.
    Returns ordered list of dicts: {name, feature, idx, direction, init_threshold, abs_corr}.
    """
    pca_candidates = [f for f in feature_names if f.startswith("V") and f in train_feature_stats]
    pca_sorted = sorted(pca_candidates, key=lambda f: train_feature_stats[f]["abs_corr"], reverse=True)
    selected_features = pca_sorted[:top_k_pca]

    for dom in include_domain_features:
        if dom in feature_names and dom not in selected_features:
            selected_features.append(dom)

    specs: List[Dict[str, object]] = []
    for feat in selected_features:
        st = train_feature_stats[feat]
        direction = float(st["direction"])  # +1.0 => HIGH_*, -1.0 => LOW_*
        if feat == "LogAmount":
            rule_name = "HIGH_AMOUNT" if direction > 0 else "LOW_AMOUNT"
        elif feat == "Hour_cos":
            rule_name = "NIGHT_PEAK_TIME" if direction > 0 else "DAYTIME_SHIFT"
        else:
            prefix = "HIGH" if direction > 0 else "LOW"
            rule_name = f"{prefix}_{feat}"

        specs.append({
            "name": rule_name,
            "feature": feat,
            "idx": feature_names.index(feat),
            "direction": direction,
            "operator": ">" if direction > 0 else "<",
            "init_threshold": float(st["init_threshold"]),
            "abs_corr": float(st["abs_corr"]),
        })
    return specs


class AdaptiveRuleAtomLayer(nn.Module):
    """Differentiable atomic rules with learnable thresholds and learnable slopes."""

    def __init__(self, rule_specs: List[Dict[str, object]], init_slope: float = 1.5, min_slope: float = 0.5, max_slope: float = 6.0):
        super().__init__()
        self.rule_specs = rule_specs
        self.num_atoms = len(rule_specs)
        self.min_slope = float(min_slope)
        self.max_slope = float(max_slope)

        indices = [int(s["idx"]) for s in rule_specs]
        directions = [float(s["direction"]) for s in rule_specs]
        init_thresholds = [float(s["init_threshold"]) for s in rule_specs]

        self.register_buffer("feature_indices", torch.tensor(indices, dtype=torch.long))
        self.register_buffer("directions", torch.tensor(directions, dtype=torch.float32))

        self.thresholds = nn.Parameter(torch.tensor(init_thresholds, dtype=torch.float32))
        # Inverse softplus for initial slope
        raw_val = max(init_slope - min_slope, 1e-3)
        raw_init = float(np.log(np.expm1(raw_val)))
        self.raw_slopes = nn.Parameter(torch.full((self.num_atoms,), raw_init, dtype=torch.float32))

    def get_slopes(self) -> torch.Tensor:
        return (F.softplus(self.raw_slopes) + self.min_slope).clamp(max=self.max_slope)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return soft atom activations of shape (B, K) in (0, 1)."""
        vals = x[:, self.feature_indices]  # (B, K)
        slopes = self.get_slopes().unsqueeze(0)  # (1, K)
        signed_margin = self.directions.unsqueeze(0) * (vals - self.thresholds.unsqueeze(0))
        return torch.sigmoid(slopes * signed_margin)


class FuzzyLogicClauseLayer(nn.Module):
    """
    Differentiable Product T-Norm Soft-AND Clause Layer.

    Each clause m selects a sparse subset of atomic rules via membership u_{m,k} = sigmoid(psi_{m,k}):
        c_m(x) = prod_k (1 - u_{m,k} * (1 - a_k(x)))
    """

    def __init__(self, num_atoms: int, num_clauses: int = 6):
        super().__init__()
        self.num_atoms = num_atoms
        self.num_clauses = num_clauses

        # Initialize sparse diverse seed conjunctions across top-ranked atoms so clauses specialize cleanly
        init_logits = torch.full((num_clauses, num_atoms), -1.8, dtype=torch.float32)
        seed_patterns = [
            [0, 1],          # e.g., V17 & V14
            [0, 2, 3],       # e.g., V17 & V12 & V10
            [1, 2, 7],       # e.g., V14 & V12 & V11 (mixed neg + pos!)
            [1, 3, 8],       # e.g., V14 & V10 & V4  (mixed neg + pos!)
            [4, 5, 6],       # e.g., V3 & V7 & V16
            [1, 8, 9],       # e.g., V14 & V4 & LogAmount
        ]
        for m in range(num_clauses):
            pat = seed_patterns[m % len(seed_patterns)]
            for k in pat:
                if k < num_atoms:
                    init_logits[m, k] = 1.4

        self.membership_logits = nn.Parameter(init_logits)

    def get_memberships(self) -> torch.Tensor:
        return torch.sigmoid(self.membership_logits)  # (M, K)

    def forward(self, atom_acts: torch.Tensor) -> torch.Tensor:
        """
        Normalized Geometric-Mean Soft-AND (arity-normalized Product T-norm):
            c_m(x) = exp( sum_k log(1 - u_{m,k}*(1 - a_k)) / max(sum_k u_{m,k}, 1.0) )
        Avoids vanishing gradients from unnormalized multi-atom products while keeping
        strict conjunction semantics (any near-zero member suppresses the clause).
        """
        u = self.get_memberships().unsqueeze(0)  # (1, M, K)
        a = atom_acts.unsqueeze(1)               # (B, 1, K)
        terms = (1.0 - u * (1.0 - a)).clamp(min=1e-6, max=1.0)
        denom = u.sum(dim=2).clamp(min=1.0)      # (1, M)
        log_geom = torch.log(terms).sum(dim=2) / denom  # (B, M)
        return torch.exp(log_geom)

    def describe_clauses(self, atom_names: List[str], member_threshold: float = 0.35) -> List[Dict[str, object]]:
        """Extract human-readable compound AND rules from learned membership matrix."""
        u_np = self.get_memberships().detach().cpu().numpy()
        descriptions: List[Dict[str, object]] = []
        for m in range(self.num_clauses):
            row = u_np[m]
            selected = [k for k in np.argsort(-row) if row[k] >= member_threshold]
            if not selected:
                selected = [int(np.argmax(row))]
            expr = " AND ".join(atom_names[k] for k in selected)
            descriptions.append({
                "clause_id": f"CLAUSE_{m + 1}",
                "expression": expr,
                "members": [
                    {"atom": atom_names[k], "membership": float(row[k])}
                    for k in selected
                ],
            })
        return descriptions


class GatedFuzzyNeuroSymbolicDetector(nn.Module):
    """
    Upgraded Neuro-Symbolic Architecture with:
      - Adaptive bidirectional atomic rules
      - Differentiable fuzzy-logic AND clauses
      - Monotonic entropy-regularized symbolic scorer
      - Dynamic gated residual fusion outputting alpha(x)
    """

    def __init__(
        self,
        input_dim: int,
        rule_specs: List[Dict[str, object]],
        num_clauses: int = 6,
        dropout: float = 0.25,
        use_clauses: bool = True,
        use_dynamic_gate: bool = True,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.rule_specs = rule_specs
        self.atom_names = [str(s["name"]) for s in rule_specs]
        self.num_atoms = len(rule_specs)
        self.num_clauses = num_clauses
        self.use_clauses = bool(use_clauses)
        self.use_dynamic_gate = bool(use_dynamic_gate)

        # --- Symbolic Branch ---
        self.atoms = AdaptiveRuleAtomLayer(rule_specs)
        self.clauses = FuzzyLogicClauseLayer(self.num_atoms, num_clauses=num_clauses)

        self.atom_weight_logits = nn.Parameter(torch.zeros(self.num_atoms))
        self.clause_weight_logits = nn.Parameter(torch.zeros(num_clauses))
        self.mix_logit = nn.Parameter(torch.tensor(-1.4))  # ~20% initial weight on compound clauses
        self.raw_sym_scale = nn.Parameter(torch.tensor(5.0))
        self.sym_bias_logit = nn.Parameter(torch.tensor(0.0))  # sigmoid -> bias in (0, 1)

        # --- Neural Residual Branch ---
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, 96),
            nn.BatchNorm1d(96),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(96, 48),
            nn.BatchNorm1d(48),
            nn.SiLU(),
            nn.Dropout(dropout * 0.6),
            nn.Linear(48, 32),
            nn.SiLU(),
        )
        self.neural_head = nn.Linear(32, 1)

        # --- Interpretable Dynamic Gate Network ---
        # Takes neural context + symbolic summaries -> alpha(x) in (0, 1)
        self.gate_net = nn.Sequential(
            nn.Linear(32 + 4, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        # Initialize gate bias slightly positive (~0.62) so training starts symbolically grounded
        nn.init.constant_(self.gate_net[-1].bias, 0.5)

    def get_symbolic_weights(self) -> Tuple[torch.Tensor, torch.Tensor, float]:
        w_atom = torch.softmax(self.atom_weight_logits, dim=0)
        w_clause = torch.softmax(self.clause_weight_logits, dim=0)
        clause_ratio = torch.sigmoid(self.mix_logit)
        return w_atom, w_clause, clause_ratio

    def forward_symbolic_from_atoms(
        self, atom_acts: torch.Tensor, clause_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute clause activations, symbolic risk score, and symbolic logit from atom activations."""
        w_atom, w_clause, clause_ratio = self.get_symbolic_weights()
        atom_score = (atom_acts * w_atom.unsqueeze(0)).sum(dim=1, keepdim=True)

        if self.use_clauses:
            clause_acts = self.clauses(atom_acts)
            if clause_mask is not None:
                clause_acts = clause_acts * clause_mask
            clause_score = (clause_acts * w_clause.unsqueeze(0)).sum(dim=1, keepdim=True)
            sym_score = (1.0 - clause_ratio) * atom_score + clause_ratio * clause_score
        else:
            clause_acts = atom_acts.new_zeros((atom_acts.size(0), self.num_clauses))
            sym_score = atom_score

        sym_scale = F.softplus(self.raw_sym_scale) + 1.0
        sym_bias = torch.sigmoid(self.sym_bias_logit)
        sym_logit = sym_scale * (sym_score - sym_bias)
        return sym_logit, sym_score, clause_acts

    def forward(
        self,
        x: torch.Tensor,
        atom_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Args:
            x: (B, D) scaled input features
            atom_mask: optional (B, K) or (1, K) binary mask for faithfulness ablation tests
        Returns:
            final_logit: (B, 1)
            details: dict containing sym_logit, neural_logit, alpha, sym_score, atom_acts, clause_acts
        """
        atom_acts = self.atoms(x)
        if atom_mask is not None:
            atom_acts = atom_acts * atom_mask

        sym_logit, sym_score, clause_acts = self.forward_symbolic_from_atoms(atom_acts)

        h = self.backbone(x)
        neural_logit = self.neural_head(h)

        # Gate features: neural latent + symbolic summaries
        if self.use_dynamic_gate:
            max_atom = atom_acts.max(dim=1, keepdim=True).values
            mean_atom = atom_acts.mean(dim=1, keepdim=True)
            max_clause = clause_acts.max(dim=1, keepdim=True).values
            gate_in = torch.cat([h, sym_score, max_atom, mean_atom, max_clause], dim=1)
            alpha = torch.sigmoid(self.gate_net(gate_in))  # (B, 1)
        else:
            alpha = torch.full((x.size(0), 1), 0.5, device=x.device, dtype=x.dtype)

        final_logit = alpha * sym_logit + (1.0 - alpha) * neural_logit

        details = {
            "sym_logit": sym_logit,
            "neural_logit": neural_logit,
            "alpha": alpha,
            "sym_score": sym_score,
            "atom_acts": atom_acts,
            "clause_acts": clause_acts,
        }
        return final_logit, details

    def compute_auxiliary_loss(
        self,
        details: Dict[str, torch.Tensor],
        targets: torch.Tensor,
        base_criterion: nn.Module,
        lambda_sym: float = 0.45,
        lambda_entropy: float = 0.0004,
        lambda_gate: float = 0.0008,
        lambda_clause_l1: float = 0.00005,
        lambda_clause_div: float = 0.0002,
    ) -> torch.Tensor:
        """
        Regularization & faithfulness losses (calibrated to FocalLoss magnitude ~5e-4):
          1. Auxiliary symbolic supervision: trains z_sym itself to be a strong fraud detector.
          2. Weight entropy penalty: prevents single-rule weight collapse while preserving differentiation.
          3. Gate symbolic-preference prior: encourages relying on rules when sufficient without collapsing alpha.
          4. Clause sparsity + diversity: keeps fuzzy-AND clauses multi-atom (2-4 atoms) and distinct.
        """
        # 1. Standalone symbolic branch supervision
        loss_sym = base_criterion(details["sym_logit"].view(-1), targets)

        # 2. Normalized Shannon entropy penalty (0 when uniform, 1 when collapsed to a single rule)
        w_atom, w_clause, _ = self.get_symbolic_weights()
        ent_atom = -(w_atom * torch.log(w_atom.clamp(min=1e-8))).sum() / np.log(self.num_atoms)
        if self.use_clauses:
            ent_clause = -(w_clause * torch.log(w_clause.clamp(min=1e-8))).sum() / np.log(self.num_clauses)
            loss_entropy = (1.0 - ent_atom) + (1.0 - ent_clause)
        else:
            loss_entropy = 1.0 - ent_atom

        # 3. Encourage meaningful symbolic reliance without forcing alpha into a rigid narrow band
        if self.use_dynamic_gate:
            alpha = details["alpha"].view(-1)
            loss_gate = ((0.60 - alpha).clamp(min=0.0) ** 2).mean()
        else:
            loss_gate = details["sym_logit"].new_tensor(0.0)

        # 4. Clause membership sparsity + pairwise cosine diversity + minimum-arity (~2 atoms) guard
        if self.use_clauses:
            u = self.clauses.get_memberships()  # (M, K)
            arity = u.sum(dim=1)
            loss_clause_l1 = ((arity - 2.5).abs()).mean() / self.num_atoms
            u_norm = F.normalize(u, p=2, dim=1)
            sim = u_norm @ u_norm.t()
            eye = torch.eye(self.num_clauses, device=u.device)
            loss_div = ((sim * (1.0 - eye)) ** 2).mean()
        else:
            loss_clause_l1 = details["sym_logit"].new_tensor(0.0)
            loss_div = details["sym_logit"].new_tensor(0.0)

        return (
            lambda_sym * loss_sym
            + lambda_entropy * loss_entropy
            + lambda_gate * loss_gate
            + lambda_clause_l1 * loss_clause_l1
            + lambda_clause_div * loss_div
        )

    def get_rule_summary(self) -> Dict[str, object]:
        """Return structured summary of learned atomic rules, clauses, and entropy metrics."""
        w_atom, w_clause, clause_ratio = self.get_symbolic_weights()
        w_atom_np = w_atom.detach().cpu().numpy()
        w_clause_np = w_clause.detach().cpu().numpy()
        thresholds_np = self.atoms.thresholds.detach().cpu().numpy()
        slopes_np = self.atoms.get_slopes().detach().cpu().numpy()

        norm_ent_atom = float(-(w_atom_np * np.log(np.clip(w_atom_np, 1e-12, 1.0))).sum() / np.log(self.num_atoms))
        norm_ent_clause = float(-(w_clause_np * np.log(np.clip(w_clause_np, 1e-12, 1.0))).sum() / np.log(self.num_clauses))

        atom_rows = []
        for i, spec in enumerate(self.rule_specs):
            atom_rows.append({
                "rule": spec["name"],
                "feature": spec["feature"],
                "operator": spec["operator"],
                "direction": float(spec["direction"]),
                "threshold": float(thresholds_np[i]),
                "slope": float(slopes_np[i]),
                "weight": float(w_atom_np[i]),
            })

        clause_descs = self.clauses.describe_clauses(self.atom_names)
        for m, desc in enumerate(clause_descs):
            desc["weight"] = float(w_clause_np[m])

        return {
            "atom_weight_normalized_entropy": norm_ent_atom,
            "clause_weight_normalized_entropy": norm_ent_clause,
            "max_atom_weight": float(w_atom_np.max()),
            "clause_mix_ratio": float(clause_ratio.item()),
            "atoms": atom_rows,
            "clauses": clause_descs,
        }

    def predict_with_explanation(
        self,
        x_norm: np.ndarray,
        threshold: float = 0.5,
    ) -> Dict[str, object]:
        """Single-pass real-time prediction + deterministic inline explanation."""
        self.eval()
        with torch.no_grad():
            t = torch.from_numpy(np.asarray(x_norm, dtype=np.float32)).unsqueeze(0)
            final_logit, details = self.forward(t)

            prob = float(torch.sigmoid(final_logit).item())
            sym_prob = float(torch.sigmoid(details["sym_logit"]).item())
            neural_prob = float(torch.sigmoid(details["neural_logit"]).item())
            alpha = float(details["alpha"].item())
            sym_score = float(details["sym_score"].item())
            atom_acts = details["atom_acts"][0].cpu().numpy()
            clause_acts = details["clause_acts"][0].cpu().numpy()

            w_atom, w_clause, _ = self.get_symbolic_weights()
            w_atom_np = w_atom.cpu().numpy()
            w_clause_np = w_clause.cpu().numpy()
            thresholds_np = self.atoms.thresholds.cpu().numpy()
            slopes_np = self.atoms.get_slopes().cpu().numpy()

        x_vec = np.asarray(x_norm, dtype=np.float64)
        atom_details = {}
        fired_atoms = []
        for i, spec in enumerate(self.rule_specs):
            val = float(x_vec[int(spec["idx"])])
            thr = float(thresholds_np[i])
            op = str(spec["operator"])
            fired = (val > thr) if op == ">" else (val < thr)
            if fired:
                fired_atoms.append(str(spec["name"]))
            margin = (val - thr) if op == ">" else (thr - val)
            atom_details[str(spec["name"])] = {
                "fired": bool(fired),
                "activation": float(atom_acts[i]),
                "value": val,
                "threshold": thr,
                "operator": op,
                "feature": str(spec["feature"]),
                "slope": float(slopes_np[i]),
                "weight": float(w_atom_np[i]),
                "signed_margin": float(margin),
            }

        clause_descs = self.clauses.describe_clauses(self.atom_names)
        clause_details = []
        fired_clauses = []
        for m, desc in enumerate(clause_descs):
            act_m = float(clause_acts[m])
            fired_m = act_m >= 0.5
            if fired_m:
                fired_clauses.append(desc["clause_id"])
            clause_details.append({
                "clause_id": desc["clause_id"],
                "expression": desc["expression"],
                "activation": act_m,
                "fired": bool(fired_m),
                "weight": float(w_clause_np[m]),
            })

        decision_mode = "Rule-Dominated" if alpha >= 0.5 else "Neural-Assisted Anomaly"
        return {
            "prediction": "FRAUD" if prob >= threshold else "LEGITIMATE",
            "confidence": prob,
            "threshold": float(threshold),
            "symbolic_confidence": sym_prob,
            "neural_confidence": neural_prob,
            "symbolic_score": sym_score,
            "gate_alpha": alpha,
            "decision_mode": decision_mode,
            "fired_atoms": fired_atoms,
            "fired_clauses": fired_clauses,
            "atoms": atom_details,
            "clauses": clause_details,
        }
