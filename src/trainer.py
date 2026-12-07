"""Fast, deterministic PyTorch training loop with validation PR-AUC early stopping."""
from copy import deepcopy
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score


def set_seed(seed: int = 42, num_threads: Optional[int] = None) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if num_threads is not None:
        torch.set_num_threads(num_threads)


def predict_proba(model: nn.Module, X: np.ndarray, batch_size: int = 4096) -> np.ndarray:
    """Predict fraud probabilities from a logits-outputting model."""
    model.eval()
    n = len(X)
    out_probs = np.empty(n, dtype=np.float64)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            xb = torch.from_numpy(X[start : start + batch_size])
            raw = model(xb)
            logits = raw[0] if isinstance(raw, tuple) else raw
            probs = torch.sigmoid(logits.view(-1)).cpu().numpy()
            out_probs[start : start + len(probs)] = probs
    return out_probs


def train_torch_model(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    criterion: nn.Module,
    epochs: int = 30,
    batch_size: int = 512,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 8,
    seed: int = 42,
    aux_loss_fn: Optional[Callable[[nn.Module, tuple, torch.Tensor], torch.Tensor]] = None,
    tag: str = "Model",
) -> Tuple[nn.Module, Dict[str, object]]:
    """
    Train model on 100% real data using fast tensor-index batching.
    Restores best weights according to Validation PR-AUC.
    """
    set_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

    X_tr_t = torch.from_numpy(X_train)
    y_tr_t = torch.from_numpy(y_train)
    n_train = len(X_train)

    best_val_prauc = -1.0
    best_epoch = 0
    best_state = deepcopy(model.state_dict())
    no_improve = 0

    history = {"train_loss": [], "val_pr_auc": []}
    rng = np.random.default_rng(seed)

    for epoch in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(n_train)
        total_loss = 0.0
        n_batches = 0

        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            xb = X_tr_t[idx]
            yb = y_tr_t[idx]
            if len(xb) < 2:
                continue  # avoid BatchNorm1d error on singleton tail batch

            optimizer.zero_grad(set_to_none=True)
            out = model(xb)
            logits = out[0] if isinstance(out, tuple) else out
            loss = criterion(logits.view(-1), yb)
            if aux_loss_fn is not None and isinstance(out, tuple):
                loss = loss + aux_loss_fn(model, out, yb)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            total_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        avg_loss = total_loss / max(n_batches, 1)
        val_probs = predict_proba(model, X_val)
        val_prauc = float(average_precision_score(y_val, val_probs))

        history["train_loss"].append(avg_loss)
        history["val_pr_auc"].append(val_prauc)

        if val_prauc > best_val_prauc + 1e-5:
            best_val_prauc = val_prauc
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1

        if epoch % 5 == 0 or epoch == 1 or epoch == epochs:
            print(
                f"  [{tag}] Epoch {epoch:>2}/{epochs} | "
                f"train_loss={avg_loss:.5f} | val_PR-AUC={val_prauc:.4f} (best={best_val_prauc:.4f}@{best_epoch})",
                flush=True,
            )

        if no_improve >= patience:
            print(f"  [{tag}] Early stopping at epoch {epoch} (best={best_val_prauc:.4f}@{best_epoch})", flush=True)
            break

    model.load_state_dict(best_state)
    return model, {
        "best_epoch": best_epoch,
        "best_val_pr_auc": best_val_prauc,
        "history": history,
    }
