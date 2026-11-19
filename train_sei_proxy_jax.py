#script to train a JAX proxy on SEI scores
import argparse
import json
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax
import orbax.checkpoint as ocp

from gfnx.networks.reward_models import EqxTransformerRewardModel


def parse_args():
    p = argparse.ArgumentParser(description="Train a JAX proxy on SEI scores.")
    p.add_argument("--train-seq-tokens", type=str, default="/home/hmuhammad/flow/sei_scores_train/seq_tokens_train.npy")
    p.add_argument("--train-scores", type=str, default="/home/hmuhammad/flow/sei_scores_train/sei_scores_h3k4me3mean_train.npy")
    p.add_argument("--val-seq-tokens", type=str, default="/home/hmuhammad/flow/sei_scores_valid/seq_tokens_valid.npy")
    p.add_argument("--val-scores", type=str, default="/home/hmuhammad/flow/sei_scores_valid/sei_scores_h3k4me3mean_valid.npy")
    p.add_argument("--test-seq-tokens", type=str, default="/home/hmuhammad/flow/sei_scores_test/seq_tokens_test.npy")
    p.add_argument("--test-scores", type=str, default="/home/hmuhammad/flow/sei_scores_test/sei_scores_h3k4me3mean_test.npy")
    p.add_argument("--save-dir", type=str, default="sei_proxy_jax_ckpt")

    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--eval-batch-size", type=int, default=8)
    p.add_argument("--num-epochs", type=int, default=50)
    p.add_argument("--learning-rate", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=1e-6)
    p.add_argument("--early-stop-tol", type=int, default=8)

    # Transformer params (aligned with gfnx.networks.Encoder signature)
    p.add_argument("--embedding-size", type=int, default=128)
    p.add_argument("--hidden-size", type=int, default=128)
    p.add_argument("--intermediate-size", type=int, default=256)
    p.add_argument("--num-layers", type=int, default=4)
    p.add_argument("--num-heads", type=int, default=8)
    p.add_argument("--dropout-rate", type=float, default=0.1)
    p.add_argument("--attention-dropout-rate", type=float, default=0.1)
    p.add_argument(
        "--max-attn-gb",
        type=float,
        default=2.0,
        help="Auto-reduce train batch size if estimated attention logits exceed this.",
    )
    return p.parse_args()


def load_xy(seq_path: str, score_path: str, split_name: str):
    x = np.load(seq_path)
    y = np.load(score_path)
    if x.ndim != 2:
        raise ValueError(f"{split_name}: expected seq tokens shape [N, L], got {x.shape}")
    if y.ndim != 1:
        y = y.squeeze()
        if y.ndim != 1:
            raise ValueError(f"{split_name}: expected scores shape [N] or [N,1], got {y.shape}")
    if x.shape[0] != y.shape[0]:
        raise ValueError(f"{split_name}: seq count ({x.shape[0]}) != score count ({y.shape[0]})")
    return x.astype(np.int32), y.astype(np.float32)


@eqx.filter_jit
def train_step(model, opt_state, x_batch, y_batch, keys, optimizer):
    def loss_fn(m):
        preds = jax.vmap(lambda x, k: m(x, enable_dropout=True, key=k))(x_batch, keys).squeeze(-1)
        return optax.losses.squared_error(preds, y_batch).mean()

    loss, grads = eqx.filter_value_and_grad(loss_fn)(model)
    updates, opt_state = optimizer.update(grads, opt_state, eqx.filter(model, eqx.is_array))
    model = eqx.apply_updates(model, updates)
    return model, opt_state, loss


@eqx.filter_jit
def eval_step(model, x_batch, y_batch):
    preds = jax.vmap(lambda x: model(x, enable_dropout=False, key=None))(x_batch).squeeze(-1)
    mse = optax.losses.squared_error(preds, y_batch).mean()
    mae = jnp.abs(preds - y_batch).mean()
    return mse, mae


@eqx.filter_jit
def predict_step(model, x_batch):
    return jax.vmap(lambda x: model(x, enable_dropout=False, key=None))(x_batch).squeeze(-1)


def eval_dataset(model, x_data, y_data, batch_size: int):
    mses = []
    maes = []
    for start in range(0, x_data.shape[0], batch_size):
        end = min(start + batch_size, x_data.shape[0])
        xb = jnp.asarray(x_data[start:end])
        yb = jnp.asarray(y_data[start:end])
        mse, mae = eval_step(model, xb, yb)
        mses.append(float(mse))
        maes.append(float(mae))
    return float(np.mean(mses)), float(np.mean(maes))


def predict_dataset(model, x_data, batch_size: int) -> np.ndarray:
    preds = []
    for start in range(0, x_data.shape[0], batch_size):
        end = min(start + batch_size, x_data.shape[0])
        xb = jnp.asarray(x_data[start:end])
        pb = predict_step(model, xb)
        preds.append(np.asarray(pb, dtype=np.float32))
    return np.concatenate(preds, axis=0)


def rankdata_average_ties(x: np.ndarray) -> np.ndarray:
    """Rank data with average ranks for ties (1-indexed ranks)."""
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_x = x[order]
    n = x.shape[0]
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)  # 1-indexed average rank
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_pred - y_true
    mse = float(np.mean(err**2))
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(mse))
    var = float(np.var(y_true))
    r2 = float(1.0 - mse / max(var, 1e-12))
    pearson = float(np.corrcoef(y_true, y_pred)[0, 1]) if y_true.shape[0] > 1 else 0.0
    ry = rankdata_average_ties(y_true)
    rp = rankdata_average_ties(y_pred)
    spearman = float(np.corrcoef(ry, rp)[0, 1]) if y_true.shape[0] > 1 else 0.0
    return {
        "mse": mse,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "pearson": pearson,
        "spearman": spearman,
    }


def topk_metrics(y_true: np.ndarray, y_pred: np.ndarray, fracs=(0.01, 0.05, 0.1)) -> dict[str, float]:
    n = y_true.shape[0]
    out: dict[str, float] = {}
    global_mean = float(np.mean(y_true))
    true_order = np.argsort(-y_true)
    pred_order = np.argsort(-y_pred)
    for frac in fracs:
        k = max(1, int(round(frac * n)))
        true_top = set(true_order[:k].tolist())
        pred_top = pred_order[:k]
        hit = sum(int(i in true_top) for i in pred_top)
        precision_at_k = hit / k
        pred_top_true_mean = float(np.mean(y_true[pred_top]))
        enrichment = pred_top_true_mean / max(global_mean, 1e-12)
        key = f"top{int(frac * 100)}"
        out[f"{key}_k"] = float(k)
        out[f"{key}_precision"] = float(precision_at_k)
        out[f"{key}_true_mean"] = pred_top_true_mean
        out[f"{key}_enrichment"] = float(enrichment)
    return out


def estimate_attn_logits_gb(batch_size: int, seq_len: int, num_heads: int, dtype_bytes: int = 4) -> float:
    nbytes = batch_size * num_heads * seq_len * seq_len * dtype_bytes
    return nbytes / (1024**3)


def save_plots(save_dir: Path, history: dict[str, list[float]]) -> None:
    epochs = np.arange(1, len(history["train_mse"]) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_mse"], label="train_mse")
    plt.plot(epochs, history["val_mse"], label="val_mse")
    plt.plot(epochs, history["test_mse"], label="test_mse")
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.title("Proxy Training MSE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_dir / "mse_curve.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["val_mae"], label="val_mae")
    plt.plot(epochs, history["test_mae"], label="test_mae")
    plt.xlabel("Epoch")
    plt.ylabel("MAE")
    plt.title("Proxy Validation/Test MAE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_dir / "mae_curve.png", dpi=150)
    plt.close()


def save_pred_plots(save_dir: Path, split: str, y_true: np.ndarray, y_pred: np.ndarray) -> None:
    # Scatter plot
    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, y_pred, s=8, alpha=0.25)
    mn = min(float(y_true.min()), float(y_pred.min()))
    mx = max(float(y_true.max()), float(y_pred.max()))
    plt.plot([mn, mx], [mn, mx], "r--", linewidth=1)
    plt.xlabel("True score")
    plt.ylabel("Predicted score")
    plt.title(f"{split.upper()} Pred vs True")
    plt.tight_layout()
    plt.savefig(save_dir / f"{split}_pred_vs_true.png", dpi=150)
    plt.close()

    # Distribution overlay
    plt.figure(figsize=(7, 4))
    plt.hist(y_true, bins=60, alpha=0.6, density=True, label="true")
    plt.hist(y_pred, bins=60, alpha=0.6, density=True, label="pred")
    plt.xlabel("SEI score")
    plt.ylabel("Density")
    plt.title(f"{split.upper()} Score Distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_dir / f"{split}_score_hist.png", dpi=150)
    plt.close()


def main():
    args = parse_args()
    rng = jax.random.PRNGKey(args.seed)

    x_train, y_train = load_xy(args.train_seq_tokens, args.train_scores, "train")
    x_val, y_val = load_xy(args.val_seq_tokens, args.val_scores, "val")
    x_test, y_test = load_xy(args.test_seq_tokens, args.test_scores, "test")
    seq_len = x_train.shape[1]
    if x_val.shape[1] != seq_len or x_test.shape[1] != seq_len:
        raise ValueError("All splits must have the same sequence length.")
    n = x_train.shape[0] + x_val.shape[0] + x_test.shape[0]
    print(
        f"Loaded datasets: train={x_train.shape[0]}, val={x_val.shape[0]}, "
        f"test={x_test.shape[0]}, seq_len={seq_len}"
    )

    # Sanity checks for DNA tokens.
    tmin = min(x_train.min(), x_val.min(), x_test.min())
    tmax = max(x_train.max(), x_val.max(), x_test.max())
    if tmin < 0 or tmax > 3:
        print(f"Warning: token range is [{tmin}, {tmax}], expected [0,3].")

    rng_np = np.random.default_rng(args.seed)

    print(f"Target range train: [{y_train.min():.6f}, {y_train.max():.6f}]")
    est_gb = estimate_attn_logits_gb(args.batch_size, seq_len, args.num_heads, dtype_bytes=4)
    if est_gb > args.max_attn_gb:
        safe_bs = max(1, int(args.batch_size * args.max_attn_gb / est_gb))
        print(
            f"Batch size {args.batch_size} is likely too large for seq_len={seq_len} "
            f"(estimated attention logits ~{est_gb:.2f} GB). "
            f"Auto-reducing batch size to {safe_bs}."
        )
        args.batch_size = safe_bs
    if args.eval_batch_size <= 0:
        args.eval_batch_size = args.batch_size

    # Build model
    rng, init_key = jax.random.split(rng)
    model = EqxTransformerRewardModel(
        encoder_params={
            "vocab_size": 5,  # A/C/G/T + PAD
            "max_length": int(seq_len),
            "embedding_size": args.embedding_size,
            "hidden_size": args.hidden_size,
            "intermediate_size": args.intermediate_size,
            "num_layers": args.num_layers,
            "num_heads": args.num_heads,
            "dropout_rate": args.dropout_rate,
            "attention_dropout_rate": args.attention_dropout_rate,
            "pad_id": 4,
        },
        output_dim=1,
        offset=0.0,
        key=init_key,
    )

    optimizer = optax.adamw(
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

    best_model = model
    best_val = np.inf
    no_improve = 0
    history = {"train_mse": [], "val_mse": [], "val_mae": [], "test_mse": [], "test_mae": []}

    train_size = x_train.shape[0]
    for epoch in range(args.num_epochs):
        # Shuffle train every epoch
        perm = rng_np.permutation(train_size)
        x_train = x_train[perm]
        y_train = y_train[perm]

        train_losses = []
        for start in range(0, train_size, args.batch_size):
            end = min(start + args.batch_size, train_size)
            xb = jnp.asarray(x_train[start:end])
            yb = jnp.asarray(y_train[start:end])
            rng, batch_key = jax.random.split(rng)
            keys = jax.random.split(batch_key, xb.shape[0])
            model, opt_state, loss = train_step(model, opt_state, xb, yb, keys, optimizer)
            train_losses.append(float(loss))

        mean_train = float(np.mean(train_losses)) if train_losses else np.nan
        mean_val_mse, mean_val_mae = eval_dataset(model, x_val, y_val, args.eval_batch_size)
        mean_test_mse, mean_test_mae = eval_dataset(model, x_test, y_test, args.eval_batch_size)
        history["train_mse"].append(mean_train)
        history["val_mse"].append(mean_val_mse)
        history["val_mae"].append(mean_val_mae)
        history["test_mse"].append(mean_test_mse)
        history["test_mae"].append(mean_test_mae)

        print(
            f"Epoch {epoch + 1:03d}/{args.num_epochs} | "
            f"train_mse={mean_train:.6f} | val_mse={mean_val_mse:.6f} | "
            f"val_mae={mean_val_mae:.6f} | test_mse={mean_test_mse:.6f} | test_mae={mean_test_mae:.6f}"
        )

        if mean_val_mse < best_val:
            best_val = mean_val_mse
            best_model = model
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= args.early_stop_tol:
                print(f"Early stopping at epoch {epoch + 1}")
                break

    # Save model - Convert to absolute path for Orbax
    save_dir = Path(args.save_dir).resolve()  # This converts to absolute path
    save_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving to absolute path: {save_dir}")

    # Try Orbax checkpoint with absolute path
    try:
        ckpt = ocp.AsyncCheckpointer(ocp.StandardCheckpointHandler())
        model_path = save_dir / "model"
        print(f"Saving model to: {model_path}")
        ckpt.save(model_path, args=ocp.args.StandardSave(best_model))
        ckpt.wait_until_finished()
        print("Model saved successfully with Orbax")
    except Exception as e:
        print(f"Orbax checkpoint failed: {e}")
        print("Falling back to pickle save...")
        
        # Fallback: Save with pickle
        import pickle
        with open(save_dir / "model.pkl", "wb") as f:
            pickle.dump(best_model, f)
        print(f"Model saved to {save_dir / 'model.pkl'}")
        
        # Also try equinox format
        try:
            eqx.tree_serialise_leaves(save_dir / "model.eqx", best_model)
            print(f"Model saved to {save_dir / 'model.eqx'}")
        except:
            print("Equinox serialization failed, but pickle worked")

    # Save plots and metrics (these will work fine)
    save_plots(save_dir, history)
    np.savez(
        save_dir / "metrics_history.npz",
        train_mse=np.array(history["train_mse"], dtype=np.float32),
        val_mse=np.array(history["val_mse"], dtype=np.float32),
        val_mae=np.array(history["val_mae"], dtype=np.float32),
        test_mse=np.array(history["test_mse"], dtype=np.float32),
        test_mae=np.array(history["test_mae"], dtype=np.float32),
    )

    best_epoch = int(np.argmin(np.array(history["val_mse"])) + 1)
    # Final diagnostics with best model
    val_pred = predict_dataset(best_model, x_val, args.eval_batch_size)
    test_pred = predict_dataset(best_model, x_test, args.eval_batch_size)
    train_mean_baseline = float(np.mean(y_train))
    val_baseline = np.full_like(y_val, train_mean_baseline)
    test_baseline = np.full_like(y_test, train_mean_baseline)

    val_metrics = regression_metrics(y_val, val_pred)
    test_metrics = regression_metrics(y_test, test_pred)
    val_baseline_metrics = regression_metrics(y_val, val_baseline)
    test_baseline_metrics = regression_metrics(y_test, test_baseline)
    val_topk = topk_metrics(y_val, val_pred)
    test_topk = topk_metrics(y_test, test_pred)

    np.savez(
        save_dir / "predictions_best_model.npz",
        val_true=y_val,
        val_pred=val_pred,
        test_true=y_test,
        test_pred=test_pred,
    )
    save_pred_plots(save_dir, "val", y_val, val_pred)
    save_pred_plots(save_dir, "test", y_test, test_pred)

    # Save metadata for reproducibility / reward wrapper integration.
    meta = {
        "paths": {
            "train_seq_tokens": args.train_seq_tokens,
            "train_scores": args.train_scores,
            "val_seq_tokens": args.val_seq_tokens,
            "val_scores": args.val_scores,
            "test_seq_tokens": args.test_seq_tokens,
            "test_scores": args.test_scores,
        },
        "num_sequences": int(n),
        "seq_len": int(seq_len),
        "train_size": int(x_train.shape[0]),
        "val_size": int(x_val.shape[0]),
        "test_size": int(x_test.shape[0]),
        "best_val_mse": float(best_val),
        "best_epoch": best_epoch,
        "best_test_mse": float(history["test_mse"][best_epoch - 1]),
        "best_test_mae": float(history["test_mae"][best_epoch - 1]),
        "diagnostics": {
            "train_mean_baseline": train_mean_baseline,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "val_baseline_metrics": val_baseline_metrics,
            "test_baseline_metrics": test_baseline_metrics,
            "val_topk": val_topk,
            "test_topk": test_topk,
        },
        "model": {
            "vocab_size": 5,
            "max_length": int(seq_len),
            "embedding_size": args.embedding_size,
            "hidden_size": args.hidden_size,
            "intermediate_size": args.intermediate_size,
            "num_layers": args.num_layers,
            "num_heads": args.num_heads,
            "dropout_rate": args.dropout_rate,
            "attention_dropout_rate": args.attention_dropout_rate,
            "pad_id": 4,
            "output_dim": 1,
            "offset": 0.0,
        },
        "optimizer": {
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "batch_size": args.batch_size,
            "eval_batch_size": args.eval_batch_size,
            "max_attn_gb": args.max_attn_gb,
            "num_epochs": args.num_epochs,
            "early_stop_tol": args.early_stop_tol,
            "seed": args.seed,
        },
    }
    (save_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"All saved files are in: {save_dir}")
    print(f"  - Model: {save_dir / 'model'} or {save_dir / 'model.pkl'}")
    print(f"  - Plots: {save_dir / 'mse_curve.png'} and {save_dir / 'mae_curve.png'}")
    print(f"  - Pred plots: {save_dir / 'val_pred_vs_true.png'} and {save_dir / 'test_pred_vs_true.png'}")
    print(f"  - Metrics: {save_dir / 'metrics_history.npz'}")
    print(f"  - Predictions: {save_dir / 'predictions_best_model.npz'}")
    print(f"  - Metadata: {save_dir / 'meta.json'}")



if __name__ == "__main__":
    main()

