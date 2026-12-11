"""Out-of-fold p(y|x) for the guidance tilt.

Why: an ordinary classifier scores its own training sequences with p(y|x) >> what it gives unseen sequences
(your diagnose output: train acc 0.75-0.91 vs valid/test 0.10-0.28). A tilt built from those train scores
mostly encodes *which training sequences the classifier memorised*, which says nothing about novel generated
sequences. Here every training sequence is scored by a classifier that never saw it (K-fold cross-fitting),
and each fold's model is early-stopped on the official valid split by NLL, which also fixes the calibration.

Saves a dict {'train': p_oof [N_train], 'valid': p [N_valid], 'test': p [N_test]} of true-class probabilities
(valid/test = average of the K fold models' probabilities), to be passed to dgm_train_guidance.py --r_probs.
The original classifier stays your FBD judge; nothing here changes it.

  python training/dgm_crossfit_classifier.py --data_path data/DeepFlyBrain_data.pkl --out checkpoints/oof_probs.pt
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # repo root, so `architectures`, `utils`, `sampling` import
import argparse
import copy
import time

import numpy as np
import torch
import torch.nn.functional as F

from architectures.dna_model import CNNModel
from utils.dgm_utils import load_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", default="data/DeepFlyBrain_data.pkl")
    ap.add_argument("--num_classes", type=int, default=81)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--stacks", type=int, default=1)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--max_epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--classes", type=int, nargs="+", default=[1, 2, 3, 4, 5], help="only used for the printed summary")
    ap.add_argument("--gammas_minus_1", type=float, nargs="+", default=[1, 2, 4])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    dev = a.device
    torch.manual_seed(a.seed)
    rs = np.random.RandomState(a.seed)

    x_tr, y_tr = load_split(a.data_path, "train")
    x_va, y_va = load_split(a.data_path, "valid")
    x_te, y_te = load_split(a.data_path, "test")
    x_tr_d, y_tr_d = x_tr.to(dev), y_tr.to(dev)
    x_va_d, y_va_d = x_va.to(dev), y_va.to(dev)

    # stratified fold assignment
    fold = np.zeros(len(y_tr), dtype=int)
    for c in np.unique(y_tr.numpy()):
        idx = np.where(y_tr.numpy() == c)[0]
        fold[rs.permutation(idx)] = np.arange(len(idx)) % a.folds
    fold = torch.from_numpy(fold)

    @torch.no_grad()
    def probs(model, x, bs=2048):
        model.eval()
        return torch.cat([F.softmax(model(x[i:i + bs].to(dev)).float(), -1).cpu() for i in range(0, len(x), bs)])

    p_oof = torch.zeros(len(y_tr))
    p_va_sum = torch.zeros(len(y_va), a.num_classes)
    p_te_sum = torch.zeros(len(y_te), a.num_classes)
    t0 = time.time()
    for k in range(a.folds):
        tr_idx = torch.where(fold != k)[0].to(dev)
        model = CNNModel(vocab_size=4, hidden_dim=a.hidden, num_cnn_stacks=a.stacks, p_dropout=a.dropout,
                         num_classes=a.num_classes, classifier=True, clean_data=True).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
        best, best_state, bad = 1e9, None, 0
        for ep in range(a.max_epochs):
            model.train()
            perm = tr_idx[torch.randperm(len(tr_idx), device=dev)]
            for i in range(0, len(perm), a.batch_size):
                b = perm[i:i + a.batch_size]
                loss = F.cross_entropy(model(x_tr_d[b]), y_tr_d[b])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                lg = torch.cat([model(x_va_d[i:i + 2048]).float() for i in range(0, len(x_va_d), 2048)])
                vnll = F.cross_entropy(lg, y_va_d).item()
                vacc = (lg.argmax(-1) == y_va_d).float().mean().item()
            if vnll < best - 1e-4:
                best, best_state, bad, best_ep, best_acc = vnll, copy.deepcopy(model.state_dict()), 0, ep + 1, vacc
            else:
                bad += 1
                if bad >= a.patience:
                    break
        model.load_state_dict(best_state)
        held = torch.where(fold == k)[0]
        pk = probs(model, x_tr[held])
        p_oof[held] = pk.gather(1, y_tr[held][:, None]).squeeze(1)
        p_va_sum += probs(model, x_va)
        p_te_sum += probs(model, x_te)
        print(f"fold {k + 1}/{a.folds}: best epoch {best_ep}, valid NLL {best:.3f}, valid acc {best_acc:.3f} ({time.time() - t0:.0f}s)")

    p_va, p_te = p_va_sum / a.folds, p_te_sum / a.folds
    def auroc(score, pos):  # one-vs-rest AUROC by ranks (Mann-Whitney)
        n_pos = int(pos.sum())
        n_neg = len(pos) - n_pos
        if n_pos == 0 or n_neg == 0:
            return float("nan")
        ranks = torch.empty(len(score))
        ranks[score.argsort()] = torch.arange(1, len(score) + 1, dtype=torch.float)
        return ((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)).item()

    te_auroc = torch.tensor([auroc(p_te[:, k], y_te == k) for k in range(a.num_classes)])
    te_acc = torch.tensor([(p_te[y_te == k].argmax(-1) == k).float().mean().item() if (y_te == k).any() else float("nan")
                           for k in range(a.num_classes)])
    out = {
        "train": p_oof,
        "valid": p_va.gather(1, y_va[:, None]).squeeze(1),
        "test": p_te.gather(1, y_te[:, None]).squeeze(1),
        "test_auroc": te_auroc,
        "test_acc": te_acc,
        "args": vars(a),
    }
    torch.save(out, a.out)
    print(f"saved {a.out}")
    print(f"ensemble: valid NLL {F.nll_loss(p_va.clamp_min(1e-9).log(), y_va).item():.3f} acc {(p_va.argmax(-1) == y_va).float().mean():.3f}"
          f" | test NLL {F.nll_loss(p_te.clamp_min(1e-9).log(), y_te).item():.3f} acc {(p_te.argmax(-1) == y_te).float().mean():.3f}")

    print("\nMean p(y|x) of the true class: out-of-fold train vs valid vs test  (these should now agree)")
    for c in a.classes:
        m = lambda y: y == c - 1
        print(f"  class {c}: oof-train {out['train'][m(y_tr)].mean():.3f}   valid {out['valid'][m(y_va)].mean():.3f}   test {out['test'][m(y_te)].mean():.3f}")
    print("\nHeld-out recognisability of the chosen classes (test split; ensemble of fold models)")
    for c in a.classes:
        print(f"  class {c}: n_test {int((y_te == c - 1).sum()):>4}  accuracy {te_acc[c - 1]:.3f}  one-vs-rest AUROC {te_auroc[c - 1]:.3f}")
    ok = [(te_auroc[k].item(), k + 1, int((y_te == k).sum())) for k in range(a.num_classes) if (y_te == k).sum() >= 80]
    ok.sort(reverse=True)
    print("  best classes by test AUROC (n_test >= 80): " + ", ".join(f"{c}({au:.2f}, n={n})" for au, c, n in ok[:12]))
    print("\nESS fraction of r = p^(gamma-1)/mean and max r (out-of-fold train scores)")
    for c in a.classes:
        p = out["train"][y_tr == c - 1]
        cells = []
        for g in a.gammas_minus_1:
            r = p ** g
            r = r / r.mean()
            cells.append(f"g-1={g:g}: ESS {100 * (r.sum() ** 2 / (r ** 2).sum() / len(r)).item():5.1f}%  max r {r.max().item():6.1f}")
        print(f"  class {c}: " + " | ".join(cells))


if __name__ == "__main__":
    main()