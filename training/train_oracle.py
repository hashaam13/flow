"""Train a properly validated evaluation oracle, for the within-dataset control.

The claim is that FBD's reference sensitivity comes from the embedding network having memorised its
training split. The fly-brain-vs-melanoma contrast supports that, but it changes the dataset and the oracle
at once. This script removes the confound: it trains a classifier on the SAME fly brain training split, in
the same role as the released one, but early-stopped on the official validation split so it does not
memorise. Recomputing FBD with its embeddings on the SAME generated samples isolates the oracle as the only
changed variable.

The same script trains the OPPOSITE control. --save_at turns off early stopping and saves a checkpoint at
each listed epoch, reporting its train-minus-held-out gap. Those checkpoints differ from one another in
nothing but training duration, so re-running dgm_eval.py with each one gives a gap ladder from a single
run - which is what turns the selection-shift plot from a few scattered conditions into a dose-response.
With the default dropout and weight decay the gap may not grow far; --dropout 0 --wd 0 lets it, and the
honest description of the difference from the validated oracle becomes "regularisation and early stopping
disabled" rather than "trained longer". Try it regularised first and look at the printed ladder.

The checkpoint is written in the format load_classifier() expects, so it drops straight into
  dgm_eval.py --clfA <this checkpoint> --hiddenA <hidden> --stacksA <stacks>

  # validated oracle (early-stopped on the official validation split)
  python training/train_oracle.py --out checkpoints/oracle_flybrain_validated.pth

  # deliberately overfit ladder, same architecture and data
  python training/train_oracle.py --save_at 5 15 40 80 --dropout 0 --wd 0 \
      --out_prefix checkpoints/fb_oracle_ep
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
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--stacks", type=int, default=1, help="match the released oracle's architecture")
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--max_epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--save_at", type=int, nargs="+", default=None,
                    help="epochs at which to save a checkpoint and report its memorisation gap. Switches "
                         "off early stopping and switches on the ladder mode described in the docstring. "
                         "Requires --out_prefix instead of --out.")
    ap.add_argument("--out_prefix", default=None, help="with --save_at: checkpoints are <prefix><epoch>.ckpt")
    ap.add_argument("--dataset_name", default="fly brain", help="only used in the printed fig_config snippet")
    ap.add_argument("--classes", type=int, nargs="+", default=[1, 2, 3, 4, 5], help="only for the printed summary")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="checkpoint path (not used with --save_at)")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if bool(a.save_at) == bool(a.out):
        ap.error("give either --out (validated oracle) or --save_at with --out_prefix (overfit ladder)")
    if a.save_at and not a.out_prefix:
        ap.error("--save_at needs --out_prefix")
    dev = a.device
    torch.manual_seed(a.seed)

    x_tr, y_tr = load_split(a.data_path, "train")
    x_va, y_va = load_split(a.data_path, "valid")
    x_te, y_te = load_split(a.data_path, "test")
    x_ho, y_ho = torch.cat([x_va, x_te]), torch.cat([y_va, y_te])
    x_tr, y_tr = x_tr.to(dev), y_tr.to(dev)
    x_va, y_va = x_va.to(dev), y_va.to(dev)
    print(f"{len(x_tr)} train / {len(x_va)} valid / {len(x_te)} test, {a.num_classes} classes")

    model = CNNModel(vocab_size=4, hidden_dim=a.hidden, num_cnn_stacks=a.stacks, p_dropout=a.dropout,
                     num_classes=a.num_classes, classifier=True, clean_data=True).to(dev)
    print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)

    @torch.no_grad()
    def logits_of(x, bs=2048):
        model.eval()
        return torch.cat([model(x[i:i + bs].to(dev)).float().cpu() for i in range(0, len(x), bs)])

    def per_class(lg, y):
        return {c: (lg[y == c - 1].argmax(-1) == c - 1).float().mean().item() for c in a.classes}

    n_epochs = max(a.save_at) if a.save_at else a.max_epochs
    best, best_state, bad, best_ep, ladder = 1e9, None, 0, 0, []
    t0 = time.time()
    for ep in range(n_epochs):
        model.train()
        perm = torch.randperm(len(x_tr), device=dev)
        for i in range(0, len(perm), a.batch_size):
            b = perm[i:i + a.batch_size]
            loss = F.cross_entropy(model(x_tr[b]), y_tr[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        if a.save_at:                      # ladder mode: no early stopping, several checkpoints
            if ep + 1 not in a.save_at:
                if (ep + 1) % 5 == 0:
                    print(f"  epoch {ep + 1:>3}  ({time.time() - t0:.0f}s)")
                continue
            atr, aho = per_class(logits_of(x_tr.cpu()), y_tr.cpu()), per_class(logits_of(x_ho), y_ho)
            gap = sum(atr[c] - aho[c] for c in a.classes) / len(a.classes)
            path = f"{a.out_prefix}{ep + 1}.ckpt"
            torch.save({"state_dict": {"model." + k: v for k, v in model.state_dict().items()},
                        "args": vars(a), "epoch": ep + 1, "mem_gap": gap}, path)
            ladder.append((ep + 1, atr, aho, gap, path))
            print(f"epoch {ep + 1:>3}  train {sum(atr.values()) / len(atr):.3f}  held-out "
                  f"{sum(aho.values()) / len(aho):.3f}  GAP {gap:.3f}  -> {path}  "
                  f"({time.time() - t0:.0f}s)")
            continue

        lg = logits_of(x_va.cpu())
        vnll = F.cross_entropy(lg, y_va.cpu()).item()
        vacc = (lg.argmax(-1) == y_va.cpu()).float().mean().item()
        print(f"epoch {ep + 1:>3}  valid NLL {vnll:.4f}  valid acc {vacc:.4f}  ({time.time() - t0:.0f}s)")
        if vnll < best - 1e-4:
            best, best_state, bad, best_ep = vnll, copy.deepcopy(model.state_dict()), 0, ep + 1
            continue
        bad += 1
        if bad >= a.patience:
            print(f"early stop at epoch {ep + 1}; best was epoch {best_ep}")
            break

    if a.save_at:
        print("\nMemorisation ladder. These checkpoints differ from one another only in training duration.")
        print(f"{'epoch':>6} {'gap':>8}   per-class train / held-out")
        for ep_, atr, aho, gap, _ in ladder:
            print(f"{ep_:>6} {gap:>8.3f}   " + "  ".join(f"c{c}: {atr[c]:.2f}/{aho[c]:.2f}" for c in a.classes))
        print("\nFor reference: released fly brain oracle 0.580, validated 0.106.")
        if ladder and max(l[3] for l in ladder) < 0.25:
            print("WARNING: no checkpoint reached a gap of 0.25. Rerun with --dropout 0 --wd 0 or extend "
                  "--save_at; a ladder this flat cannot separate the conditions.")
        print("\n--- REAL_ACC entries for fig_config.py (FLOOR comes from each dgm_eval run) ---")
        for ep_, atr, aho, gap, path in ladder:
            head = f'    ("{a.dataset_name}", "ep{ep_}"): '
            print(f'# gap {gap:.3f}  {path}   also add to ORACLES and ORACLE_ORDER as "ep{ep_}"')
            print(head + f'{{"train": {{{", ".join(f"{c}: {atr[c]:.3f}" for c in a.classes)}}},')
            print(" " * (len(head) + 1) + f'"vt":    {{{", ".join(f"{c}: {aho[c]:.3f}" for c in a.classes)}}}}},')
        print("\n--- per checkpoint, 3 models x 2 references ---")
        for ep_, _, _, _, path in ladder:
            print(f'\nCK={path}\nA="--data_path $FB --clfA $CK --num_classes {a.num_classes} '
                  f'--hiddenA {a.hidden} --stacksA {a.stacks} --match_n"\n'
                  f'for M in "output_samples/dfm_cfg/manifest.csv dfm" '
                  f'"dirichlet_manifest.csv dir" "lstm_manifest.csv lstm"; do\n'
                  f'  set -- $M\n'
                  f'  python evaluation/dgm_eval.py --manifest "$1" $A --real_splits valid test '
                  f'--out_csv "fbep{ep_}_${{2}}_vt_matched.csv"\n'
                  f'  python evaluation/dgm_eval.py --manifest "$1" $A --real_splits train       '
                  f'--out_csv "fbep{ep_}_${{2}}_train_matched.csv"\ndone')
        return

    model.load_state_dict(best_state)
    torch.save({"state_dict": {"model." + k: v for k, v in model.state_dict().items()},
                "args": vars(a), "best_epoch": best_ep, "best_valid_nll": best}, a.out)
    print(f"\nsaved {a.out} (best epoch {best_ep}, valid NLL {best:.4f})")

    lg_tr, lg_va, lg_te = logits_of(x_tr.cpu()), logits_of(x_va.cpu()), logits_of(x_te)
    y_tr_c, y_va_c = y_tr.cpu(), y_va.cpu()
    print("\nTHE NUMBER THAT MATTERS: accuracy on train vs held-out. The released oracle scores 0.75-0.91 on")
    print("its own training sequences and 0.10-0.28 on held-out ones; this one should show almost no gap.")
    print(f"{'class':>5} {'train':>8} {'valid':>8} {'test':>8} {'gap':>8}")
    for c in a.classes:
        k = c - 1
        atr = (lg_tr[y_tr_c == k].argmax(-1) == k).float().mean().item()
        ava = (lg_va[y_va_c == k].argmax(-1) == k).float().mean().item()
        ate = (lg_te[y_te == k].argmax(-1) == k).float().mean().item()
        print(f"{c:>5} {atr:>8.3f} {ava:>8.3f} {ate:>8.3f} {atr - (ava + ate) / 2:>8.3f}")
    print(f"\noverall: train {(lg_tr.argmax(-1) == y_tr_c).float().mean():.3f}  "
          f"valid {(lg_va.argmax(-1) == y_va_c).float().mean():.3f}  "
          f"test {(lg_te.argmax(-1) == y_te).float().mean():.3f}")


if __name__ == "__main__":
    main()