import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # repo root, so `architectures`, `utils`, `sampling` import
import copy
import numpy as np
import torch
from pathlib import Path
import os
import pickle
import json
import csv

from architectures.dna_model import CNNModel


# ============================================================
# Device
# ============================================================

if torch.cuda.is_available():
    device = "cuda:0"
    print("Using GPU")
else:
    device = "cpu"
    print("Using CPU")


# ============================================================
# Configuration
# ============================================================

GENERATED_DIR = "output_samples"

REAL_DATA_PATH = (
    "data/DeepFlyBrain_data.pkl"
)

CHECKPOINT_PATH = (
    "checkpoints/classifiers/"
    "clsDNAclean_cnn_1stack_2023-12-30_15-01-30/"
    "epoch=15-step=10480.ckpt"
)

classes = [1, 2, 3, 4, 5]
cfg_scales = [1,1.5,2,3,5,7]

n_real_per_class = 1000

# Generated filenames from the previous script
filename_template = (
    "flybrain_cond_uniform_2000_"
    #"_schedlinear_"
    "class{class_label}_"
    "cfg{cfg_scale}_"
    "1000.npy"
)


# ============================================================
# Load real data
# ============================================================

print("\nLoading real DeepFlyBrain data...")

with open(REAL_DATA_PATH, "rb") as f:
    data = pickle.load(f)

train_data = data["train_data"]
y_train = data["y_train"]

print("Real data shape:", train_data.shape)
print("Labels shape:", y_train.shape)


# Convert one-hot sequences to integer representation
# Shape: [N, sequence_length]
seqs1 = torch.argmax(
    torch.from_numpy(copy.deepcopy(train_data)),
    dim=-1
)

# Convert one-hot labels to class indices
# Shape: [N]
clss = torch.argmax(
    torch.from_numpy(copy.deepcopy(y_train)),
    dim=-1
)

print("Sequence tensor shape:", seqs1.shape)
print("Class tensor shape:", clss.shape)


# ============================================================
# Load classifier
# ============================================================

print("\nLoading classifier...")

cls_clean_model = CNNModel(
    vocab_size=4,
    hidden_dim=128,
    num_cnn_stacks=1,
    p_dropout=0,
    num_classes=81,
    classifier=True,
    clean_data=True
).to(device)

cls_ckpt = torch.load(
    CHECKPOINT_PATH,
    map_location=torch.device(device),
    weights_only=False
)

state_dict = {}

for k, v in cls_ckpt["state_dict"].items():
    new_k = k[6:]
    state_dict[new_k] = v

cls_clean_model.load_state_dict(state_dict)

cls_clean_model.eval()

print("Classifier loaded.")


# ============================================================
# FID functions
# ============================================================

def sqrtm_torch(mat, eps=1e-6):
    """
    Matrix square root using eigendecomposition.
    """

    # Ensure symmetric
    mat = (mat + mat.T) / 2

    eigvals, eigvecs = torch.linalg.eigh(mat)

    # Avoid numerical problems
    eigvals = torch.clamp(eigvals, min=eps)

    sqrt_eigvals = torch.sqrt(eigvals)

    sqrtm = (
        (eigvecs * sqrt_eigvals.unsqueeze(0))
        @ eigvecs.T
    )

    return sqrtm


def calculate_frechet_distance_torch(
    mu1,
    sigma1,
    mu2,
    sigma2,
    eps=1e-6
):
    """
    Calculate Frechet distance between two Gaussian distributions.
    """

    diff = mu1 - mu2

    covmean = sqrtm_torch(
        sigma1 @ sigma2,
        eps=eps
    )

    fid = (
        diff.dot(diff)
        + torch.trace(sigma1)
        + torch.trace(sigma2)
        - 2 * torch.trace(covmean)
    )

    return fid


def compute_fid_torch(
    real_embs,
    gen_embs,
    eps=1e-6
):
    """
    real_embs: [N_real, embedding_dim]
    gen_embs:  [N_generated, embedding_dim]
    """

    mu_real = real_embs.mean(dim=0)
    mu_gen = gen_embs.mean(dim=0)

    sigma_real = torch.cov(real_embs.T)
    sigma_gen = torch.cov(gen_embs.T)

    return calculate_frechet_distance_torch(
        mu_real,
        sigma_real,
        mu_gen,
        sigma_gen,
        eps=eps
    )


# ============================================================
# Compute real embeddings for each GENERATED class
# ============================================================

print("\nComputing real embeddings...")

real_embeddings = {}

with torch.no_grad():

    for generated_class in classes:

        # Generated classes are 1,2,3,4,5
        # Real classes are 0,1,2,3,4
        real_class = generated_class-1

        class_indices = torch.where(
            clss == real_class
        )[0]

        print(
            f"Generated class {generated_class} "
            f"<-> Real class {real_class}: "
            f"{len(class_indices)} real sequences available"
        )

        if len(class_indices) < n_real_per_class:
            raise ValueError(
                f"Not enough real sequences for "
                f"real class {real_class}. "
                f"Found {len(class_indices)}, "
                f"need {n_real_per_class}."
            )

        # Fixed selection for this real class.
        # The same 1000 real sequences will therefore be
        # used for CFG 1, 3, 5 and 7.
        generator = torch.Generator()
        generator.manual_seed(1000 + real_class)

        permutation = torch.randperm(
            len(class_indices),
            generator=generator
        )

        selected_indices = class_indices[
            permutation[:n_real_per_class]
        ]

        real_seqs = seqs1[selected_indices].to(device)

        print(
            f"  Selected real sequences: "
            f"{real_seqs.shape}"
        )

        # Get classifier embeddings
        real_embs = cls_clean_model(
            real_seqs,
            return_embedding=True
        )[1]

        real_embeddings[generated_class] = real_embs

        print(
            f"  Embedding shape: "
            f"{real_embs.shape}"
        )
# ============================================================
# Evaluate generated sequences
# ============================================================

results = []

print("\n")
print("=" * 80)
print("COMPUTING FID")
print("=" * 80)


with torch.no_grad():

    for class_label in classes:

        print(f"\n{'=' * 80}")
        print(f"CLASS {class_label}")
        print(f"{'=' * 80}")

        real_embs = real_embeddings[class_label]

        for cfg_scale in cfg_scales:

            filename = filename_template.format(
                class_label=class_label,
                cfg_scale=cfg_scale
            )

            generated_path = os.path.join(
                GENERATED_DIR,
                filename
            )

            print(
                f"\nClass {class_label}, "
                f"CFG {cfg_scale}"
            )

            print(
                f"Loading: {generated_path}"
            )

            if not os.path.exists(generated_path):

                print(
                    f"WARNING: File does not exist: "
                    f"{generated_path}"
                )

                continue

            # ------------------------------------------------
            # Load generated sequences
            # ------------------------------------------------

            seqs = np.load(generated_path)

            print(
                f"Generated data shape: "
                f"{seqs.shape}"
            )

            gen_seqs = torch.from_numpy(
                copy.deepcopy(seqs)
            ).long().to(device)

            # ------------------------------------------------
            # Replace mask tokens if present
            # ------------------------------------------------

            mask_token = 4

            mask_positions = (
                gen_seqs == mask_token
            )

            n_masks = mask_positions.sum().item()

            if n_masks > 0:

                print(
                    f"Found {n_masks} mask tokens. "
                    f"Replacing randomly."
                )

                gen_seqs[mask_positions] = torch.randint(
                    low=0,
                    high=4,
                    size=(n_masks,),
                    device=device
                )

            # ------------------------------------------------
            # Generated embeddings
            # ------------------------------------------------

            gen_embs = cls_clean_model(
                gen_seqs,
                return_embedding=True
            )[1]

            # ------------------------------------------------
            # FID
            # ------------------------------------------------

            fid_score = compute_fid_torch(
                real_embs,
                gen_embs
            )

            fid_value = fid_score.item()

            print(
                f"FID = {fid_value:.6f}"
            )

            # ------------------------------------------------
            # Store result
            # ------------------------------------------------

            results.append({
                "class": class_label,
                "cfg_scale": cfg_scale,
                "fid": fid_value,
                "n_real": len(real_embs),
                "n_generated": len(gen_embs)
            })

            # Free generated tensors
            del gen_seqs
            del gen_embs

            if torch.cuda.is_available():
                torch.cuda.empty_cache()


# ============================================================
# Print summary table
# ============================================================

print("\n")
print("=" * 80)
print("FINAL FID RESULTS")
print("=" * 80)

print(
    f"{'Class':<10}"
    f"{'CFG':<10}"
    f"{'FID':<15}"
)

print("-" * 35)

for result in results:

    print(
        f"{result['class']:<10}"
        f"{result['cfg_scale']:<10}"
        f"{result['fid']:<15.6f}"
    )


# ============================================================
# Create FID matrix
# ============================================================

print("\n")
print("=" * 80)
print("FID MATRIX")
print("=" * 80)

print(
    f"{'Class':<10}"
    f"{'CFG=1.5':<15}"
    f"{'CFG=2':<15}"
    f"{'CFG=2.5':<15}"
)

print("-" * 70)

fid_matrix = {}

for class_label in classes:

    fid_matrix[class_label] = {}

    for cfg_scale in cfg_scales:

        matching = [
            r["fid"]
            for r in results
            if r["class"] == class_label
            and r["cfg_scale"] == cfg_scale
        ]

        if len(matching) > 0:
            fid_matrix[class_label][cfg_scale] = matching[0]
        else:
            fid_matrix[class_label][cfg_scale] = np.nan

    print(
        f"{class_label:<10}"
        f"{fid_matrix[class_label][1]:<15.6f}"
        f"{fid_matrix[class_label][3]:<15.6f}"
        f"{fid_matrix[class_label][5]:<15.6f}"
        f"{fid_matrix[class_label][7]:<15.6f}"
    )


# ============================================================
# Save JSON
# ============================================================

json_path = os.path.join(
    GENERATED_DIR,
    "fid_results_class_cfg.json"
)

with open(json_path, "w") as f:
    json.dump(
        results,
        f,
        indent=4
    )

print(f"\nSaved JSON results to: {json_path}")


# ============================================================
# Save CSV
# ============================================================

csv_path = os.path.join(
    GENERATED_DIR,
    "fid_results_class_cfg.csv"
)

with open(
    csv_path,
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "class",
            "cfg_scale",
            "fid",
            "n_real",
            "n_generated"
        ]
    )

    writer.writeheader()

    writer.writerows(results)

print(f"Saved CSV results to: {csv_path}")


print("\n")
print("=" * 80)
print("FID EVALUATION COMPLETE")
print("=" * 80)