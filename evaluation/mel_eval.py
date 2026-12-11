
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # repo root, so `architectures`, `utils`, `sampling` import
import copy
import numpy as np
import torch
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

GENERATED_DIR = "dirichlet_mel"

REAL_DATA_PATH = (
    "data/DeepMEL2_data.pkl"
)

CHECKPOINT_PATH = (
    "checkpoints/classifiers/"
    "clsMELclean_cnn_dropout02_2023-12-31_12-26-28/"
    "epoch=9-step=5540.ckpt"
)

classes = [1, 2, 3, 4, 5]
cfg_scales = [1,3,5,7]

n_real_per_class = 1000

filename_template = (
    "dirichlet_mel_cond_"
    "cls{class_label}_"
    "cfg{cfg_scale}"
    ".npy"
)


# ============================================================
# Load real data
# ============================================================

print("\nLoading real DeepMEL2 data...")

with open(REAL_DATA_PATH, "rb") as f:
    data = pickle.load(f)

train_data = data["train_data"]
y_train = data["y_train"]

print("Real data shape:", train_data.shape)
print("Labels shape:", y_train.shape)


# Convert one-hot sequences to integer representation

seqs1 = torch.argmax(
    torch.from_numpy(copy.deepcopy(train_data)),
    dim=-1
)

# Convert one-hot labels to class indices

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
    num_cnn_stacks=4,
    p_dropout=0.2,
    num_classes=47,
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

    mat = (mat + mat.T) / 2

    eigvals, eigvecs = torch.linalg.eigh(mat)

    eigvals = torch.clamp(eigvals, min=eps)

    sqrt_eigvals = torch.sqrt(eigvals)

    sqrtm = (
        eigvecs * sqrt_eigvals.unsqueeze(0)
    ) @ eigvecs.T

    return sqrtm


def calculate_frechet_distance_torch(
    mu1,
    sigma1,
    mu2,
    sigma2,
    eps=1e-6
):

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
# Compute real embeddings for each generated class
# ============================================================

print("\nComputing real embeddings...")

real_embeddings = {}

with torch.no_grad():

    for generated_class in classes:

        # Generated classes: 1,2,3,4,5
        # Real classes: 0,1,2,3,4

        real_class = generated_class - 1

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

        # Fixed selection for each real class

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
distribution_results = []

print("\n")
print("=" * 80)
print("COMPUTING FID AND CONDITIONAL ACCURACY")
print("=" * 80)


with torch.no_grad():

    for class_label in classes:

        print(f"\n{'=' * 80}")
        print(f"CLASS {class_label}")
        print(f"{'=' * 80}")

        real_embs = real_embeddings[class_label]

        # Mapping generated class to classifier class

        target_class = class_label - 1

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
            # Classifier forward pass
            # ------------------------------------------------

            outputs = cls_clean_model(
                gen_seqs,
                return_embedding=True
            )

            gen_logits = outputs[0]
            gen_embs = outputs[1]

            # ------------------------------------------------
            # Conditional accuracy
            # ------------------------------------------------

            gen_probs = torch.softmax(
                gen_logits,
                dim=1
            )

            predicted_classes = torch.argmax(
                gen_probs,
                dim=1
            )

            n_generated = len(gen_seqs)

            if n_generated == 0:
                raise ValueError(
                    f"No generated sequences in {generated_path}"
                )

            if target_class >= gen_logits.shape[1]:
                raise ValueError(
                    f"Target class {target_class} exceeds "
                    f"classifier output dimension "
                    f"{gen_logits.shape[1]}"
                )

            # Target-class accuracy

            correct = (
                predicted_classes == target_class
            ).sum().item()

            target_accuracy = (
                correct / n_generated
            ) * 100.0

            # Mean target-class probability

            mean_target_probability = (
                gen_probs[:, target_class].mean().item()
                * 100.0
            )

            # ------------------------------------------------
            # Full predicted-class distribution
            # ------------------------------------------------

            n_classifier_classes = gen_logits.shape[1]

            class_counts = torch.bincount(
                predicted_classes,
                minlength=n_classifier_classes
            )

            class_distribution = (
                class_counts.float() / n_generated * 100.0
            ).cpu().numpy()

            print("\nConditional control metrics:")

            print(
                f"Target class: {target_class}"
            )

            print(
                f"Target accuracy: "
                f"{target_accuracy:.2f}%"
            )

            print(
                f"Mean target probability: "
                f"{mean_target_probability:.2f}%"
            )

            print("\nPredicted class distribution:")

            for predicted_class, percentage in enumerate(
                class_distribution
            ):

                if percentage > 0:

                    print(
                        f"  Class {predicted_class}: "
                        f"{percentage:.2f}%"
                    )

            # ------------------------------------------------
            # FID
            # ------------------------------------------------

            fid_score = compute_fid_torch(
                real_embs,
                gen_embs
            )

            fid_value = fid_score.item()

            print(
                f"\nFID = {fid_value:.6f}"
            )

            # ------------------------------------------------
            # Store results
            # ------------------------------------------------

            results.append({

                "class": class_label,

                "cfg_scale": cfg_scale,

                "fid": fid_value,

                "target_accuracy": target_accuracy,

                "mean_target_probability": (
                    mean_target_probability
                ),

                "n_real": len(real_embs),

                "n_generated": n_generated

            })

            # ------------------------------------------------
            # Store full predicted-class distribution
            # ------------------------------------------------

            for predicted_class, percentage in enumerate(
                class_distribution
            ):

                distribution_results.append({

                    "conditioned_class": class_label,

                    "cfg_scale": cfg_scale,

                    "predicted_class": predicted_class,

                    "percentage": float(percentage)

                })

            # ------------------------------------------------
            # Free tensors
            # ------------------------------------------------

            del gen_seqs
            del gen_embs
            del gen_logits
            del gen_probs
            del predicted_classes

            if torch.cuda.is_available():
                torch.cuda.empty_cache()


# ============================================================
# Print summary table
# ============================================================

print("\n")
print("=" * 110)
print("FINAL FID AND CONDITIONAL ACCURACY RESULTS")
print("=" * 110)

print(
    f"{'Class':<10}"
    f"{'CFG':<10}"
    f"{'FID':<18}"
    f"{'Accuracy (%)':<18}"
    f"{'Mean Probability (%)':<25}"
)

print("-" * 85)

for result in results:

    print(
        f"{result['class']:<10}"
        f"{result['cfg_scale']:<10}"
        f"{result['fid']:<18.6f}"
        f"{result['target_accuracy']:<18.2f}"
        f"{result['mean_target_probability']:<25.2f}"
    )


# ============================================================
# Create FID, accuracy and probability matrices
# ============================================================

fid_matrix = {}
accuracy_matrix = {}
probability_matrix = {}

for class_label in classes:

    fid_matrix[class_label] = {}
    accuracy_matrix[class_label] = {}
    probability_matrix[class_label] = {}

    for cfg_scale in cfg_scales:

        matching = [
            r for r in results
            if r["class"] == class_label
            and r["cfg_scale"] == cfg_scale
        ]

        if len(matching) > 0:

            result = matching[0]

            fid_matrix[class_label][cfg_scale] = (
                result["fid"]
            )

            accuracy_matrix[class_label][cfg_scale] = (
                result["target_accuracy"]
            )

            probability_matrix[class_label][cfg_scale] = (
                result["mean_target_probability"]
            )

        else:

            fid_matrix[class_label][cfg_scale] = np.nan
            accuracy_matrix[class_label][cfg_scale] = np.nan
            probability_matrix[class_label][cfg_scale] = np.nan


def print_matrix(title, matrix):

    print("\n" + title)
    print("-" * 100)

    print(
        f"{'Class':<10}"
        + "".join(
            f"{('CFG=' + str(scale)):<15}"
            for scale in cfg_scales
        )
    )

    for class_label in classes:

        print(
            f"{class_label:<10}"
            + "".join(
                f"{matrix[class_label][scale]:<15.4f}"
                for scale in cfg_scales
            )
        )


print("\n")
print("=" * 100)
print("RESULT MATRICES")
print("=" * 100)

print_matrix("FID MATRIX", fid_matrix)

print_matrix(
    "TARGET-CLASS ACCURACY MATRIX (%)",
    accuracy_matrix
)

print_matrix(
    "MEAN TARGET-CLASS PROBABILITY MATRIX (%)",
    probability_matrix
)


# ============================================================
# Save JSON results
# ============================================================

json_path = os.path.join(
    GENERATED_DIR,
    "fid_accuracy_results_melanoma_class_cfg.json"
)

with open(json_path, "w") as f:

    json.dump(
        results,
        f,
        indent=4
    )

print(f"\nSaved JSON results to: {json_path}")


# ============================================================
# Save CSV results
# ============================================================

csv_path = os.path.join(
    GENERATED_DIR,
    "fid_accuracy_results_melanoma_class_cfg.csv"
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
            "target_accuracy",
            "mean_target_probability",
            "n_real",
            "n_generated"
        ]
    )

    writer.writeheader()
    writer.writerows(results)

print(f"Saved CSV results to: {csv_path}")


# ============================================================
# Save full predicted-class distributions
# ============================================================

distribution_csv_path = os.path.join(
    GENERATED_DIR,
    "class_distribution_melanoma_cfg.csv"
)

with open(
    distribution_csv_path,
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "conditioned_class",
            "cfg_scale",
            "predicted_class",
            "percentage"
        ]
    )

    writer.writeheader()
    writer.writerows(distribution_results)

print(
    f"Saved class distributions to: "
    f"{distribution_csv_path}"
)


# ============================================================
# Save matrices as JSON
# ============================================================

matrices = {

    "fid": fid_matrix,

    "target_accuracy": accuracy_matrix,

    "mean_target_probability": probability_matrix

}

matrix_json_path = os.path.join(
    GENERATED_DIR,
    "fid_accuracy_matrices_melanoma.json"
)

with open(matrix_json_path, "w") as f:

    json.dump(
        matrices,
        f,
        indent=4
    )

print(
    f"Saved matrices to: {matrix_json_path}"
)


# ============================================================
# Complete
# ============================================================

print("\n")
print("=" * 80)
print("MELANOMA FID AND CONDITIONAL ACCURACY EVALUATION COMPLETE")
print("=" * 80)
