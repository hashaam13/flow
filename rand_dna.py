import numpy as np

# Parameters
num_sequences =  7497
sequence_length = 1024

# Generate random DNA sequences (values 0–3)
# 0 = A, 1 = C, 2 = G, 3 = T (arbitrary encoding)
dna_sequences = np.random.randint(
    low=0,
    high=4,
    size=(num_sequences, sequence_length),
    dtype=np.int8
)

# Save to .npy file
#output_file = "random_dna_sequences_7497.npy"
#np.save(output_file, dna_sequences)

#print(f"Saved {dna_sequences.shape} array to {output_file}")

random_dna_scores = np.load("random_7497_sorted_scores.npy")
test_h3k4_scores = np.load("test_h3k4_scores.npy")
train_h3k4_scores = np.load("train_h3k4_scores.npy")
print(train_h3k4_scores.mean(),train_h3k4_scores.min(),train_h3k4_scores.max())
print(test_h3k4_scores.mean(),test_h3k4_scores.min(),test_h3k4_scores.max())
print(random_dna_scores.mean())
mse = np.mean((random_dna_scores - test_h3k4_scores)**2)
train_mse = np.mean((train_h3k4_scores[:7497] - test_h3k4_scores)**2)
print(mse)
print(train_mse)
from scipy.stats import wasserstein_distance

random_dna_wasserstein = wasserstein_distance(test_h3k4_scores, random_dna_scores)
train_wasserstein = wasserstein_distance(test_h3k4_scores, train_h3k4_scores)
print(random_dna_wasserstein)
print(train_wasserstein)