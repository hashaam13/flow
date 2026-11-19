import numpy as np
import matplotlib.pyplot as plt
top_indices = np.load('top_indices.npy',allow_pickle=True)
train_h3k4_scores = np.load('train_h3k4_scores.npy',allow_pickle=True)
top_scores  = train_h3k4_scores[top_indices]

plt.figure(figsize=(10, 6))
plt.hist(top_scores, bins=30, alpha=0.7, color='blue', edgecolor='black')
plt.xlabel("H3K4me3 Score")
plt.ylabel("Frequency")
plt.title("Distribution of H3K4me3 Scores for Top Sequences")
plt.grid(True, alpha=0.3)
plt.savefig("top_scores_histogram.png")
plt.show()

# Optional: Print some statistics about the top scores
print("\n=== Top Scores Statistics ===")
print(f"Number of sequences: {len(top_scores)}")
print(f"Mean score: {top_scores.mean():.4f}")
print(f"Std deviation: {top_scores.std():.4f}")
print(f"Min score: {top_scores.min():.4f}")
print(f"Max score: {top_scores.max():.4f}")
print(f"25th percentile: {np.percentile(top_scores, 25):.4f}")
print(f"Median: {np.median(top_scores):.4f}")
print(f"75th percentile: {np.percentile(top_scores, 75):.4f}")