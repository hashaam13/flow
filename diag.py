import pickle
import numpy as np
from scipy.stats import pearsonr

# Check real data encoding
with open('/home/hmuhammad/flow/data/DeepMEL2_data.pkl', 'rb') as f:
    data = pickle.load(f)
print(type(data))
print(data.keys() if hasattr(data, 'keys') else data[0])
real = np.argmax(data['train_data'],axis=-1)
real_1mer=np.bincount(real.flatten().astype(int))
print("real unique values:", np.unique(real))
print("real 1-mer counts:", np.bincount(real.flatten().astype(int)))
# Check generated sequences nucleotide frequencies
gen = np.load('/home/hmuhammad/flow/output_samples/mel_uncond_masked_1450_100_3.npy')
rand = np.load('/home/hmuhammad/flow/random_dna_sequences_10000.npy')
print("rand_shape",rand.shape)
gen_1mer= np.bincount(gen.flatten().astype(int))
print("Generated unique values:", np.unique(gen))
print("Generated 1-mer counts:", np.bincount(gen.flatten().astype(int)))

r, p = pearsonr(real_1mer,gen_1mer)
print(f"Pearson r = {r:.4f}")  # will be strongly negative