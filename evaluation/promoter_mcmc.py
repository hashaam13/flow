#script to run MCMC on a SEI model

import numpy as np
import emcee

# CONFIGURATION - Adjust these parameters
n_walkers = 100          # More walkers = more parallel samples
n_steps = 5000           # More steps = longer chain
n_burnin = 1000          # Discard initial samples (burn-in period)
thin = 10                # Keep every 10th sample to reduce correlation

def ln_posterior(sequence_array, sei_model):
    #activity = sei_model.predict(sequence_array)
    activity = 1.0
    temperature = 1.0
    log_prob = activity / temperature
    return log_prob

# Setup
n_dim = sequence_length * 4
initial_positions = np.random.rand(n_walkers, n_dim)

# Run MCMC
sampler = emcee.EnsembleSampler(
    n_walkers, 
    n_dim, 
    ln_posterior, 
    args=(sei_model,)
)

sampler.run_mcmc(initial_positions, n_steps, progress=True)

# EXTRACTING SAMPLES WITH DIFFERENT OPTIONS:

# Option 1: Get all samples (n_walkers × n_steps)
all_samples = sampler.get_chain()  # shape: (n_steps, n_walkers, n_dim)

# Option 2: Discard burn-in and thin
samples_after_burnin = sampler.get_chain(discard=n_burnin, thin=thin, flat=True)
# shape: ( (n_steps - n_burnin) / thin × n_walkers, n_dim )

# Option 3: Get only the best samples from each walker (most common approach)
# Extract the last sample from each walker as your generated sequences
final_samples = sampler.get_chain(discard=n_burnin, flat=False)[-1]  # shape: (n_walkers, n_dim)

# Option 4: Get the top K unique sequences based on SEI score
all_flat_samples = sampler.get_chain(discard=n_burnin, flat=True)
scores = np.array([ln_posterior(s, sei_model) for s in all_flat_samples])
top_k_indices = np.argsort(scores)[-100:]  # Get top 100 samples
top_100_samples = all_flat_samples[top_k_indices]