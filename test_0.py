# Imports
import time
t0 = time.time()

import numpy as np
import pandas as pd
import cached_mcmc as smcmc

from evaluation_framework_procedural_functions import *
from numba import set_num_threads



# Hyperparameters
its_global = 1000
its_local = 50
burnin_ratio = 0.5

its_total = its_global * its_local
burnin = int(burnin_ratio * its_total)

n_swaps = 100
ess = 10

n_threads = 25
set_num_threads(n_threads)

n_data = 2000

n_ladder = 75
ladder = np.linspace(0.05**(1/4), 1, n_ladder, dtype=np.float32)**4

# Test network

data = np.load(f'bnz_hailfinder.npz')['data'][:n_data]
# data = pd.read_csv(f'pandas_{bn_name}.npz').to_numpy(dtype=np.uint16)

seed = None

n_nodes = data.shape[1]
adj_1 = np.empty((n_ladder, n_nodes, n_nodes), dtype=np.bool_)
for i in range(n_ladder):
    adj_1[i] = generate_random_dag(n_nodes)[0]

# Run simulations

options_compile = {
    'its_global': 5,
    'its_local': 5,
    'n_swaps': 1,
    'seed': seed,
    'fan_in_res': None,
    'ess': ess,
    'burnin': 0,
    'n_ladder': 5
}

options = {
    'its_global': its_global,
    'its_local': its_local,
    'n_swaps': n_swaps,
    'seed': seed,
    'fan_in_res': None,
    'ess': ess,
    'burnin': burnin
}

compile_njit = smcmc.init_population(data[:5], initial_adj=adj_1, options=options_compile)

t1 = time.time()

posterior, last_adjP = smcmc.init_population(data, initial_adj=adj_1, t_ladder=ladder, options=options)

t2 = time.time()

np.savez_compressed(f'./output/hailfinder_posteriors.npz', pop=posterior.astype(np.float32))

print(f'Startup time: {t1-t0:.3f}\nRuntime: {t2-t1:.3f}')