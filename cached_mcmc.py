import numpy as np
from smcmc_utils import *
from mcmc_utils import compute_ancestor_matrix
from evaluation_framework_procedural_functions import generate_random_dag
from numba import njit, prange
from mcmc_output_class import mcmc_output

@njit(parallel=True, cache=True)
def loop_mcmc(data, card, random, n_nodes, adj_matrix, ancestor_matrix, cpdag, topo_order, identity_matrix, fan_in_res, num_moves, add_mask, rev_mask, ess, local_scores, current_score, iterations, burnin, t_inv):
    print('hewwo')
    T_samples = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    T_scores = np.empty(iterations, dtype=np.float32)
    for ite in range(iterations):
        # Propose a new DAG
        n_changes, changed_nodes, cached_new_scores, score_diff, new_adj, new_anc, new_order, p_num_moves, p_add_mask, p_rev_mask = propose_neighbor_njit(data, card, ess, local_scores, n_nodes, fan_in_res, identity_matrix, adj_matrix, ancestor_matrix, topo_order, num_moves, add_mask, rev_mask)
        
        # Metropolis-Hastings acceptance probability

        log_accept_ratio = t_inv*(score_diff) + np.log(num_moves[0]) - np.log(p_num_moves[0])

        # Accept or reject
        accept_move = random[ite] < log_accept_ratio
        if accept_move:
            current_score += score_diff
            num_moves = p_num_moves
            add_mask = p_add_mask
            rev_mask = p_rev_mask
            adj_matrix = new_adj
            ancestor_matrix = new_anc
            topo_order = new_order
            local_scores[changed_nodes[:n_changes]] = cached_new_scores[:n_changes]

        # Store all scores
        T_scores[ite] = current_score

        # Store samples after burn-in
        if ite == burnin:
            # First computed CPDAG
            cpdag = cpdag_njit(adj_matrix, topo_order)
        if ite > burnin:
            if accept_move:
                # Only recompute when we change DAG
                cpdag = cpdag_njit(adj_matrix, topo_order)
            T_samples += cpdag
        

    T_samples /= (iterations-burnin)
    return T_samples, T_scores, adj_matrix

def init_mcmc(data, initial_adj=None, t_inv=1, options={}, **kwargs):

    # Get arguments
    n_nodes = data.shape[1]

    iterations = options.get('iterations', None)
    n_swaps = options.get('n_swaps', None)
    n_ladder = options.get('n_ladder', None)

    # Utilities for compatibility with options for Population/Straight MCMC
    its_global = options.get('its_global', None)
    its_local = options.get('its_local', None)
    if iterations is None:
        iterations = 0
        if its_local is not None:
            iterations += its_local
        iterations = max(1, iterations)
        if its_global is not None:
            iterations *= its_global
        if n_ladder is not None:
            iterations *= n_ladder
    
    seed = options.get('seed', None)
    fan_in_res = options.get('fan_in_res', None)
    ess = options.get('ess', 10)
    burnin = options.get('burnin', iterations//2)
    
    # Generate most random values
    if seed is not None:
        np.random.seed(seed)
    random_local = np.log(np.random.random(size=iterations)).astype(np.float64)

    # Initial state
    if initial_adj is None:
        initial_adj = generate_random_dag(n_nodes, 0.05)[0].astype(np.bool_)
    if initial_adj.ndim == 2:
        adj_matrix = initial_adj.astype(np.bool_)
        ancestor = compute_ancestor_matrix_njit(adj_matrix)
    elif initial_adj.ndim == 3:
        adj_matrix = initial_adj[0].astype(np.bool_)
        ancestor = compute_ancestor_matrix_njit(adj_matrix)
    else:
        raise ValueError(f'initial_adj not 2- or 3-dimensional! (shape={initial_adj.shape})')

    # Data factorization and cardinality
    card = np.empty(n_nodes, dtype=np.uint8)
    for i in range(n_nodes):
        #card[i] = np.unique(data[:,i]).size
        unique, inverse = np.unique(data[:, i], return_inverse=True)
        card[i] = unique.size
        data[:, i] = inverse

    # Last initializations
    local_scores = np.empty(n_nodes, dtype=np.float32)
    for i in range(n_nodes):
        local_scores[i] = local_bde_njit_hash(data, card, i, np.where(adj_matrix[:,i])[0], ess)

    current_score = np.sum(local_scores)
    T_order = topological_order_njit(adj_matrix)
    cpdag = np.empty_like(adj_matrix) # Only computed after burn-in

    identity_matrix = np.eye(n_nodes, dtype=np.bool_)

    num_moves, add_mask, rev_mask = search_neighbors_njit(adj_matrix, ancestor, n_nodes, fan_in_res, identity_matrix)

    # Run iterations
    T_samples, T_scores, last_adj = loop_mcmc(data, card, random_local,\
                                                                          n_nodes, adj_matrix, ancestor, cpdag, T_order, identity_matrix,\
                                                                          fan_in_res, num_moves, add_mask, rev_mask, ess, local_scores, current_score,\
                                                                          iterations, burnin, t_inv)
    args = {
        'Type': 'Singular',
        'initial_adj': adj_matrix,
        't_inv': t_inv,
        'n_swaps': n_swaps,
        'burnin': burnin,
        'iterations': iterations,
        'ess': ess,
        'seed': seed
    }
    return mcmc_output([T_samples, T_scores], args), last_adj

@njit
def straight_local(data, card, samples, scores, random, n_nodes, adj_matrix, ancestor_matrix, cpdag, topo_order, identity_matrix, fan_in_res, num_moves, add_mask, rev_mask, ess, local_scores, current_score, iterations, burnin, t_inv, c, keeps):
    for ite in range(iterations):
        # Propose a new DAG
        n_changes, changed_nodes, cached_new_scores, score_diff, new_adj, new_anc, new_order, p_num_moves, p_add_mask, p_rev_mask = propose_neighbor_njit(data, card, ess, local_scores, n_nodes, fan_in_res, identity_matrix, adj_matrix, ancestor_matrix, topo_order, num_moves, add_mask, rev_mask)

        # Compute proposed score (with caching)

        # Metropolis-Hastings acceptance probability
        log_accept_ratio = t_inv*(score_diff) + np.log(num_moves[0]) - np.log(p_num_moves[0])
        # Accept or reject
        if random[ite] < log_accept_ratio:
            current_score[c] += score_diff
            num_moves[:] = p_num_moves
            add_mask[:] = p_add_mask
            rev_mask[:] = p_rev_mask
            adj_matrix[:] = new_adj
            ancestor_matrix[:] = new_anc
            topo_order[:] = new_order
            local_scores[changed_nodes[:n_changes]] = cached_new_scores[:n_changes]
            if ite > burnin:
                cpdag[:] = cpdag_njit(adj_matrix, topo_order)

        if ite > burnin:
            samples += cpdag.astype(np.uint16)
        scores[ite] = current_score[c]
    return

@njit(parallel=True, cache=True)
def straight_global(data, card, random_local, n_nodes, adj_matrices, ancestors, cpdags, T_order, identity_matrix, fan_in_res, t_moves, t_add, t_rev, ess, t_local_scores, t_current_scores, iterations, burnin, n_temp, t_ladder):

    T_samples = np.zeros((n_temp, n_nodes, n_nodes), dtype=np.float32)
    T_scores = np.zeros((n_temp, iterations), dtype=np.float32)

    for i in prange(n_temp):
        if i == burnin+1:
            cpdags[i] = cpdag_njit(adj_matrices[i], T_order[i])

        straight_local(data, card, T_samples[i], T_scores[i], random_local[i],\
                    n_nodes, adj_matrices[i], ancestors[i], cpdags[i], T_order[i], identity_matrix, fan_in_res,\
                    t_moves[i], t_add[i], t_rev[i], ess, t_local_scores[i], t_current_scores, iterations, burnin, t_ladder[i], i, True)
        


    T_samples /= (iterations-burnin)
    return T_samples, T_scores, None, None, None, adj_matrices[-1]

def init_straight(data, initial_adj=None, t_ladder=None, options={}):

    # Get arguments
    n_nodes = data.shape[1]

    its_global = options.get('its_global', None)
    its_local = options.get('its_local', None)
    iterations = options.get('iterations', None)
    n_swaps = options.get('n_swaps', None)
    if iterations is None:
        iterations = 0
        if its_local is not None:
            iterations += its_local
        iterations = max(1, iterations)
        if its_global is not None:
            iterations *= its_global

    seed = options.get('seed', None)
    fan_in_res = options.get('fan_in_res', None)
    ess = options.get('ess', 10)
    burnin = options.get('burnin', iterations//2)

    if initial_adj is None:
        initial_adj = generate_random_dag(n_nodes, 0.05)[0].astype(np.bool_)

    if t_ladder is None:
        n_temp = options.get('n_ladder', 50)
        t_ladder = np.ones(n_temp, dtype=np.float32)
    else:
        t_ladder = t_ladder.astype(np.float32)
    n_temp = len(t_ladder)

    # Generate most random values
    if seed is not None:
        np.random.seed(seed)
    random_local = np.log(np.random.random(size=(n_temp,iterations))).astype(np.float64)

    
    # Initialize arrays, most need to be expanded n_temp times
    cpdags = np.empty((n_temp, n_nodes, n_nodes), dtype=np.bool_)
    identity_matrix = np.eye(n_nodes, dtype=np.bool_)
    chain_order = np.arange(n_temp, dtype=np.uint16)
    
    card = np.empty(n_nodes, dtype=np.uint16)
    for i in range(n_nodes):
        #card[i] = np.unique(data[:,i]).size
        unique, inverse = np.unique(data[:, i], return_inverse=True)
        card[i] = unique.size
        data[:, i] = inverse
        
    if initial_adj.ndim == 2:
        # Single initial DAG, repeated n_temp times
        adj_matrices = np.repeat(initial_adj.copy()[None, :], n_temp, axis=0).astype(np.bool_)
        ancestors = np.repeat(compute_ancestor_matrix_njit(initial_adj)[None, :], n_temp, axis=0).astype(np.bool_)
        T_order = np.repeat(topological_order_njit(initial_adj)[None], n_temp, axis=0)

        local_scores = np.empty(n_nodes, dtype=np.float32)
        for i in range(n_nodes):
            local_scores[i] = local_bde_njit_hash(data, card, i, np.where(initial_adj[:,i])[0], ess)
        t_local_scores = np.repeat(local_scores[None], n_temp, axis=0)

        current_score = np.sum(local_scores)
        t_current_scores = np.full(n_temp, fill_value=current_score, dtype=np.float32)

        num_moves, add_mask, rev_mask = search_neighbors_njit(initial_adj, ancestors[0], n_nodes, fan_in_res, identity_matrix)
        t_moves = np.repeat(num_moves[None], n_temp, axis=0)
        t_add = np.repeat(add_mask[None, :], n_temp, axis=0)
        t_rev = np.repeat(rev_mask[None, :], n_temp, axis=0)
    elif initial_adj.ndim == 3:
        # Full set of n_temp initial DAGs, one for each chain
        adj_matrices = initial_adj.astype(np.bool_)
        ancestors = np.empty((n_temp, n_nodes, n_nodes), dtype=np.bool_)
        T_order = np.empty((n_temp, n_nodes), dtype=np.uint16)
        t_local_scores = np.empty((n_temp, n_nodes), dtype=np.float32)
        t_moves = np.empty((n_temp, 4), dtype=np.uint16)
        t_add = np.empty_like(ancestors)
        t_rev = np.empty_like(ancestors)
        for i in range(n_temp):
            ancestors[i] = compute_ancestor_matrix_njit(adj_matrices[i])
            T_order[i] = topological_order_njit(adj_matrices[i])
            for j in range(n_nodes):
                t_local_scores[i,j] = local_bde_njit_hash(data, card, j, np.where(adj_matrices[i,:,j])[0], ess)
            t_moves[i], t_add[i], t_rev[i] = search_neighbors_njit(adj_matrices[i], ancestors[i], n_nodes, fan_in_res, identity_matrix)
        t_current_scores = np.sum(t_local_scores, axis=1)

    else:
        raise ValueError(f'initial_adj must be 2- or 3-dimensional. (shape={initial_adj.shape})')


    T_samples, T_scores, T_swaps, propose, accept, last_adj = straight_global(data, card, random_local,\
                                                                          n_nodes, adj_matrices, ancestors, cpdags, T_order, identity_matrix,\
                                                                          fan_in_res, t_moves, t_add, t_rev, ess, t_local_scores, t_current_scores,\
                                                                          iterations, burnin, n_temp, t_ladder)
    args = {
        'Type': 'Straight',
        'initial_adj': initial_adj,
        't_ladder': t_ladder,
        'n_swaps': n_swaps,
        'burnin': burnin,
        'iterations': iterations,
        'ess': ess,
        'seed': seed
    }
    return mcmc_output([T_samples, T_scores, T_swaps, propose, accept], args), last_adj

@njit
def pop_local(data, card, random, n_nodes, adj_matrix, ancestor_matrix, topo_order, identity_matrix, fan_in_res, num_moves, add_mask, rev_mask, ess, local_scores, current_score, iterations, t_inv, c):
    for ite in range(iterations):
        # Propose a new DAG
        n_changes, changed_nodes, cached_new_scores, score_diff, new_adj, new_anc, new_order, p_num_moves, p_add_mask, p_rev_mask = propose_neighbor_njit(data, card, ess, local_scores, n_nodes, fan_in_res, identity_matrix, adj_matrix, ancestor_matrix, topo_order, num_moves, add_mask, rev_mask)

        # Compute proposed score (with caching)

        # Metropolis-Hastings acceptance probability
        log_accept_ratio = t_inv*(score_diff) + np.log(num_moves[0]) - np.log(p_num_moves[0])

        # Accept or reject
        if random[ite] < log_accept_ratio:
            current_score[c] += score_diff
            num_moves[:] = p_num_moves
            add_mask[:] = p_add_mask
            rev_mask[:] = p_rev_mask
            adj_matrix[:] = new_adj
            ancestor_matrix[:] = new_anc
            topo_order[:] = new_order
            local_scores[changed_nodes[:n_changes]] = cached_new_scores[:n_changes]

    return

@njit
def pop_local_T1(data, card, samples, scores, global_step, random, n_nodes, adj_matrix, ancestor_matrix, cpdag, topo_order, identity_matrix, fan_in_res, num_moves, add_mask, rev_mask, ess, local_scores, current_score, iterations, t_inv, c, keeps):
    for ite in range(iterations):
        # Propose a new DAG
        n_changes, changed_nodes, cached_new_scores, score_diff, new_adj, new_anc, new_order, p_num_moves, p_add_mask, p_rev_mask = propose_neighbor_njit(data, card, ess, local_scores, n_nodes, fan_in_res, identity_matrix, adj_matrix, ancestor_matrix, topo_order, num_moves, add_mask, rev_mask)

        # Compute proposed score (with caching)

        # Metropolis-Hastings acceptance probability
        log_accept_ratio = t_inv*(score_diff) + np.log(num_moves[0]) - np.log(p_num_moves[0])

        # Accept or reject
        accept_move = random[ite] < log_accept_ratio
        if accept_move:
            current_score[c] += score_diff
            num_moves[:] = p_num_moves
            add_mask[:] = p_add_mask
            rev_mask[:] = p_rev_mask
            adj_matrix[:] = new_adj
            ancestor_matrix[:] = new_anc
            topo_order[:] = new_order
            local_scores[changed_nodes[:n_changes]] = cached_new_scores[:n_changes]            

        if keeps:
            if accept_move:
                cpdag[:] = cpdag_njit(adj_matrix, topo_order)
            samples += cpdag.astype(np.uint16)

        scores[global_step+ite] = current_score[c]
    return

@njit(parallel=True, cache=True)
def pop_global(data, card, random_global, random_local, random_swaps, n_nodes, adj_matrices, ancestors, cpdag, T_order, identity_matrix, fan_in_res, t_moves, t_add, t_rev, ess, t_local_scores, t_current_scores, its_global, its_local, n_swaps, burnin, n_temp, t_ladder, chain_order):
    burn_threshold = burnin//its_local
    burn_limit = burnin%its_local
    if burn_limit:
        print(f'Warning: Burn-in period {burnin} not a multiple of local iterations {its_local}. Burn-in period reduced to {burn_threshold*its_local}.')

    accept = np.zeros(n_temp-1, dtype=np.float64)
    propose = np.zeros(n_temp-1, dtype=np.float64)
    samples = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    scores = np.zeros(its_local*its_global, dtype=np.float32)
    T_swaps = np.zeros(its_global, dtype=np.float32)

    for i_global in range(its_global):
        if i_global == burn_threshold+1:
            # Only need CPDAGs *after* burn-in, since they are only used as samples
            c = chain_order[-1]
            cpdag[c] = cpdag_njit(adj_matrices[c], T_order[-1])

        for i in prange(n_temp):
            c = chain_order[i]
            if i == n_temp-1:
                pop_local_T1(data, card, samples, scores, i_global*its_local, random_local[c,i_global],\
                        n_nodes, adj_matrices[c], ancestors[c], cpdag[c], T_order[c], identity_matrix, fan_in_res,\
                        t_moves[c], t_add[c], t_rev[c], ess, t_local_scores[c], t_current_scores, its_local, t_ladder[i], c, (i_global > burn_threshold))
            else:
                pop_local(data, card, random_local[c,i_global],\
                        n_nodes, adj_matrices[c], ancestors[c], T_order[c], identity_matrix, fan_in_res,\
                        t_moves[c], t_add[c], t_rev[c], ess, t_local_scores[c], t_current_scores, its_local, t_ladder[i], c)

        for swappy in range(n_swaps):
            swap_i = random_swaps[i_global, swappy]
            swap_j = 1+swap_i
            propose[swap_i] += 1
            log_swap_accept = (t_ladder[swap_j]-t_ladder[swap_i])*(t_current_scores[chain_order[swap_i]]-t_current_scores[chain_order[swap_j]])
            T_swaps[i_global] = min(np.exp(log_swap_accept),1)
            if random_global[i_global, swappy] < log_swap_accept:
                accept[swap_i] += 1
                tmp = chain_order[swap_i]
                chain_order[swap_i] = chain_order[swap_j]
                chain_order[swap_j] = tmp
                if swap_i == n_temp-2:
                    c = chain_order[-1]
                    cpdag[c] = cpdag_njit(adj_matrices[c], T_order[c])

    samples /= (its_global-burn_threshold) * its_local
    propose /= n_swaps
    accept /= n_swaps
    return samples, scores, T_swaps, propose, accept, adj_matrices[chain_order[-1]]

def init_population(data, initial_adj=None, t_ladder=None, options={}):

    # Get arguments
    n_nodes = data.shape[1]

    its_global = options.get('its_global', 1000)
    its_local = options.get('its_local', 20)
    n_swaps = options.get('n_swaps', 10)
    seed = options.get('seed', None)
    fan_in_res = options.get('fan_in_res', None)
    ess = options.get('ess', 10)
    burnin = options.get('burnin', its_global*its_local//2)

    if initial_adj is None:
        initial_adj = generate_random_dag(n_nodes, 0.05)[0].astype(np.bool_)

    if t_ladder is None:
        n_temp = options.get('n_ladder', 50)
        t_ladder = np.geomspace(0.05, 1, n_temp, dtype=np.float32)**1.7
    else:
        t_ladder = t_ladder.astype(np.float32)
    n_temp = len(t_ladder)

    # Generate most random values
    if seed is not None:
        np.random.seed(seed)
    random_local = np.log(np.random.random(size=(n_temp,its_global,its_local))).astype(np.float64)
    random_global = np.log(np.random.random(size=(its_global, n_swaps))).astype(np.float64)
    random_swaps = np.random.randint(n_temp-1, size=(its_global, n_swaps))
    
    
    # Initialize arrays, most need to be expanded n_temp times
    cpdags = np.empty((n_temp, n_nodes, n_nodes), dtype=np.bool_)
    identity_matrix = np.eye(n_nodes, dtype=np.bool_)
    chain_order = np.arange(n_temp, dtype=np.uint16)
    
    card = np.empty(n_nodes, dtype=np.uint16)
    for i in range(n_nodes):
        #card[i] = np.unique(data[:,i]).size
        unique, inverse = np.unique(data[:, i], return_inverse=True)
        card[i] = unique.size
        data[:, i] = inverse
        
    if initial_adj.ndim == 2:
        # Single initial DAG, repeated n_temp times
        adj_matrices = np.repeat(initial_adj.copy()[None, :], n_temp, axis=0).astype(np.bool_)
        ancestors = np.repeat(compute_ancestor_matrix_njit(initial_adj)[None, :], n_temp, axis=0).astype(np.bool_)
        T_order = np.repeat(topological_order_njit(initial_adj)[None], n_temp, axis=0)

        local_scores = np.empty(n_nodes, dtype=np.float32)
        for i in range(n_nodes):
            local_scores[i] = local_bde_njit_hash(data, card, i, np.where(initial_adj[:,i])[0], ess)
        t_local_scores = np.repeat(local_scores[None], n_temp, axis=0)

        current_score = np.sum(local_scores)
        t_current_scores = np.full(n_temp, fill_value=current_score, dtype=np.float32)

        num_moves, add_mask, rev_mask = search_neighbors_njit(initial_adj, ancestors[0], n_nodes, fan_in_res, identity_matrix)
        t_moves = np.repeat(num_moves[None], n_temp, axis=0)
        t_add = np.repeat(add_mask[None, :], n_temp, axis=0)
        t_rev = np.repeat(rev_mask[None, :], n_temp, axis=0)
    elif initial_adj.ndim == 3:
        # Full set of n_temp initial DAGs, one for each chain
        adj_matrices = initial_adj.astype(np.bool_)
        ancestors = np.empty((n_temp, n_nodes, n_nodes), dtype=np.bool_)
        T_order = np.empty((n_temp, n_nodes), dtype=np.uint16)
        t_local_scores = np.empty((n_temp, n_nodes), dtype=np.float32)
        t_moves = np.empty((n_temp, 4), dtype=np.uint16)
        t_add = np.empty_like(ancestors)
        t_rev = np.empty_like(ancestors)
        for i in range(n_temp):
            ancestors[i] = compute_ancestor_matrix_njit(adj_matrices[i])
            T_order[i] = topological_order_njit(adj_matrices[i])
            for j in range(n_nodes):
                t_local_scores[i,j] = local_bde_njit_hash(data, card, j, np.where(adj_matrices[i,:,j])[0], ess)
            t_moves[i], t_add[i], t_rev[i] = search_neighbors_njit(adj_matrices[i], ancestors[i], n_nodes, fan_in_res, identity_matrix)
        t_current_scores = np.sum(t_local_scores, axis=1)

    else:
        raise ValueError(f'initial_adj must be 2- or 3-dimensional. (shape={initial_adj.shape})')


    T_samples, T_scores, T_swaps, propose, accept, last_adj = pop_global(data, card, random_global, random_local, random_swaps,\
                                                                          n_nodes, adj_matrices, ancestors, cpdags, T_order, identity_matrix,\
                                                                          fan_in_res, t_moves, t_add, t_rev, ess, t_local_scores, t_current_scores,\
                                                                          its_global, its_local, n_swaps, burnin, n_temp, t_ladder, chain_order)
    args = {
        'Type': 'Population',
        'initial_adj': initial_adj,
        't_ladder': t_ladder,
        'n_swaps': n_swaps,
        'burnin': burnin,
        'iterations': [its_global, its_local],
        'ess': ess,
        'seed': seed
    }
    return mcmc_output([T_samples, T_scores, T_swaps, propose, accept], args), last_adj

def init_mixed(data, initial_adj=None, t_ladder=None, options={}):
    its_global = options.get('its_global', 1000)
    its_local = options.get('its_local', 20)
    n_swaps = options.get('n_swaps', 10)
    n_ladder = options.get('n_ladder', None)
    seed = options.get('seed', None)
    fan_in_res = options.get('fan_in_res', None)
    ess = options.get('ess', 10)
    burnin = options.get('burnin', its_global*its_local//2)
    burn_threshold = burnin//its_local
    
    options_pop = {
        'its_global': burn_threshold,
        'its_local': its_local,
        'n_swaps': n_swaps,
        'seed': seed,
        'fan_in_res': fan_in_res,
        'ess': ess,
        'burnin': burn_threshold,
        'n_ladder': n_ladder,
    }

    pop_mcmc, mid_adj = init_population(data, initial_adj, t_ladder, options_pop)

    options_one = {
        'iterations': (its_global-burn_threshold)*its_local,
        'seed': seed,
        'fan_in_res': fan_in_res,
        'ess': ess,
        'burnin': 0
    }

    one_mcmc, last_adj  = init_mcmc(data, initial_adj=mid_adj, t_inv=1, options=options_one)
    return one_mcmc, (mid_adj, last_adj)