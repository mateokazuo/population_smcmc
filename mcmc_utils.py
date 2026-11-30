import numpy as np
from math import lgamma as gammaln
import pandas as pd

def gelman_rubin(means, varis, n_samples):
    # means, varis are 2d arrays: (n_simulations, n_steps)
    # n_simulations is how many times we have simulated these n_samples
    # n_steps is how many sets of n_samples we have (example: rolling window)
    B = n_samples * np.var(means, ddof=1, axis=0)
    W = np.mean(varis, axis=0)
    return ( ((n_samples-1)/n_samples) * W + (1/n_samples) * B) / W

def dfs(adj_matrix, adj_size, ancestor_matrix, current, ancestor):

    for node in range(adj_size):
        if adj_matrix[ancestor][node]:
            if not ancestor_matrix[current][node]:
                ancestor_matrix[current][node] = 1
                dfs(adj_matrix, adj_size, ancestor_matrix, current, node)

def compute_ancestor_matrix(adj_matrix):

    n = len(adj_matrix)
    ancestor_matrix = np.zeros((n, n), dtype=int)

    for node in range(n):
        dfs(adj_matrix, n, ancestor_matrix, node, node)

    # Transpose to match the convention: ancestor_matrix[i][j] = 1
    # means node j is an ancestor of node i
    return ancestor_matrix.T

def topological_order_2(adj_matrix):
    graph = adj_matrix.copy() # graph[i,j] means there is an edge i -> j
    # from wikipedia pseudocode
    L = [] # Empty list that will contain the sorted elements
    fan_in = np.sum(graph, axis=0) # sum of each column (count of parents)
    S = np.where(fan_in==0)[0] # Set of all nodes with no incoming edge
    while len(S) > 0:
        n = S[0]
        S = S[1:]
        L.append(n)
        for m in np.where(graph[n])[0]:
            graph[n,m] = 0
            fan_in[m] -= 1
            if fan_in[m] == 0:
                S = np.append(S, m)
    if np.sum(graph) > 0:
        raise Exception('Cyclic')
    return np.array(L)

def topological_order_n(adj_matrix):
    graph = adj_matrix.copy() # graph[i,j] means there is an edge i -> j
    # from wikipedia pseudocode
    L = np.empty(len(adj_matrix), dtype=np.uint16) # Empty list that will contain the sorted elements
    i = 0

    fan_in = np.sum(graph, axis=0) # sum of each column (count of parents)
    no_fan_in = np.where(fan_in==0)[0] # Set of all nodes with no incoming edge
    n_S = no_fan_in.size
    i_S = 0
    S = np.empty_like(L)
    S[:n_S] = no_fan_in
    while i_S < n_S:
        n = S[i_S]
        i_S += 1
        L[i] = n
        i += 1
        for m in np.where(graph[n])[0]:
            graph[n,m] = 0
            fan_in[m] -= 1
            if fan_in[m] == 0:
                S[n_S] = m
                n_S += 1
    if np.sum(graph) > 0:
        raise Exception('Cyclic')
    return L

def add_edge_n(adj_matrix, ancestor_matrix, topo_order, edge, rev=False):
    i,j = edge
    if adj_matrix[i,j]:
        print(adj_matrix)
        raise Exception(f'Edge {edge} already exists. Reversal {rev}.')
    
    # update I
    adj_matrix[i,j] = True
    topo_order[:] = topological_order_n(adj_matrix)
    # take new parent (i) and its ancestors (u)
    u = np.where(ancestor_matrix[i])[0]
    u = np.append(u, i)

    # take new child (j) and its descendants (w)
    w = np.where(ancestor_matrix[:,j])[0]
    w = np.append(w,j)
    for ww in w:
        for uu in u:
            ancestor_matrix[ww, uu] = True
    return

def remove_edge_n(adj_matrix, ancestor_matrix, topo_order, edge, rev=False):
    # update ancestor matrix of DAG
    # ancestor_matrix[i,j] means that j is an ancestor of i
    # adj_matrix[i,j] means there is an edge from i to j (so i is a parent of j)
    # which may be a bit confusing, but it follows the convention in the article

    i,j = edge
    if not adj_matrix[i,j]:
        print(adj_matrix)
        raise Exception(f'Edge {edge} does not exist. Reversal {rev}.')
    
    # update I
    adj_matrix[i,j] = False

    # find topological order
    order = topological_order_n(adj_matrix)
    if topo_order is not None:
        topo_order[:] = order

    # remove all ancestors of j and its descendants
    desc = np.where(ancestor_matrix[:,j])[0]
    ancestor_matrix[desc] = False
    ancestor_matrix[j] = False
    
    # determine parents (w) of j
    ws = np.where(adj_matrix[:,j])[0] # this exludes i because I(i,j) = 0 above
    # give j its parents back
    ancestor_matrix[j,ws] = True
    for w in ws:
        # determine ancestors (u) of these parents
        u = np.where(ancestor_matrix[w])[0]
        # now j receives these ancestors too
        ancestor_matrix[j,u] = True
    
    # get descendants (k) in topological order
    ks = order[np.isin(order,desc)]
    for k in ks:
        # determine parents (w) of k
        ws = np.where(adj_matrix[:,k])[0]
        # give k its parents back
        ancestor_matrix[k,ws] = True
        for w in ws:
            # determine ancestors (u) of these parents
            u = np.where(ancestor_matrix[w])[0]
            # now k receives these ancestors too
            ancestor_matrix[k, u] = True
    return

def flip_edge_n(adj_matrix, ancestor_matrix, topo_order, edge):
    i,j = edge
    remove_edge_njit(adj_matrix, ancestor_matrix, None, (i,j), rev=True)
    add_edge_njit(adj_matrix, ancestor_matrix, topo_order, (j,i), rev=True)
    return

def update_n(adj_matrix, ancestor_matrix, cpdag, topo_order, move_type, edge):
    if move_type == 2:
        add_edge_n(adj_matrix, ancestor_matrix, topo_order, edge)
        #cpdag[:] = cpdag_njit(adj_matrix, topo_order)
        return
    if move_type == 1:
        remove_edge_n(adj_matrix, ancestor_matrix, topo_order, edge)
        #cpdag[:] = cpdag_njit(adj_matrix, topo_order)
        return
    if move_type == 3:
        flip_edge_n(adj_matrix, ancestor_matrix, topo_order, edge)
        #cpdag[:] = cpdag_njit(adj_matrix, topo_order)
        return
    raise ValueError(f'Unrecognized move type: {move_type}')
def add_edge(adj_matrix, ancestor_matrix, topo_order, edge):
    i,j = edge
    if adj_matrix[i,j]:
        print(adj_matrix)
        raise Exception(f'Edge {edge} already exists.')
    
    # update I
    adj_matrix[i,j] = 1
    topo_order[:] = topological_order_2(adj_matrix)
    # take new parent (i) and its ancestors (u)
    u = np.where(ancestor_matrix[i])[0]
    u = np.append(u, i)

    # take new child (j) and its descendants (w)
    w = np.where(ancestor_matrix[:,j])[0]
    w = np.append(w,j)
    ancestor_matrix[np.ix_(w,u)] = 1 # index array
    return

def remove_edge(adj_matrix, ancestor_matrix, topo_order, edge):
    # update ancestor matrix of DAG efficiently
    # ancestor_matrix[i,j] means that j is an ancestor of i
    # adj_matrix[i,j] means there is an edge from i to j (so i is a parent of j)
    # which may be a bit confusing, but it follows the convention in the article
    # CAN STILL BE OPTIMIZED
    i,j = edge
    if not adj_matrix[i,j]:
        print(adj_matrix)
        raise Exception(f'Edge {edge} does not exist.')
    
    # update I
    adj_matrix[i,j] = 0

    # find topological order
    # COMPUTE IN MCMC LOOP AND PASS HERE
    order = topological_order_2(adj_matrix)
    if topo_order is not None:
        topo_order[:] = order
    # remove all ancestors of j and its descendants
    desc = np.where(ancestor_matrix[:,j])[0]
    ancestor_matrix[desc] = 0
    ancestor_matrix[j] = 0
    
    # determine parents (w) of j
    ws = np.where(adj_matrix[:,j])[0] # this exludes i because I(i,j) = 0 above
    # give j its parents back
    ancestor_matrix[j,ws] = 1
    for w in ws:
        # determine ancestors (u) of these parents
        u = np.where(ancestor_matrix[w])[0]
        # now j receives these ancestors too
        ancestor_matrix[j,u] = 1
    
    # get descendants (k) in topological order
    ks = order[np.isin(order,desc)]
    for k in ks:
        # determine parents (w) of k
        ws = np.where(adj_matrix[:,k])[0]
        # give k its parents back
        ancestor_matrix[k,ws] = 1
        for w in ws:
            # determine ancestors (u) of these parents
            u = np.where(ancestor_matrix[w])[0]
            # now k receives these ancestors too
            ancestor_matrix[k, u] = 1
    return

def flip_edge(adj_matrix, ancestor_matrix, topo_order, edge):
    i,j = edge
    remove_edge(adj_matrix, ancestor_matrix, None, (i,j))
    add_edge(adj_matrix, ancestor_matrix, topo_order, (j,i))
    return

def update_q(adj_matrix, ancestor_matrix, topo_order, move_type, edge):
    if move_type == 'add':
        add_edge(adj_matrix, ancestor_matrix, topo_order, edge)
        return
    if move_type == 'delete':
        remove_edge(adj_matrix, ancestor_matrix, topo_order, edge)
        return
    if move_type == 'reverse':
        flip_edge(adj_matrix, ancestor_matrix, topo_order, edge)
        return
    raise ValueError(f'Unrecognized move type: {move_type}')

def count_Q(adj_matrix, ancestor_matrix):

    identity_matrix = np.eye(len(adj_matrix))

    # 1. Edge addition
    add_operations_matrix = (1 - identity_matrix - adj_matrix - ancestor_matrix) == 1
    num_addition = np.sum(add_operations_matrix)

    # 2. Edge deletion
    num_deletion = np.sum(adj_matrix)

    # 3. Edge reversal
    rev_operations_matrix = (adj_matrix - (ancestor_matrix.T@adj_matrix)) == 1 
    num_reversal = np.sum(rev_operations_matrix)

    num_total = num_addition + num_deletion + num_reversal
    q_total = 1/num_total if num_total else 0
    return q_total

def neighbor_Q(adj_matrix, ancestor_matrix):
    '''
    total, _, num_deletion, num_reversal = neighbour_count(adj_matrix, ancestor_matrix)

    if total == 0:
        return adj_matrix.copy(), None, None
    '''
    identity_matrix = np.eye(len(adj_matrix))

    del_indices = np.argwhere(adj_matrix == 1)
    num_deletion = np.sum(adj_matrix)
    rev_mask = (adj_matrix - (ancestor_matrix.T @ adj_matrix)) == 1
    rev_indices = np.argwhere(rev_mask)
    num_reversal = np.sum(rev_mask)
    add_mask = ( identity_matrix + adj_matrix + ancestor_matrix ) == 0
    add_indices = np.argwhere(add_mask)
    num_addition = np.sum(add_mask)

    num_total = num_addition + num_deletion + num_reversal

    random_index = np.random.randint(1, num_total + 1)
    new_adj = adj_matrix.copy()

    if random_index <= num_deletion:
        i, j = del_indices[random_index - 1]
        new_adj[i, j] = 0
        move_type = "delete"
        '''print(adj_matrix)
        print(del_indices)
        print(i,j)'''

    elif random_index > num_total - num_reversal:
        i, j = rev_indices[random_index - (num_total - num_reversal) - 1]
        new_adj[i, j] = 0
        new_adj[j, i] = 1
        move_type = "reverse"

    else:
        i, j = add_indices[random_index - num_deletion - 1]
        new_adj[i, j] = 1
        move_type = "add"
        '''print(adj_matrix)
        print(ancestor_matrix)
        print(add_mask)
        print(add_indices)
        print(i,j)'''

    q_total = 1/num_total if num_total else 0
    return q_total, new_adj, move_type, (i, j)
    
def search_neighbors_n(adj_matrix, ancestor_matrix, n_nodes, fan_in_res, identity_matrix):
    num_moves = np.empty(4, dtype=np.uint16)
    del_indices = np.argwhere(adj_matrix)
    num_moves[1] = np.sum(adj_matrix)

    if fan_in_res is None:
        flip_indices = del_indices
        rev_mask = adj_matrix.copy()
        num_flips = num_moves[1]
        add_mask = ~(identity_matrix | adj_matrix | ancestor_matrix)

    else:
        # Apply fan-in restrictions (not fully tested)
        col_sums = np.sum(adj_matrix, axis=0, dtype=np.uint16)

        fan_in_mask = col_sums < fan_in_res
        rev_mask = np.logical_and(adj_matrix.T, fan_in_mask).T

        flip_indices = np.argwhere(rev_mask)
        num_flips = len(flip_indices)
        
        add_mask = ~(identity_matrix | adj_matrix | ancestor_matrix) & fan_in_mask
    
    for l in range(num_flips):
        (i,j) = flip_indices[l]
        for k in range(n_nodes):
            if ancestor_matrix[k,i] & adj_matrix[k,j]:
                #rev_filter[l] = False
                rev_mask[i,j] = False
                break

    num_moves[2] = np.sum(add_mask)
    num_moves[3] = np.sum(rev_mask)
    num_moves[0] = num_moves[1]+num_moves[2]+num_moves[3]
    return num_moves, add_mask, rev_mask

def get_parents(adj):
    """
    Takes an adjacency matrix and returns a list 
    """
    n_nodes = adj.shape[0] 
    return {j: list(np.where(adj[:, j] == 1)[0]) for j in range(n_nodes)}
    
def local_bde_pandas(data: pd.DataFrame, node_idx: int, parent_indices, ess=10):
    """
    Computes the local BDeu score for a given node and its parents.
    """
    node = data.columns[node_idx]
    parents = data.columns[parent_indices]
    
    # r_i: number of states of the node
    r_i = data[node].nunique()
    
    # q_i: number of parent configurations
    q_i = 1
    for p in parents:
        q_i *= data[p].nunique()
        
    alpha_ijk = ess / (r_i * q_i)
    alpha_ij = ess / q_i
    
    score = 0.0

    # Group by parent configuration
    grouped = data.groupby(list(parents)) if len(parents) > 0 else [((), data)]
    for _, group in grouped:
        N_ij = len(group)
        score += gammaln(alpha_ij) - gammaln(alpha_ij + N_ij)
        
        for x_k_val, N_ijk in group[node].value_counts().items():
            score += gammaln(alpha_ijk + N_ijk) - gammaln(alpha_ijk)
    
    return score
from smcmc_utils import update_njit, search_neighbors_njit
def propose_neighbor_pandas(data, ess, local_scores, n_nodes, fan_in_res, identity_matrix, adj_matrix, ancestor, topo_order, num_moves, add_mask, rev_mask):
    random_index = np.random.randint(1, num_moves[0] + 1)
    new_adj = adj_matrix.copy()
    new_anc = ancestor.copy()
    new_order = topo_order.copy()

    if random_index <= num_moves[1]:
        # Deletion
        del_indices = np.argwhere(adj_matrix)
        i, j = del_indices[random_index - 1]
        move_type = 1

    elif random_index > num_moves[0] - num_moves[3]:
        # Reversal
        rev_indices = np.argwhere(rev_mask)
        i, j = rev_indices[random_index - (num_moves[0] - num_moves[3]) - 1]
        move_type = 3

    else:
        # Addition
        add_indices = np.argwhere(add_mask)
        i, j = add_indices[random_index - num_moves[1] - 1]
        move_type = 2

    # Update new_adj, new_anc, new_order with the modified edge
    update_njit(new_adj, new_anc, None, new_order, move_type, (i,j))

    # Search neighbors of proposed DAG
    p_num_moves, p_add_mask, p_rev_mask = search_neighbors_njit(new_adj, new_anc, n_nodes, fan_in_res, identity_matrix)

    # Get score difference between current and proposed DAGs
    (src, dst) = (i,j)
    changed_nodes = np.empty(2, dtype=np.uint16)
    cached_new_scores = np.empty(2, dtype=np.float32)
    if move_type < 3:
        n_changes = 1
        changed_nodes[0] = dst
        old_score = local_scores[dst]
        new_score = local_bde_pandas(data, dst, np.where(new_adj[:,dst])[0], ess)
        cached_new_scores[0] = new_score
        score_diff = new_score - old_score

    elif move_type == 3:
        n_changes = 2
        changed_nodes[:] = (src, dst)
        old_score = local_scores[dst] + local_scores[src]
        new_score_dst = local_bde_pandas(data, dst, np.where(new_adj[:,dst])[0], ess)
        new_score_src = local_bde_pandas(data, src, np.where(new_adj[:,src])[0], ess)
        cached_new_scores[:] = (new_score_src, new_score_dst)
        score_diff = new_score_dst + new_score_src - old_score

    return n_changes, changed_nodes, cached_new_scores, score_diff, new_adj, new_anc, new_order, p_num_moves, p_add_mask, p_rev_mask

def local_bde_numpy(data, node, parent_idxs, ess=10):
    node_col = data[:, node]
    parents = data[:, parent_idxs] if len(parent_idxs) > 0 else None

    if len(parent_idxs) > 0:
        # sort and split
        order = np.lexsort(parents.T[::-1])
        data = data[order]
        node_col = data[:, node]
        parents = data[:, parent_idxs]

        change = np.any(parents[1:] != parents[:-1], axis=1)
        boundaries = np.where(change)[0] + 1
        grouped = np.split(data, boundaries)
    else:
        grouped = [data]

    r_i = np.unique(node_col).size
    
    # q_i: number of parent configurations
    q_i = 1
    for p in parent_idxs:
        q_i *= np.unique(data[:,p]).size
    alpha_ijk = ess / (r_i * q_i)
    alpha_ij = ess / q_i
    score = 0.0

    for group in grouped:
        node_g = group[:, node]

        N_ij = len(group)
        score += gammaln(alpha_ij) - gammaln(alpha_ij + N_ij)

        vals, counts = np.unique(node_g, return_counts=True)
        for N_ijk in counts:
            score += gammaln(alpha_ijk + N_ijk) - gammaln(alpha_ijk)
    
    return score
    
def propose_neighbor_numpy(data, ess, local_scores, n_nodes, fan_in_res, identity_matrix, adj_matrix, ancestor, topo_order, num_moves, add_mask, rev_mask):
    random_index = np.random.randint(1, num_moves[0] + 1)
    new_adj = adj_matrix.copy()
    new_anc = ancestor.copy()
    new_order = topo_order.copy()

    if random_index <= num_moves[1]:
        # Deletion
        del_indices = np.argwhere(adj_matrix)
        i, j = del_indices[random_index - 1]
        move_type = 1

    elif random_index > num_moves[0] - num_moves[3]:
        # Reversal
        rev_indices = np.argwhere(rev_mask)
        i, j = rev_indices[random_index - (num_moves[0] - num_moves[3]) - 1]
        move_type = 3

    else:
        # Addition
        add_indices = np.argwhere(add_mask)
        i, j = add_indices[random_index - num_moves[1] - 1]
        move_type = 2

    # Update new_adj, new_anc, new_order with the modified edge
    update_njit(new_adj, new_anc, None, new_order, move_type, (i,j))

    # Search neighbors of proposed DAG
    p_num_moves, p_add_mask, p_rev_mask = search_neighbors_njit(new_adj, new_anc, n_nodes, fan_in_res, identity_matrix)

    # Get score difference between current and proposed DAGs
    (src, dst) = (i,j)
    changed_nodes = np.empty(2, dtype=np.uint16)
    cached_new_scores = np.empty(2, dtype=np.float32)
    if move_type < 3:
        n_changes = 1
        changed_nodes[0] = dst
        old_score = local_scores[dst]
        new_score = local_bde_numpy(data, dst, np.where(new_adj[:,dst])[0], ess)
        cached_new_scores[0] = new_score
        score_diff = new_score - old_score

    elif move_type == 3:
        n_changes = 2
        changed_nodes[:] = (src, dst)
        old_score = local_scores[dst] + local_scores[src]
        new_score_dst = local_bde_numpy(data, dst, np.where(new_adj[:,dst])[0], ess)
        new_score_src = local_bde_numpy(data, src, np.where(new_adj[:,src])[0], ess)
        cached_new_scores[:] = (new_score_src, new_score_dst)
        score_diff = new_score_dst + new_score_src - old_score

    return n_changes, changed_nodes, cached_new_scores, score_diff, new_adj, new_anc, new_order, p_num_moves, p_add_mask, p_rev_mask

def auroc(mean_cpdag, true_cpdag):
    ordau = np.flip(np.argsort(mean_cpdag.flatten()))
    coupled = np.column_stack((mean_cpdag.flatten(), true_cpdag.flatten()))[ordau]
    tpr = np.zeros(len(coupled))
    fpr = np.zeros(len(coupled))
    tpos = np.sum(true_cpdag)
    tneg = true_cpdag.size - tpos
    for i in range(len(coupled)):
        if coupled[i, 1]:
            tpr[i:] += 1/tpos
        else:
            fpr[i:] += 1/tneg
    return np.trapezoid(tpr, fpr)
