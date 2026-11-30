from numba import njit
import numpy as np
import math

# Compute ancestor and CPDAG matrices

@njit
def dfs_njit(adj_matrix, adj_size, ancestor_matrix, current, ancestor):
    for node in range(adj_size):
        if adj_matrix[ancestor][node]:
            if not ancestor_matrix[current][node]:
                ancestor_matrix[current][node] = 1
                dfs_njit(adj_matrix, adj_size, ancestor_matrix, current, node)

@njit
def compute_ancestor_matrix_njit(adj_matrix):

    n = len(adj_matrix)
    ancestor_matrix = np.zeros((n, n), dtype=np.bool_)

    for node in range(n):
        dfs_njit(adj_matrix, n, ancestor_matrix, node, node)

    # Transpose to match the convention: ancestor_matrix[i][j] = 1
    # means node j is an ancestor of node i
    return ancestor_matrix.T

@njit
def order_edges_njit(adj_matrix, topo_order, n_edges):
    # Chickering 1995
    unordered_matrix = adj_matrix.copy()
    order = np.empty((n_edges, 2), dtype=np.uint16) # kth element being (i,j) means that the kth edge is (i,j)
    y_idx = 0 # lowest ordered node unordered edge incident index
    i = 0
    while np.any(unordered_matrix):
        y = topo_order[y_idx]
        unordered_edges = unordered_matrix[:,y]
        if np.any(unordered_edges):
            unordered_indices = np.nonzero(unordered_edges)[0]
            unordered_reordered = topo_order[np.isin(topo_order, unordered_indices)]
            for x in np.flip(unordered_reordered):
                order[i] = [x, y]
                unordered_matrix[x, y] = False
                i += 1
        else:
            y_idx += 1
    return order

@njit
def cpdag_njit(adj_matrix, topo_order):
    # Chickering 1995
    cpdag_matrix = adj_matrix.copy()
    n_edges = np.sum(adj_matrix)
    edge_order = order_edges_njit(adj_matrix, topo_order, n_edges)
    labels = np.zeros(n_edges, dtype=np.uint8)
    unknown = np.full(n_edges, True, dtype=np.bool_)
    while np.any(unknown):
        (x,y) = edge_order[unknown][0]
        Ws = edge_order[:,0][(edge_order[:,1]==x) & (labels==1)]
        stay = True
        for w in Ws:
            if not adj_matrix[w,y]:
                compel = edge_order[:,1]==y
                labels[compel] = 1
                unknown[compel] = False
                stay = False
                break
            else:
                compel = (edge_order[:,0]==w) & (edge_order[:,1]==y) # optimize by reusing previous computation
                labels[compel] = 1
                unknown[compel] = False

        if stay:
            Zs = adj_matrix[:,y].copy()
            Zs[x] = 0
            Zs[np.nonzero(adj_matrix[:,x])[0]] = 0
            if np.any(Zs):
                compel = (edge_order[:,1]==y) & unknown
                labels[compel] = 1
                unknown[compel] = False
            else:
                compel = (edge_order[:,1]==y) & unknown
                cpdag_matrix[y, edge_order[:,0][compel]] = True
                labels[compel] = 2
                unknown[compel] = False

    return cpdag_matrix



@njit
def xtopological_order_njit(adj_matrix):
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

@njit
def topological_order_njit(adj_matrix):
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

# Scores

@njit
def gammaln_njit(x):
    return math.lgamma(x)

@njit
def uint64_argsort_13bit(arr):
    # Radix sort on 13-bit bytes. Works only with 64-bit integer inputs. 2x faster than np.argsort(arr).
    n = arr.size

    order = np.arange(n, dtype=np.uint32)
    new_order = np.empty_like(order)
    count = np.zeros(8192, dtype=np.uint32)

    mask = np.uint64(8191)
    for shift in (0, 13, 26, 39, 52):
        count[:] = 0
        for i in range(n):
            byte = (arr[i] >> shift) & mask
            count[byte] += 1
        for i in range(1, 8192):
            count[i] += count[i-1]

        for i in range(n-1, -1, -1):
            byte = (arr[order[i]] >> shift) & mask
            pos = count[byte]-1
            new_order[pos] = order[i]
            count[byte] = pos
        order, new_order = new_order, order
    return order

@njit
def local_bde_njit_mxrd(data, data_card, node, parent_idxs, ess=10):
    n_data = len(data)

    r_i = data_card[node]

    # mixed radix encoding, bases are cardinalities of each data column (parent)
    enc_data = np.zeros(n_data, dtype=np.uint64)
    for row in range(n_data):
        enc = 0
        radix = 1
        for p in parent_idxs:
            enc += data[row, p]*radix
            radix *= data_card[p]

        enc_data[row] = enc
    order = uint64_argsort_13bit(enc_data)

    alpha_ij = np.float64(ess)
    for p in parent_idxs:
        alpha_ij /= data_card[p]

    alpha_ijk = alpha_ij/r_i

    score = np.float64(0.0)
    i_0 = 0 # index of first parent in the set of with this configuration
    node_col = data[:, node]
    while i_0 < n_data:
        parent_conf = enc_data[order[i_0]]
        i_f = i_0+1 # index of last parent in the set of this configuration
        while (i_f < n_data) and (enc_data[order[i_f]] == parent_conf):
            i_f += 1
        N_ij = i_f - i_0

        score += gammaln_njit(alpha_ij) - gammaln_njit(alpha_ij + N_ij)

        node_counts = np.zeros(r_i, dtype=np.uint32)
        for row in range(i_0, i_f):
            node_counts[node_col[order[row]]] += 1

        for k in range(r_i):
            N_ijk = node_counts[k]
            score += gammaln_njit(alpha_ijk + N_ijk) - gammaln_njit(alpha_ijk)

        i_0 = i_f
    return score

@njit
def radix_argsort(data, data_card, indices):
    (n_rows, n_cols) = data.shape
    order = np.arange(n_rows, dtype=np.uint16)
    new_order = np.empty_like(order)

    for c in indices:
        b = data_card[c]
        count = np.zeros(b, dtype=np.uint32)
        
        for i in range(n_rows):
            count[data[i, c]] += 1

        for i in range(1, b):
            count[i] += count[i-1]

        for i in range(n_rows-1, -1, -1):
            count[data[order[i],c]] -= 1
            new_order[count[data[order[i],c]]] = order[i]
        order, new_order = new_order, order
    return order

@njit
def local_bde_njit_base(data, data_card, node, parent_idxs, ess=10):
    n_data = len(data)

    r_i = data_card[node]

    order = radix_argsort(data, data_card, parent_idxs)

    alpha_ij = np.float64(ess)
    for p in parent_idxs:
        alpha_ij /= data_card[p]

    alpha_ijk = alpha_ij/r_i

    score = np.float64(0.0)
    i_0 = 0 # index of first parent in the set of with this configuration
    node_col = data[:, node]
    parents = data[:, parent_idxs]
    while i_0 < n_data:
        parent_conf = parents[order[i_0]]
        i_f = i_0+1 # index of last parent in the set of this configuration
        while (i_f < n_data) and np.all(parents[order[i_f]] == parent_conf):
            i_f += 1
        N_ij = i_f - i_0

        score += gammaln_njit(alpha_ij) - gammaln_njit(alpha_ij + N_ij)

        node_counts = np.zeros(r_i, dtype=np.uint32)
        for row in range(i_0, i_f):
            node_counts[node_col[order[row]]] += 1

        for k in range(r_i):
            N_ijk = node_counts[k]
            score += gammaln_njit(alpha_ijk + N_ijk) - gammaln_njit(alpha_ijk)

        i_0 = i_f
    return score

@njit
def fnv_hash(data, indices):
    (n_rows, n_cols) = data.shape
    
    data_hash = np.empty(n_rows, dtype=np.uint64)
    fnv_offset = np.uint64(14695981039346656037)
    fnv_prime = np.uint64(1099511628211)

    for i in range(n_rows):
        h = fnv_offset
        for c in indices:
            h ^= np.uint64(data[i, c])
            h *= fnv_prime
        data_hash[i] = h

    return data_hash

@njit
def local_bde_njit_hash(data, data_card, node, parent_idxs, ess=10):
    n_data = len(data)

    r_i = data_card[node]

    # mixed radix encoding, bases are cardinalities of each data column (parent)
    data_hash = fnv_hash(data, parent_idxs)
    order = uint64_argsort_13bit(data_hash)

    alpha_ij = np.float64(ess)
    for p in parent_idxs:
        alpha_ij /= data_card[p]

    alpha_ijk = alpha_ij/r_i

    score = np.float64(0.0)
    i_0 = 0 # index of first parent in the set of with this configuration
    node_col = data[:, node]
    while i_0 < n_data:
        parent_conf = data_hash[order[i_0]]
        #true_conf = data[order[i_0], parent_idxs]

        i_f = i_0+1 # index of last parent in the set of this configuration
        while (i_f < n_data) and (data_hash[order[i_f]] == parent_conf):
            #if np.any(true_conf != data[order[i_f], parent_idxs]):
            #    print('FNV HASH COLLISION')
            i_f += 1
        N_ij = i_f - i_0

        score += gammaln_njit(alpha_ij) - gammaln_njit(alpha_ij + N_ij)

        node_counts = np.zeros(r_i, dtype=np.uint32)
        for row in range(i_0, i_f):
            node_counts[node_col[order[row]]] += 1

        for k in range(r_i):
            N_ijk = node_counts[k]
            score += gammaln_njit(alpha_ijk + N_ijk) - gammaln_njit(alpha_ijk)

        i_0 = i_f
    return score

# Update adjcacency and ancestor matrices

@njit
def add_edge_njit(adj_matrix, ancestor_matrix, topo_order, edge, rev=False):
    i,j = edge
    if adj_matrix[i,j]:
        print(adj_matrix)
        raise Exception(f'Edge {edge} already exists. Reversal {rev}.')
    
    # update I
    adj_matrix[i,j] = True
    topo_order[:] = topological_order_njit(adj_matrix)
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

@njit
def remove_edge_njit(adj_matrix, ancestor_matrix, topo_order, edge, rev=False):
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
    order = topological_order_njit(adj_matrix)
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

@njit
def flip_edge_njit(adj_matrix, ancestor_matrix, topo_order, edge):
    i,j = edge
    remove_edge_njit(adj_matrix, ancestor_matrix, None, (i,j), rev=True)
    add_edge_njit(adj_matrix, ancestor_matrix, topo_order, (j,i), rev=True)
    return

@njit
def update_njit(adj_matrix, ancestor_matrix, cpdag, topo_order, move_type, edge):
    if move_type == 2:
        add_edge_njit(adj_matrix, ancestor_matrix, topo_order, edge)
        #cpdag[:] = cpdag_njit(adj_matrix, topo_order)
        return
    if move_type == 1:
        remove_edge_njit(adj_matrix, ancestor_matrix, topo_order, edge)
        #cpdag[:] = cpdag_njit(adj_matrix, topo_order)
        return
    if move_type == 3:
        flip_edge_njit(adj_matrix, ancestor_matrix, topo_order, edge)
        #cpdag[:] = cpdag_njit(adj_matrix, topo_order)
        return
    raise ValueError(f'Unrecognized move type: {move_type}')

@njit
def matmul_bool(A, B):
    # Very Outdated
    if A.shape[1] != B.shape[0]:
        raise ValueError(f'Array dimension mismatch: {A.shape}, {B.shape}.')
    M = np.empty((A.shape[0], B.shape[1]), dtype=np.bool_)
    for i in range(A.shape[0]):
        for j in range(B.shape[1]):
            M[i,j] = np.any(np.logical_and(A[i],B[:,j]))
    return M

# Neighbor counts

@njit
def count_neighbors_njit(adj_matrix, ancestor_matrix, cpdag, n_nodes, fan_in_res, identity_matrix):
    # Outdated
    # This one just counts neighbors, doesn't propose a new one. Only used in initialization.
    # Takes cpdag as argument because one may want to exclude normally reversible edges.

    # 1. Edge addition
    add_operations_matrix = ~(identity_matrix | adj_matrix | ancestor_matrix)
    num_addition = np.sum(add_operations_matrix)
    # 2. Edge deletion
    del_indices = np.argwhere(adj_matrix)
    num_deletion = len(del_indices)
    # 3. Edge reversal
    #rev_operations_matrix = (adj_matrix - matmul_bool(ancestor_matrix.T, adj_matrix)) == 1#np.logical_and((adj_matrix - matmul_bool(ancestor_matrix.T, adj_matrix)) == 1, 1-cpdag.T)
    #num_reversal = np.sum(rev_operations_matrix)
    if fan_in_res is None:
        num_flips = num_deletion
        flip_indices = del_indices
    else:
        rev_mask = np.empty((n_nodes, n_nodes), dtype=np.bool_) # CAN be flipped and stay under fan_in_res
        col_sums = np.sum(adj_matrix, axis=0, dtype=np.uint16)
        for i in range(n_nodes):
            i_can_take_parents = (col_sums[i] < fan_in_res)
            rev_mask[i] = adj_matrix[i] & i_can_take_parents
        flip_indices = np.argwhere(rev_mask)
        num_flips = len(flip_indices)
        
        add_mask = ~(identity_matrix | adj_matrix | ancestor_matrix | (col_sums >= fan_in_res))
        add_indices = np.argwhere(add_mask)
        
    rev_filter = np.full(num_flips, True, dtype=np.bool_)
    for l in range(num_flips):
        (i,j) = flip_indices[l]
        for k in range(len(adj_matrix)):
            if ancestor_matrix[k,i] & adj_matrix[k,j]:
                rev_filter[l] = False
                break

    rev_indices = flip_indices[rev_filter]
    num_reversal = len(rev_indices)
    num_total = num_addition + num_deletion + num_reversal
    q_total = 1/num_total if num_total else 0
    return q_total

@njit
def neighbor_njit(adj_matrix, ancestor_matrix, cpdag, n_nodes, fan_in_res, identity_matrix):
    # Outdated
    # Counts neighbors and proposes new DAG.
     # Takes cpdag as argument because one may want to exclude normally reversible edges.
     
    del_indices = np.argwhere(adj_matrix)
    num_deletion = len(del_indices)
    #rev_mask = (adj_matrix - matmul_bool(ancestor_matrix.T, adj_matrix)) == 1#np.logical_and((adj_matrix - matmul_bool(ancestor_matrix.T, adj_matrix)) == 1, 1-cpdag.T)
    #rev_indices = np.argwhere(rev_mask)
    if fan_in_res is None:
        flip_indices = del_indices
        num_flips = num_deletion
        add_mask = ~(identity_matrix | adj_matrix | ancestor_matrix)
        add_indices = np.argwhere(add_mask)
    else:
        rev_mask = np.empty((n_nodes, n_nodes), dtype=np.bool_) # CAN be flipped and stay under fan_in_res
        col_sums = np.sum(adj_matrix, axis=0, dtype=np.uint16)
        for i in range(n_nodes):
            i_can_take_parents = (col_sums[i] < fan_in_res)
            rev_mask[i] = adj_matrix[i] & i_can_take_parents
        flip_indices = np.argwhere(rev_mask)
        num_flips = len(flip_indices)
        
        add_mask = ~(identity_matrix | adj_matrix | ancestor_matrix | (col_sums >= fan_in_res))
        add_indices = np.argwhere(add_mask)
    
    rev_filter = np.full(num_flips, True, dtype=np.bool_)
    for l in range(num_flips):
        (i,j) = flip_indices[l]
        for k in range(n_nodes):
            if ancestor_matrix[k,i] & adj_matrix[k,j]:
                rev_filter[l] = False
                break

    rev_indices = flip_indices[rev_filter]
    num_reversal = len(rev_indices)
    
    num_addition = len(add_indices)

    num_total = num_addition + num_deletion + num_reversal

    random_index = np.random.randint(1, num_total + 1)
    new_adj = adj_matrix.copy()

    if random_index <= num_deletion:
        i, j = del_indices[random_index - 1]
        new_adj[i, j] = 0
        move_type = 1 # delete
        '''print(adj_matrix)
        print(del_indices)
        print(i,j)'''

    elif random_index > num_total - num_reversal:
        i, j = rev_indices[random_index - (num_total - num_reversal) - 1]
        new_adj[i, j] = 0
        new_adj[j, i] = 1
        move_type = 3 # reverse

    else:
        i, j = add_indices[random_index - num_deletion - 1]
        #print(f'ADDED {(i,j)}, ADJ {adj_matrix[i,j]}, ANC {ancestor_matrix[i,j]}/{ancestor_matrix[j,i]}')
        new_adj[i, j] = 1
        move_type = 2 # add
        '''print(adj_matrix)
        print(ancestor_matrix)
        print(add_mask)
        print(add_indices)
        print(i,j)'''

    q_total = 1/num_total if num_total else 0
    return q_total, new_adj, move_type, (i, j)

@njit
def search_neighbors_njit(adj_matrix, ancestor_matrix, n_nodes, fan_in_res, identity_matrix):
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

@njit
def propose_neighbor_njit(data, card, ess, local_scores, n_nodes, fan_in_res, identity_matrix, adj_matrix, ancestor, topo_order, num_moves, add_mask, rev_mask):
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
        new_score = local_bde_njit_hash(data, card, dst, np.where(new_adj[:,dst])[0], ess)
        cached_new_scores[0] = new_score
        score_diff = new_score - old_score

    elif move_type == 3:
        n_changes = 2
        changed_nodes[:] = (src, dst)
        old_score = local_scores[dst] + local_scores[src]
        new_score_dst = local_bde_njit_hash(data, card, dst, np.where(new_adj[:,dst])[0], ess)
        new_score_src = local_bde_njit_hash(data, card, src, np.where(new_adj[:,src])[0], ess)
        cached_new_scores[:] = (new_score_src, new_score_dst)
        score_diff = new_score_dst + new_score_src - old_score

    return n_changes, changed_nodes, cached_new_scores, score_diff, new_adj, new_anc, new_order, p_num_moves, p_add_mask, p_rev_mask 

@njit(cache=True)
def get_cpdag(adj_matrix):
    return cpdag_njit(adj_matrix, topological_order_njit(adj_matrix))

@njit(cache=True)
def score_dag_njit_mxrd(data, data_card, adj_matrix, ess=10):
    score = 0.0
    for i in range(len(adj_matrix)):
        score += local_bde_njit_mxrd(data, data_card, i, np.nonzero(adj_matrix[:,i])[0], ess)
    return score

@njit(cache=True)
def score_dag_njit_base(data, data_card, adj_matrix, ess=10):
    score = 0.0
    for i in range(len(adj_matrix)):
        score += local_bde_njit_base(data, data_card, i, np.nonzero(adj_matrix[:,i])[0], ess)
    return score

@njit(cache=True)
def score_dag_njit_hash(data, data_card, adj_matrix, ess=10):
    score = 0.0
    for i in range(len(adj_matrix)):
        score += local_bde_njit_hash(data, data_card, i, np.nonzero(adj_matrix[:,i])[0], ess)
    return score

def score_posterior(data, mean_cpdag, ess=10, threshold=0.5, method=2):
    (n,m) = data.shape

    card = np.empty(m, dtype=np.uint16)
    for i in range(m):
        card[i] = np.unique(data[:, i]).size

    invalid_cols = np.where(card<1)[0]
    if len(invalid_cols) > 0:
        raise ValueError(f'Columns {invalid_cols} have invalid cardinality {card[invalid_cols]}.')

    g = mean_cpdag > threshold
    levels = np.sort(np.unique(mean_cpdag.flatten()[g.flatten()]))
    for l in levels:
        try:
            adj = pdag_to_dag(g)
        except ValueError:
            g = mean_cpdag > l
            continue
        except Exception as e:
            raise Exception(e)
        else:
            if method == 0:
                return score_dag_njit_base(data, card, adj, ess), adj
            if method == 1:
                return score_dag_njit_mxrd(data, card, adj, ess), adj
            if method == 2:
                return score_dag_njit_hash(data, card, adj, ess), adj
            raise ValueError(f'Unsupported method: {method}')
    raise ValueError('No valid DAG extension found.')