import os
os.environ['NUMEXPR_MAX_THREADS'] = '16'
import numpy as np
import pandas as pd


###############################################################################################
#################################### EVALUATION FRAMEWORK #####################################
###############################################################################################

###############################################################################################

def generate_random_dag(n, edge_prob=0.3, seed=None):

    """
    Generates a random Directed Acyclic Graph (DAG) with `n` nodes using a topological ordering.

    Edges are added from earlier to later nodes in a randomly chosen topological order 
    with probability `edge_prob`.

    Parameters:
        n (int): Number of nodes in the graph.
        edge_prob (float): Probability of including an edge between two valid nodes.
        seed (int, optional): Random seed for reproducibility.

    Returns:
        tuple:
            - adj_matrix (np.ndarray): An (n x n) NumPy array representing the adjacency matrix of the DAG.
              Entry (i, j) is 1 if there is a directed edge from node i to node j, otherwise 0.
            - topo_order (List[int]): A list of node indices representing the topological order used.
    """

    if seed is not None:
        np.random.seed(seed)

    # Randomise topological order
    topo_order = np.random.permutation(n).tolist()

    # Initialise n x n matrix with zeros
    adj_matrix = np.zeros((n, n), dtype=int)

    # Add edges from earlier to later in the topological order
    for i in range(n):
        for j in range(i + 1, n):
            if np.random.rand() < edge_prob:
                from_node = topo_order[i]
                to_node = topo_order[j]
                adj_matrix[from_node][to_node] = 1

    return adj_matrix, topo_order

###############################################################################################

def generate_polytree(n, seed = None):

    """
    Generates a random polytree (a DAG with no undirected cycles and a single connected component).

    Each node is added to the tree with a random directed edge from an already connected node.

    Parameters:
        n (int): Number of nodes in the polytree.
        seed (int, optional): Random seed for reproducibility.

    Returns:
        np.ndarray: Adjacency matrix of the polytree.
    """

    if seed is not None:
        np.random.seed(seed)

    if n < 2:
        raise ValueError("A polytree requires at least 2 nodes.")
    
    # Initialise adjacency matrix
    adj_matrix = np.zeros((n, n), dtype=int)  

    # Generate nodes listed in a random order
    nodes = np.random.permutation(n).tolist()

    # Build a spanning tree
    connected_nodes = {nodes[0]}  # Start with a random root
    remaining_nodes = set(nodes[1:])  # Nodes to be connected

    while remaining_nodes:
        
        parent = np.random.choice(list(connected_nodes))  # Pick a connected node
        child = np.random.choice(list(remaining_nodes))  # Pick an unconnected node

        # Randomly assign direction
        if np.random.rand() < 0.5:
            adj_matrix[parent][child] = 1  # parent to child
        else:
            adj_matrix[child][parent] = 1  # child to parent

        # Update connected and remaining sets
        connected_nodes.add(child)
        remaining_nodes.remove(child)

    return adj_matrix

###############################################################################################

def topological_sort_kahn(adj_matrix):

    """
    Performs Kahn's algorithm to compute a topological sort of a DAG.

    Parameters:
        adj_matrix (np.ndarray): Adjacency matrix of the DAG.

    Returns:
        List[int]: A valid topological ordering of the nodes.

    Raises:
        ValueError: If the graph contains a cycle.
    """

    n = adj_matrix.shape[0]
    in_degree = np.sum(adj_matrix, axis=0)
    zero_in_degree = [i for i in range(n) if in_degree[i] == 0]
    topo_order = []

    while zero_in_degree:
        node = zero_in_degree.pop()
        topo_order.append(node)

        for neighbor in range(n):
            if adj_matrix[node][neighbor] == 1:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    zero_in_degree.append(neighbor)

    if len(topo_order) != n:
        raise ValueError("Cycle detected — not a DAG")

    return topo_order

###############################################################################################

# TO DO: Better way to suggest edge surplus, perhaps dependent on network size

def generate_connected_dag(number_nodes, edge_surplus, seed=None):

    """
    Generates a connected DAG with a specified number of nodes and surplus edges.

    Starts from a polytree and adds additional edges (without forming cycles) up to `edge_surplus`.

    Parameters:
        number_nodes (int): Total number of nodes.
        edge_surplus (int): Number of extra edges to add beyond a spanning tree.
        seed (int, optional): Random seed for reproducibility.

    Returns:
        np.ndarray: Adjacency matrix of the resulting connected DAG.
    """

    # Calculate max possible edge count for a DAG
    max_possible_edges = number_nodes * (number_nodes - 1) // 2 # Max edges for a BN
    initial_edge_count = number_nodes - 1 # Number of edges for a polytree
    max_surplus = max_possible_edges - initial_edge_count

    if edge_surplus > max_surplus:
        print(f"[INFO] Requested edge_surplus ({edge_surplus}) exceeds max possible ({max_surplus}). Using max_surplus instead.")
        edge_surplus = max_surplus
        
    if seed is not None:
        np.random.seed(seed)

    # Start with a polytree
    adj_matrix = generate_polytree(number_nodes, seed)

    # Get current edge set
    existing_edges = set(zip(*np.where(adj_matrix == 1)))

    # Compute topological order
    topo_order = topological_sort_kahn(adj_matrix)
    node_indices = {node: i for i, node in enumerate(topo_order)}

    # Generate all possible acyclic edge candidates (i → j where i comes before j in topo)
    possible_edges = [
        (i, j) for i in range(number_nodes) for j in range(number_nodes)
        if node_indices[i] < node_indices[j] and (i, j) not in existing_edges
    ]

    # Shuffle edge candidates
    np.random.shuffle(possible_edges)

    # Add up to `edge_surplus` extra edges
    for i, j in possible_edges[:edge_surplus]:
        adj_matrix[i, j] = 1

    return adj_matrix

###############################################################################################

# NB: I think with specifying a seed, clusters of the same size may have the same BN structure

def generate_clustered_dag(total_nodes, num_clusters, max_surplus_per_cluster=0, seed=None):

    """
    Generates a DAG composed of multiple disconnected clusters, each a small DAG.

    Each cluster is generated independently and inserted into a block-diagonal position 
    in the global adjacency matrix.

    Parameters:
        total_nodes (int): Total number of nodes across all clusters.
        num_clusters (int): Number of disjoint clusters to create.
        max_surplus_per_cluster (int): Max number of extra edges allowed per cluster.
        seed (int, optional): Random seed for reproducibility.

    Returns:
        tuple:
            - adj_matrix (np.ndarray): Global adjacency matrix with block structure.
            - cluster_sizes (List[int]): Sizes of individual clusters.
    """

    if seed is not None:
        np.random.seed(seed)

    if total_nodes < num_clusters:
        raise ValueError("Number of clusters cannot exceed number of nodes")

    # Random partition: generate k-1 sorted cut points and take differences
    cuts = sorted(np.random.choice(range(1, total_nodes), num_clusters - 1, replace=False))
    cluster_sizes = np.diff([0] + cuts + [total_nodes])

    # Create empty global adjacency matrix
    adj_matrix = np.zeros((total_nodes, total_nodes), dtype=int)

    node_offset = 0
    for cluster_size in cluster_sizes:

        if cluster_size == 1:
            # A single node: no edges
            cluster_adj = np.zeros((1, 1), dtype=int)
        else:
            # Determine the max surplus possible for this cluster
            max_possible_surplus = (cluster_size * (cluster_size - 1)) // 2 - (cluster_size - 1)
            surplus = np.random.randint(0, min(max_surplus_per_cluster, max_possible_surplus) + 1)
            cluster_adj = generate_connected_dag(cluster_size, surplus)

        # Insert into global adjacency matrix
        adj_matrix[node_offset:node_offset+cluster_size, node_offset:node_offset+cluster_size] = cluster_adj

        node_offset += cluster_size

    return adj_matrix, cluster_sizes

###############################################################################################

def sample_categorical_bn(adj_matrix, n_samples=1000, max_outcomes=2, alpha_strength = 2, seed=None):

    """
    Samples data from a Bayesian Network with categorical variables and a given DAG structure.

    Parameters:
        adj_matrix (np.ndarray): Adjacency matrix defining the DAG structure.
        n_samples (int): Number of data samples to generate.
        max_outcomes (int): Maximum number of possible outcomes per variable.
        seed (int, optional): Random seed for reproducibility.

    Returns:
        tuple:
            - df (pd.DataFrame): Sampled dataset where each column is a variable.
            - var_info (dict): Metadata for each variable (e.g., number of outcomes, parent variables).
    """

    if seed is not None:
        np.random.seed(seed)

    # Initialise
    n_vars = adj_matrix.shape[0]
    data = np.zeros((n_samples, n_vars), dtype=int)
    var_info = {}

    # Randomly assign number of outcomes for each variable
    outcomes_per_var = np.random.randint(2, max_outcomes + 1, size=n_vars)

    # Compute topological order
    # - Need to make sure that all parents of a node have been sampled before sampling node itself
    topo_order = topological_sort_kahn(adj_matrix)

    # Generate CPDs
    cpd_tables = {}

    for var in topo_order:
        parents = np.where(adj_matrix[:, var] == 1)[0]
        num_outcomes = outcomes_per_var[var]
        var_info[f'X{var}'] = {'num_outcomes': num_outcomes, 'parents': [f'X{p}' for p in parents]}

        if len(parents) == 0:
            # Prior probabilities (1D array)
            dominant = np.random.randint(num_outcomes)
            probs = np.random.dirichlet(alpha_strength * np.eye(1, num_outcomes, k=dominant)[0] + 1) # Creates a one-hot vector with a one in the dominant outcome index parameter, 
            cpd_tables[var] = probs                                                                  # multiplies by alpha strength, and then adds a 1 to all empty cells for the other outcomes
        else:
            parent_outcomes = [outcomes_per_var[p] for p in parents]
            num_parent_configs = np.prod(parent_outcomes)
            probs = np.array([
               np.random.dirichlet(
                   alpha_strength * np.eye(1, num_outcomes, k=np.random.randint(num_outcomes))[0] + 1
               )
               for _ in range(num_parent_configs)
            ])
            cpd_tables[var] = (parents, parent_outcomes, probs)

    # Sample
    for i in range(n_samples):
        for var in topo_order:
            cpd = cpd_tables[var]
            if isinstance(cpd, np.ndarray):
                data[i, var] = np.random.choice(len(cpd), p=cpd)
            else:
                parents, parent_outcomes, probs = cpd
                parent_vals = data[i, parents]

                # Convert parent_vals to config index
                index = 0
                for val, base in zip(parent_vals, parent_outcomes):
                    index = index * base + val

                data[i, var] = np.random.choice(len(probs[index]), p=probs[index])

    # Create DataFrame
    col_names = [f'X{i}' for i in range(n_vars)]
    df = pd.DataFrame(data, columns=col_names)

    return df, var_info
    
def stample_categorical_bn(adj_matrix, outcomes_per_var, n_samples=1000, alpha_strength = 2, seed=None):

    """
    Samples data from a Bayesian Network with categorical variables and a given DAG structure.

    Parameters:
        adj_matrix (np.ndarray): Adjacency matrix defining the DAG structure.
        n_samples (int): Number of data samples to generate.
        max_outcomes (int): Maximum number of possible outcomes per variable.
        seed (int, optional): Random seed for reproducibility.

    Returns:
        tuple:
            - df (pd.DataFrame): Sampled dataset where each column is a variable.
            - var_info (dict): Metadata for each variable (e.g., number of outcomes, parent variables).
    """

    if seed is not None:
        np.random.seed(seed)

    # Initialise
    n_vars = adj_matrix.shape[0]
    data = np.zeros((n_samples, n_vars), dtype=int)
    var_info = {}

    # Randomly assign number of outcomes for each variable
    assert len(outcomes_per_var) == n_vars

    # Compute topological order
    # - Need to make sure that all parents of a node have been sampled before sampling node itself
    topo_order = topological_sort_kahn(adj_matrix)

    # Generate CPDs
    cpd_tables = {}

    for var in topo_order:
        parents = np.where(adj_matrix[:, var] == 1)[0]
        num_outcomes = outcomes_per_var[var]
        var_info[f'X{var}'] = {'num_outcomes': num_outcomes, 'parents': [f'X{p}' for p in parents]}

        if len(parents) == 0:
            # Prior probabilities (1D array)
            dominant = np.random.randint(num_outcomes)
            probs = np.random.dirichlet(alpha_strength * np.eye(1, num_outcomes, k=dominant)[0] + 1) # Creates a one-hot vector with a one in the dominant outcome index parameter, 
            cpd_tables[var] = probs                                                                  # multiplies by alpha strength, and then adds a 1 to all empty cells for the other outcomes
        else:
            parent_outcomes = [outcomes_per_var[p] for p in parents]
            num_parent_configs = np.prod(parent_outcomes)
            probs = np.array([
               np.random.dirichlet(
                   alpha_strength * np.eye(1, num_outcomes, k=np.random.randint(num_outcomes))[0] + 1
               )
               for _ in range(num_parent_configs)
            ])
            cpd_tables[var] = (parents, parent_outcomes, probs)

    # Sample
    for i in range(n_samples):
        for var in topo_order:
            cpd = cpd_tables[var]
            if isinstance(cpd, np.ndarray):
                data[i, var] = np.random.choice(len(cpd), p=cpd)
            else:
                parents, parent_outcomes, probs = cpd
                parent_vals = data[i, parents]

                # Convert parent_vals to config index
                index = 0
                for val, base in zip(parent_vals, parent_outcomes):
                    index = index * base + val

                data[i, var] = np.random.choice(len(probs[index]), p=probs[index])

    # Create DataFrame
    col_names = [f'X{i}' for i in range(n_vars)]
    df = pd.DataFrame(data, columns=col_names)

    return df, var_info

###############################################################################################

def introduce_mcar_missingness(df, num_vars_missing, min_frac=0.05, max_frac=0.2, seed=None):

    """
    Introduces Missing Completely At Random (MCAR) values into a given dataset.

    Randomly selects a subset of variables and replaces a random fraction of their 
    entries with NaNs.

    Parameters:
        df (pd.DataFrame): Input dataset.
        num_vars_missing (int): Number of variables to introduce missingness in.
        min_frac (float): Minimum fraction of missing values per selected variable.
        max_frac (float): Maximum fraction of missing values per selected variable.
        seed (int, optional): Random seed for reproducibility.

    Returns:
        tuple:
            - df_missing (pd.DataFrame): Dataset with missing values introduced.
            - missing_info (dict): Mapping of column names to their respective missing fractions.
    """
        
    if seed is not None:
        np.random.seed(seed)

    df_missing = df.copy()
    all_columns = df.columns.tolist()

    if num_vars_missing > len(all_columns):
        raise ValueError("Number of variables to augment exceeds number of columns in dataset.")

    # Randomly choose variables to introduce missing data into
    selected_vars = np.random.choice(all_columns, size=num_vars_missing, replace=False)

    missing_info = {}

    for var in selected_vars:
        missing_frac = np.random.uniform(min_frac, max_frac)
        n_missing = int(len(df) * missing_frac)

        missing_indices = np.random.choice(df.index, size=n_missing, replace=False)
        df_missing.loc[missing_indices, var] = np.nan

        missing_info[var] = round(missing_frac, 3)

    return df_missing, missing_info

###############################################################################################

def introduce_mar(df, n_incomplete=1, max_frac=0.2, strength=2.0, seed=None):
    """
    Introduce MAR missingness into a discrete dataset.

    For each of `n_incomplete` randomly chosen target variables,
    choose one random driver variable (different from the target).
    Missingness in the target depends on the levels of the driver:
    some driver levels have higher missing probabilities than others.

    Parameters:
        df : pd.DataFrame
            Complete discrete dataset.
        n_incomplete : int
            Number of variables to introduce missingness to.
        max_frac : float
            Maximum average missingness fraction per variable.
        strength : float
            > 1 increases how strongly missingness depends on the driver
        seed : int, optional
            Random seed for reproducibility.
    

    Returns:
        df_mar : pd.DataFrame
            Copy of df with MAR missingness.
        info : list of dict
            Info per target about its driver and per-level missingness.
    """
    rng = np.random.default_rng(seed)
    df = df.copy()
    cols = list(df.columns)
    targets = rng.choice(cols, size=min(n_incomplete, len(cols)), replace=False)
    info = []

    for target in targets:
        driver = rng.choice([c for c in cols if c != target])
        levels = df[driver].dropna().unique()
        base_probs = rng.uniform(0, max_frac, size=len(levels))

        # Amplify differences (centered, then stretched by 'strength')
        mean = base_probs.mean()
        probs = mean + (base_probs - mean) * strength
        probs = np.clip(probs, 0, 1)

        # Rescale to maintain average ≈ max_frac
        avg = probs.mean()
        if avg > 0:
            probs = probs * (max_frac / avg)
        probs = np.clip(probs, 0, 1)

        is_missing = np.zeros(len(df), dtype=bool)
        for lev, p in zip(levels, probs):
            mask = (df[driver] == lev).to_numpy()
            draws = rng.random(mask.sum())
            is_missing[mask] = draws < p

        df.loc[is_missing, target] = np.nan
        info.append({
            "target": target,
            "driver": driver,
            "per_level_probs": dict(zip(map(str, levels), np.round(probs, 3))),
            "achieved_missing_frac": np.round(is_missing.mean(), 3)
        })
    return df, info

###############################################################################################

def compute_AUROC(freq_adj, true_adj):
    """
    Compute AUROC between estimated edge frequencies (scores)
    and true adjacency (binary ground truth).

    Parameters:
        freq_adj : np.ndarray or pd.DataFrame
            Matrix of estimated edge probabilities or frequencies.
        true_adj : np.ndarray or pd.DataFrame
            Binary true adjacency matrix (e.g., CPDAG with bidirectional undirected edges).

    Returns:
        auroc : float
            Area Under ROC curve (AUROC).
    """
    
    freq_adj = np.asarray(freq_adj)
    true_adj = np.asarray(true_adj)
    assert freq_adj.shape == true_adj.shape
    n = freq_adj.shape[0]
    mask = ~np.eye(n, dtype=bool)

    scores = freq_adj[mask].ravel()
    labels = true_adj[mask].ravel()

    # Need both classes
    if len(np.unique(labels)) < 2:
        return np.nan

    # Sort by score descending
    order = np.argsort(-scores)
    labels = labels[order]

    # Compute cumulative counts of positives and negatives
    tp = np.cumsum(labels)
    fp = np.cumsum(1 - labels)
    tp_rate = tp / tp[-1]
    fp_rate = fp / fp[-1]

    # Integrate TPR vs FPR (trapezoidal rule)
    auroc = np.trapz(tp_rate, fp_rate)
    return auroc


###############################################################################################

def compute_shd_cpdag(A, B):
    """
    Compute the Structural Hamming Distance (SHD) between two CPDAGs represented 
    as adjacency matrices with:
        1 = directed edge i -> j
       -1 = undirected edge i -- j (with symmetric -1s)
        0 = no edge

    SHD counts the number of edge additions, deletions, or orientation changes required 
    to convert one DAG into another.

    Parameters:
        A (np.ndarray): Adjacency matrix of the first CDPAG
        B (np.ndarray): Adjacency matrix of the second CDPAG

    Returns:
       SHD (int): The Structural Hamming Distance 
    """
    n = A.shape[0]
    shd = 0

    for i in range(n):
        for j in range(i + 1, n):  
            a_ij, a_ji = A[i, j], A[j, i]
            b_ij, b_ji = B[i, j], B[j, i]

            # Determine edge type in A
            if a_ij == 1 and a_ji == 0:
                type_a = 'i->j'
            elif a_ij == 0 and a_ji == 1:
                type_a = 'j->i'
            elif a_ij == -1 and a_ji == -1:
                type_a = 'i-j'
            else:
                type_a = 'none'

            # Determine edge type in B
            if b_ij == 1 and b_ji == 0:
                type_b = 'i->j'
            elif b_ij == 0 and b_ji == 1:
                type_b = 'j->i'
            elif b_ij == -1 and b_ji == -1:
                type_b = 'i-j'
            else:
                type_b = 'none'

            # Compare types
            if type_a != type_b:
                shd += 1

    return shd

###############################################################################################

def evaluate_cpdag(pred, true):
    """
    Evaluate predicted CPDAG against ground truth.

    Returns: TP, FP, FN, Precision, Recall, F1
    """
    n = pred.shape[0]
    TP = FP = FN = 0

    for i in range(n):
        for j in range(i + 1, n):  # only upper triangle
            # Get edge types
            p_ij, p_ji = pred[i, j], pred[j, i]
            t_ij, t_ji = true[i, j], true[j, i]

            # Determine predicted edge type
            if p_ij == 1 and p_ji == 0:
                pred_type = 'i->j'
            elif p_ij == 0 and p_ji == 1:
                pred_type = 'j->i'
            elif p_ij == -1 and p_ji == -1:
                pred_type = 'i-j'
            else:
                pred_type = 'none'

            # Determine true edge type
            if t_ij == 1 and t_ji == 0:
                true_type = 'i->j'
            elif t_ij == 0 and t_ji == 1:
                true_type = 'j->i'
            elif t_ij == -1 and t_ji == -1:
                true_type = 'i-j'
            else:
                true_type = 'none'

            # Evaluation logic
            if pred_type == true_type and pred_type != 'none':
                TP += 1
            elif pred_type != 'none' and true_type == 'none':
                FP += 1
            elif pred_type == 'none' and true_type != 'none':
                FN += 1
            elif pred_type != 'none' and true_type != 'none':
                FP += 1
                FN += 1  # Mismatch in type

    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    recall    = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        'TP': TP,
        'FP': FP,
        'FN': FN,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }


###############################################################################################
################################## DYNAMIC BAYESIAN NETWORKS ##################################
###############################################################################################

def generate_dynamic_bn(num_vars, num_timesteps, intra_edge_prob=0.3, inter_edge_prob=0.2, max_outcomes=2, seed=None):
    """
    Generates a dynamic Bayesian network (2TBN unrolled over multiple time steps).
    """
    if seed is not None:
        np.random.seed(seed)
    
    # 1. Generate intra-slice DAG for t=0
    intra_adj, _ = generate_random_dag(num_vars, edge_prob=intra_edge_prob, seed=seed)
    
    # 2. Generate inter-slice DAG from t to t+1
    inter_adj = np.zeros((num_vars, num_vars), dtype=int)
    for i in range(num_vars):
        for j in range(num_vars):
            if np.random.rand() < inter_edge_prob:
                inter_adj[i][j] = 1  # i_t --> j_{t+1}
    
    # 3. Generate CPDs using your existing method
    # Sample data forward in time, keeping track of parent values from t-1
    data = simulate_dbn_data(intra_adj, inter_adj, num_timesteps, max_outcomes, seed)
    
    return intra_adj, inter_adj, data

###############################################################################################

def simulate_dbn_data(intra_adj, inter_adj, num_timesteps=10, n_samples=1000, max_outcomes=2, seed=None):
        
    """
    Simulate discrete data from a Dynamic Bayesian Network (DBN).

    This function generates i.i.d. sample trajectories from a first-order
    Dynamic Bayesian Network defined by:
      • an intra-slice adjacency matrix (dependencies within a time slice)
      • an inter-slice adjacency matrix (dependencies across consecutive time slices)

    Each variable is discrete with a randomly assigned number of outcomes.
    Conditional Probability Distributions (CPDs) are sampled from Dirichlet
    distributions and remain fixed across all samples and time steps.

    The DBN follows a time-homogeneous, first-order Markov assumption:
        P(X_t | X_{t-1}, X_t) depends only on intra-slice parents at time t
        and inter-slice parents from time t−1.

    Parameters:
        intra_adj (np.ndarray): Binary (n × n) adjacency matrix specifying
            intra-slice directed edges. An entry intra_adj[i, j] = 1 indicates
            a directed edge i_t → j_t.
        inter_adj (np.ndarray): Binary (n × n) adjacency matrix specifying
            inter-slice directed edges. An entry inter_adj[i, j] = 1 indicates
            a directed edge i_{t−1} → j_t.
        num_timesteps (int, optional): Number of time steps per trajectory.
            Defaults to 10.
        n_samples (int, optional): Number of independent sample trajectories
            to generate. Defaults to 1000.
        max_outcomes (int, optional): Maximum number of discrete outcomes per
            variable. Each variable is assigned a random cardinality in
            {2, ..., max_outcomes}. Defaults to 2.
        seed (int or None, optional): Random seed for reproducibility.
            If None, the random number generator is not seeded.

    Returns:
        data (np.ndarray): Integer-valued array of shape
            (n_samples, num_timesteps, n_vars) containing the simulated data.
            Each entry represents the sampled state of a variable at a given
            time step.
        outcomes_per_var (np.ndarray): Array of length n_vars specifying the
            number of discrete outcomes for each variable.
    """
        
    if seed is not None:
        np.random.seed(seed)

    num_vars = intra_adj.shape[0]
    data = np.zeros((n_samples, num_timesteps, num_vars), dtype=int)

    # Random outcomes for each variable
    outcomes_per_var = np.random.randint(2, max_outcomes + 1, size=num_vars)

    alpha_strength = 2  # Dirichlet concentration for more deterministic distributions

    # === Build CPDs ===

    cpds_t0 = {}          # CPDs for t=0 (initial distribution)
    cpds_transition = {}  # CPDs for t > 0

    for var in range(num_vars):
        intra_parents = list(np.where(intra_adj[:, var] == 1)[0])
        inter_parents = list(np.where(inter_adj[:, var] == 1)[0])

        # === t = 0 CPD ===
        parents_0 = intra_parents
        parent_outcomes_0 = [outcomes_per_var[p] for p in parents_0]
        num_outcomes = outcomes_per_var[var]

        if not parents_0:
            probs = np.random.dirichlet(alpha_strength * np.ones(num_outcomes))
        else:
            num_configs = np.prod(parent_outcomes_0)
            probs = np.array([
                np.random.dirichlet(alpha_strength * np.eye(1, num_outcomes, k=np.random.randint(num_outcomes))[0] + 1)
                for _ in range(num_configs)
            ])
        cpds_t0[var] = (parents_0, parent_outcomes_0, probs)

        # === t > 0 CPD ===
        parents_t = intra_parents + [p for p in inter_parents]
        parent_outcomes_t = [outcomes_per_var[p] for p in parents_t]
        if not parents_t:
            probs_t = np.random.dirichlet(alpha_strength * np.ones(num_outcomes))
        else:
            num_configs_t = np.prod(parent_outcomes_t)
            probs_t = np.array([
                np.random.dirichlet(alpha_strength * np.eye(1, num_outcomes, k=np.random.randint(num_outcomes))[0] + 1)
                for _ in range(num_configs_t)
            ])
        cpds_transition[var] = (parents_t, parent_outcomes_t, probs_t)

    # === Sampling ===

    for sample_idx in range(n_samples):
        for t in range(num_timesteps):
            for var in range(num_vars):
                # Get CPD
                if t == 0:
                    parents, parent_outcomes, probs = cpds_t0[var]
                    if not parents:
                        data[sample_idx, t, var] = np.random.choice(len(probs), p=probs)
                    else:
                        parent_vals = data[sample_idx, t, parents]
                        index = 0
                        for val, base in zip(parent_vals, parent_outcomes):
                            index = index * base + val
                        data[sample_idx, t, var] = np.random.choice(len(probs[index]), p=probs[index])
                else:
                    intra_parents = list(np.where(intra_adj[:, var] == 1)[0])
                    inter_parents = list(np.where(inter_adj[:, var] == 1)[0])
                    parents, parent_outcomes, probs = cpds_transition[var]

                    parent_vals = []
                    for p in intra_parents:
                        parent_vals.append(data[sample_idx, t, p])
                    for p in inter_parents:
                        parent_vals.append(data[sample_idx, t - 1, p])

                    if not parent_vals:
                        data[sample_idx, t, var] = np.random.choice(len(probs), p=probs)
                    else:
                        index = 0
                        for val, base in zip(parent_vals, parent_outcomes):
                            index = index * base + val
                        data[sample_idx, t, var] = np.random.choice(len(probs[index]), p=probs[index])

    return data, outcomes_per_var

###############################################################################################


def flatten_dbn_data(data):
    """
    Flatten DBN time-series data into a tabular (wide) format.

    This function converts a 3D array of DBN samples with shape
    (n_samples, n_timesteps, n_vars) into a pandas DataFrame with one row per
    sample trajectory. Each column corresponds to a specific variable at a
    specific time step.

    Column names follow the convention:
        X{v}_t{t}
    where v is the variable index and t is the time step.

    Parameters:
        data (np.ndarray): Integer-valued array of shape
            (n_samples, n_timesteps, n_vars) containing DBN samples.

    Returns:
        df (pd.DataFrame): DataFrame with n_samples rows and
            (n_timesteps × n_vars) columns, suitable for downstream
            tabular analysis or structure learning.
    """
    n_samples, n_timesteps, n_vars = data.shape
    records = []

    for i in range(n_samples):
        record = {}
        for t in range(n_timesteps):
            for v in range(n_vars):
                record[f"X{v}_t{t}"] = data[i, t, v]
        records.append(record)

    return pd.DataFrame(records)


###############################################################################################


def generate_inter_adj(n, edge_prob=0.3, allow_self_loops=True, seed=None):
        
    """
        Generate a random inter-slice adjacency matrix.

        This function samples a binary adjacency matrix representing directed edges
        from variables at one time step to variables at a subsequent time step.
        Rows and columns correspond to the same set of variables at different
        time indices, so self-loops (i -> i) are meaningful and can be allowed.

        An entry adj_matrix[i, j] = 1 indicates a directed edge from variable i
        at time t to variable j at time t+1. An entry of 0 indicates no edge.

        Parameters:
            n (int): Number of variables (nodes) per time slice.
            edge_prob (float, optional): Probability of sampling an edge for each
                ordered pair (i, j). Defaults to 0.3.
            allow_self_loops (bool, optional): Whether to allow edges from a variable
                to itself across time steps (i_t -> i_{t+1}). Defaults to True.
            seed (int or None, optional): Random seed for reproducibility.
                If None, the random number generator is not seeded.

        Returns:
            adj_matrix (np.ndarray): Binary (n × n) adjacency matrix representing
                inter-slice directed edges.
        """

    if seed is not None:
        np.random.seed(seed)

    adj_matrix = np.zeros((n, n), dtype=int)
    for i in range(n):
        for j in range(n):
            if not allow_self_loops and i == j:
                continue
            if np.random.rand() < edge_prob:
                adj_matrix[i][j] = 1
    return adj_matrix

###############################################################################################

def evaluate_imputation(imputed_df, original_df, ground_truth_df):

    """
    Evaluates the accuracy of imputed values by comparing them to the ground truth.

    Only evaluates cells that were originally missing in `original_df`.

    Parameters:
        imputed_df (pd.DataFrame): DataFrame with imputed values.
        original_df (pd.DataFrame): Original DataFrame containing NaNs.
        ground_truth_df (pd.DataFrame): Ground truth DataFrame with true values for all cells.

    Returns:
        float: Accuracy of imputed values on the originally missing entries,
               defined as (correct imputations / total missing).
    """

    mask_missing = original_df.isna()
    total_missing = mask_missing.sum().sum()

    correct = ((imputed_df == ground_truth_df) & mask_missing).sum().sum()

    accuracy = correct / total_missing if total_missing > 0 else 0.0
    #print(f"Imputation accuracy on missing values: {accuracy:.4f}")
    return accuracy