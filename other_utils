# Provided by Leah Dijkshoorn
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
