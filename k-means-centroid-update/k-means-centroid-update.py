import numpy as np

def k_means_centroid_update(points: list, assignments: list, k: int) -> list:
    """
    Returns one updated centroid for each cluster.
    """
    # Write code here
    points = np.asarray(points, dtype=float)
    assignments = np.asarray(assignments, dtype=int)
    nPts, dim = points.shape
    centroid = np.zeros((k, dim))

    for i in range(k):
        mask = (assignments == i)
        centroid[i,] = np.sum(points[mask,], axis=0) / np.sum(mask)
    return centroid