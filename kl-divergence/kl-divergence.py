import numpy as np

def kl_divergence(p: list, q: list, eps: float = 1e-12) -> float:
    """
    Returns the divergence as a float.
    """
    # Write code here
    eps = 1e-12
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    mask = np.where(p > 0.0)[0]
    q2 = np.where(q < eps, eps, q)
    kld = np.sum(p[mask] * np.log(p[mask] / q2[mask]))
    return float(kld)