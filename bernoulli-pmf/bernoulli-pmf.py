import numpy as np

def bernoulli_pmf_and_moments(x: list, p: float) -> dict:
    """
    Returns a dictionary with pmf, mean, and variance.
    """
    # Write code here
    x = np.asarray(x, dtype=float)
    pmf = np.zeros(len(x))
    for i in range(len(x)):
        if x[i] == 1.0:
            pmf[i] = p
        else:
            pmf[i] = 1 - p
    mean = p
    var = p*(1-p)
    return {"pmf": pmf, "mean": mean, "variance": var}