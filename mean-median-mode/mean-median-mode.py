from collections import Counter
import numpy as np

def mean_median_mode(x: list) -> dict:
    """
    Returns a dictionary with mean, median, and mode.
    """
    # Write code here
    c = Counter(x)
    mode = c.most_common(1)[0][0]
    for pair in c.items():
        if pair[1] == c.most_common(1)[0][1]:
            if pair[0] < mode:
                mode = pair[0]
    
    x = np.asarray(x, dtype=float)
    mean = np.mean(x)
    med = np.median(x)

    return {"mean": mean, "median": med, "mode": mode}
    