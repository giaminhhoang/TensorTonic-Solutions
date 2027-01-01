import numpy as np

def apply_homogeneous_transform(T: list, points: list) -> np.ndarray:
    """
    Returns transformed points with shape (3,) or (N, 3).
    """
    # Write code here
    T = np.asarray(T, dtype=float)
    points = np.asarray(points, dtype=float)

    if points.ndim == 1:
        points = points.reshape(1,3)

    points_h = np.hstack((points, np.ones((points.shape[0], 1))))

    out = (T @ points_h.T).T
    return out[:, 0:3] if out.shape[0] > 1 else out[0, 0:3]