import torch


def precision_recall_f1(predicted: torch.Tensor, truth: torch.Tensor) -> dict:
    """
    Returns {"precision", "recall", "f1"} for frame-by-frame speech decisions, as Python floats.
    """
    hits = (predicted & truth).sum()
    if predicted.sum() > 0:
        precision = hits / predicted.sum()
    else:
        precision = 0.0
        
    recall = hits / truth.sum() if truth.sum() > 0 else 0.0
    f1 = 2*precision*recall/(precision + recall) if (precision + recall) > 0 else 0.0
    return {"precision": float(precision), "recall": float(recall), "f1": float(f1)}
