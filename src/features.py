# src/features.py
# Feature utilities.
# GloVe / vocab functions are kept as stubs since LSTM is disabled (no GloVe).
# compute_class_weights is used by all neural models.

import numpy as np
import torch
from sklearn.utils.class_weight import compute_class_weight


def compute_class_weights(label_ids):
    """
    Compute balanced class weights from a list of integer label ids.

    Returns:
        weight_tensor : torch.FloatTensor of shape (3,)  — for CrossEntropyLoss
        weight_dict   : dict {label_name: weight}        — for logging / JSON
    """
    classes = np.array([0, 1, 2])
    label_array = np.array(label_ids)

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=label_array,
    )

    weight_tensor = torch.tensor(weights, dtype=torch.float32)
    weight_dict = {
        "negative": float(weights[0]),
        "neutral":  float(weights[1]),
        "positive": float(weights[2]),
    }
    return weight_tensor, weight_dict