import numpy as np
from typing import Tuple, List, Dict

def create_class_mapping(labels: List[str]) -> Tuple[Dict[str, int], Dict[int, str], int]:
    """
    Create mapping between class names and integer indices.

    Args:
        labels: List of all class names (strings)

    Returns:
        class_to_idx: Dictionary mapping class name → integer (e.g., {'cat': 0, 'dog': 1})
        idx_to_class: Dictionary mapping integer → class name (e.g., {0: 'cat', 1: 'dog'})
        num_classes: Total number of unique classes
    """
    unique_classes = sorted(set(labels))
    class_to_idx = {cls: idx for idx, cls in enumerate(unique_classes)}
    idx_to_class = {idx: cls for cls, idx in class_to_idx.items()}
    num_classes = len(unique_classes)

    print("\nClass mapping:")
    for cls, idx in idx_to_class.items():
        print(f"    {idx} -> {cls}")
    print(f"\n Total classes: {num_classes}")

    return class_to_idx, idx_to_class, num_classes

def encode_labels(labels: List[str], class_to_idx: Dict[str, int]) -> np.ndarray:
    """
    Convert string labels to integer indices.

    Args:
        labels: List of class names (strings)
        class_to_idx: Mapping from class name to integer

    Returns:
        numpy array of integer labels
    """

    return np.array([class_to_idx[label] for label in labels])
