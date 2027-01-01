import numpy as np

def entropy_node(y: list[int]) -> float:
    """
    Returns the Shannon entropy as a Python float.
    """
    # Write code here
    y = np.asarray(y)
    value, counts = np.unique_counts(y)

    p = counts / len(y)

    return -np.sum(p * np.log2(p))