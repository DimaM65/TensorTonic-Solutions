import numpy as np


def _transpose(A: np.ndarray) -> np.ndarray:
    rows, cols = A.shape
    B = np.zeros([cols, rows], dtype=A.dtype)

    for i in range(rows):
        for j in range(cols):
            B[j, i] = A[i, j]

    return B

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def train_logistic_regression(
    X: np.ndarray,
    y: np.ndarray,
    lr: float = 0.1,
    steps: int = 1000
    ) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """
    # Write code here
    m, n = X.shape

    y = y.reshape(m, 1)
    # rng = np.random.default_rng(seed=42)
    # w = rng.random([n, 1])
    w = np.zeros((n, 1))
    b = 0.0

    for _ in range(steps):
        z = X @ w + b

        p = _sigmoid(z)

        L = - 1/m * np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))
        dLdw = 1/m * _transpose(X) @ (p - y)
        dLdb = 1/m * np.sum(p - y)

        w = w - lr * dLdw
        b = b - lr * dLdb
    return (w.flatten(), float(b))