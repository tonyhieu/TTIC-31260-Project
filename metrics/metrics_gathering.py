import time
import numpy as np
from typing import Callable

def measure_runtime(algorithm, A: np.ndarray, B: np.ndarray) -> tuple[tuple, float]:
    """Measure wall-clock runtime of an algorithm."""
    start = time.perf_counter()
    result = algorithm.solve(A, B)
    elapsed = time.perf_counter() - start
    return result, elapsed

def compute_exploitability(A: np.ndarray, B: np.ndarray, x: np.ndarray, y: np.ndarray) -> float:
    """
    Compute exploitability (Nash gap) of a strategy profile (x, y).
    Exploitability = max_i A[i,:] @ y - x @ A @ y + max_j x @ B[:,j] - x @ B @ y
    A lower value means closer to Nash equilibrium.
    """
    row_payoff = x @ A @ y
    col_payoff = x @ B @ y
    best_row = np.max(A @ y)
    best_col = np.max(B.T @ x)
    return (best_row - row_payoff) + (best_col - col_payoff)

def compute_payoff_difference(A: np.ndarray, B: np.ndarray,
                               x_approx: np.ndarray, y_approx: np.ndarray,
                               x_ne: np.ndarray, y_ne: np.ndarray) -> tuple[float, float]:
    """
    Compute difference in payoff between approximate strategy and Nash equilibrium.
    Returns (row_diff, col_diff).
    """
    row_ne_payoff = x_ne @ A @ y_ne
    col_ne_payoff = x_ne @ B @ y_ne
    row_approx_payoff = x_approx @ A @ y_approx
    col_approx_payoff = x_approx @ B @ y_approx
    return abs(row_approx_payoff - row_ne_payoff), abs(col_approx_payoff - col_ne_payoff)

def run_convergence_experiment(algorithm, A: np.ndarray, B: np.ndarray,
                                iteration_checkpoints: list[int]) -> list[float]:
    """
    Measure exploitability at various iteration checkpoints during algorithm execution.
    Returns list of exploitability values at each checkpoint.
    Only works for algorithms with num_iterations parameter.
    """
    exploitabilities = []
    for T in iteration_checkpoints:
        alg_copy = algorithm.__class__(num_iterations=T)
        x, y = alg_copy.solve(A, B)
        exp = compute_exploitability(A, B, x, y)
        exploitabilities.append(exp)
    return exploitabilities
