import time
import numpy as np
from typing import Callable
from algorithms.mwu import MWU
from algorithms.ftpl import FTPL
from algorithms.rmw import RMW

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

def compute_regret(algorithm, A: np.ndarray, B: np.ndarray) -> tuple[float, float]:
    """
    Compute total external regret for both players over T rounds of the algorithm.

    Unlike exploitability, which evaluates the time-averaged output strategies as a
    static profile, regret measures the cumulative loss of the online learning process
    versus the best *fixed* action in hindsight:

        row regret = max_i Σ_t A[i,:]·y_t  −  Σ_t x_t·A·y_t
        col regret = max_j Σ_t x_t·B[:,j]  −  Σ_t x_t·B·y_t

    Supports MWU, FTPL, and RMW. Returns (row_regret, col_regret).
    """
    m, n = A.shape
    T = algorithm.num_iterations
    A_norm = A / (np.abs(A).max() + 1e-10)
    B_norm = B / (np.abs(B).max() + 1e-10)

    # Accumulated per-round strategies and payoffs
    x_sum = np.zeros(m)   # Σ_t x_t  (needed for best col action in hindsight)
    y_sum = np.zeros(n)   # Σ_t y_t  (needed for best row action in hindsight)
    cum_row_payoff = 0.0  # Σ_t x_t · A · y_t
    cum_col_payoff = 0.0  # Σ_t x_t · B · y_t

    if isinstance(algorithm, MWU):
        eta = algorithm.learning_rate if algorithm.learning_rate else 1.0 / np.sqrt(T)
        x_w = np.ones(m)
        y_w = np.ones(n)
        for _ in range(T):
            x = x_w / x_w.sum()
            y = y_w / y_w.sum()
            x_sum += x
            y_sum += y
            cum_row_payoff += x @ A @ y
            cum_col_payoff += x @ B @ y
            x_w *= np.exp(eta * (A_norm @ y))
            y_w *= np.exp(eta * (B_norm.T @ x))

    elif isinstance(algorithm, FTPL):
        eta = algorithm.perturbation_scale if algorithm.perturbation_scale else np.sqrt(T)
        row_cum = np.zeros(m)
        col_cum = np.zeros(n)
        for _ in range(T):
            i = np.argmax(row_cum + np.random.exponential(eta, m))
            j = np.argmax(col_cum + np.random.exponential(eta, n))
            x_sum[i] += 1
            y_sum[j] += 1
            cum_row_payoff += A[i, j]
            cum_col_payoff += B[i, j]
            row_cum += A_norm[:, j]
            col_cum += B_norm[i, :]

    elif isinstance(algorithm, RMW):
        eta = algorithm.learning_rate if algorithm.learning_rate else 1.0 / np.sqrt(T)
        row_w = np.ones(m)
        col_w = np.ones(n)
        for _ in range(T):
            row_probs = row_w / row_w.sum()
            col_probs = col_w / col_w.sum()
            i = np.random.choice(m, p=row_probs)
            j = np.random.choice(n, p=col_probs)
            x_sum[i] += 1
            y_sum[j] += 1
            cum_row_payoff += A[i, j]
            cum_col_payoff += B[i, j]
            row_w *= np.exp(eta * A_norm[:, j])
            col_w *= np.exp(eta * B_norm[i, :])

    else:
        raise ValueError(f"compute_regret not supported for {type(algorithm).__name__}")

    # max_i Σ_t A[i,:]·y_t = max_i A[i,:]·y_sum  (linear in y)
    best_row = np.max(A @ y_sum)
    # max_j Σ_t x_t·B[:,j] = max_j x_sum·B[:,j]  (linear in x)
    best_col = np.max(B.T @ x_sum)

    row_regret = best_row - cum_row_payoff
    col_regret = best_col - cum_col_payoff
    return row_regret, col_regret
