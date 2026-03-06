import numpy as np
from .algorithm_base import AlgorithmBase


class RMW(AlgorithmBase):
    """
    Randomized Moving Weights (RMW) algorithm for finding approximate Nash equilibria.

    At each round both players independently sample a pure action according to their
    current weight distribution, observe the full payoff vector against the opponent's
    sampled pure action, and update weights multiplicatively (Hedge / Randomized
    Weighted Majority rule).  Time-averaged pure-action frequencies converge to a
    Nash equilibrium at rate O(1/sqrt(T)).
    """

    def __init__(self, num_iterations: int = 1000, learning_rate: float = None):
        self.num_iterations = num_iterations
        self.learning_rate = learning_rate

    @property
    def name(self) -> str:
        return f"RMW({self.num_iterations})"

    def solve(self, A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        m, n = A.shape
        T = self.num_iterations
        eta = self.learning_rate if self.learning_rate else 1.0 / np.sqrt(T)

        # Normalize payoffs to [-1, 1] for numerical stability
        A_norm = A / (np.abs(A).max() + 1e-10)
        B_norm = B / (np.abs(B).max() + 1e-10)

        # Multiplicative weights for each player
        row_weights = np.ones(m)
        col_weights = np.ones(n)

        # Accumulate pure-action counts for time averaging
        row_counts = np.zeros(m)
        col_counts = np.zeros(n)

        for _ in range(T):
            # Sample pure actions proportional to current weights
            row_probs = row_weights / row_weights.sum()
            col_probs = col_weights / col_weights.sum()
            i = np.random.choice(m, p=row_probs)
            j = np.random.choice(n, p=col_probs)

            row_counts[i] += 1
            col_counts[j] += 1

            # Full payoff vectors against the opponent's sampled pure action
            row_payoffs = A_norm[:, j]   # row player's payoff vs col's pure action j
            col_payoffs = B_norm[i, :]   # col player's payoff vs row's pure action i

            # Multiplicative weight update (Hedge rule)
            row_weights *= np.exp(eta * row_payoffs)
            col_weights *= np.exp(eta * col_payoffs)

        # Time-averaged pure-action frequencies are the approximate NE strategies
        x_avg = row_counts / T
        y_avg = col_counts / T
        return x_avg, y_avg
