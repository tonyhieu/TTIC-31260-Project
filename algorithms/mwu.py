import numpy as np
from .algorithm_base import AlgorithmBase

class MWU(AlgorithmBase):
    def __init__(self, num_iterations=1000, learning_rate=None):
        self.num_iterations = num_iterations
        self.learning_rate = learning_rate  # If None, use 1/sqrt(T)
    
    @property
    def name(self):
        return f"MWU({self.num_iterations})"
    
    def solve(self, A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        m, n = A.shape
        T = self.num_iterations
        eta = self.learning_rate if self.learning_rate else 1.0 / np.sqrt(T)
        
        # Normalize payoffs to [-1, 1]
        A_norm = A / (abs(A).max() + 1e-10)
        B_norm = B / (abs(B).max() + 1e-10)
        
        # Initialize weights
        x_weights = np.ones(m)
        y_weights = np.ones(n)
        
        # Track average strategies
        x_sum = np.zeros(m)
        y_sum = np.zeros(n)
        
        for t in range(T):
            # Current mixed strategies
            x = x_weights / x_weights.sum()
            y = y_weights / y_weights.sum()
            
            x_sum += x
            y_sum += y
            
            # Compute payoffs for each pure strategy
            row_payoffs = A_norm @ y        # payoff for each row strategy against y
            col_payoffs = B_norm.T @ x      # payoff for each col strategy against x
            
            # Update weights multiplicatively
            x_weights *= np.exp(eta * row_payoffs)
            y_weights *= np.exp(eta * col_payoffs)
        
        # Return time-averaged strategies
        x_avg = x_sum / T
        y_avg = y_sum / T
        return x_avg, y_avg
    
    def update_weights(self, weights: np.ndarray, payoffs: np.ndarray, eta: float) -> np.ndarray:
        """Update weights using multiplicative update rule. Used in tests."""
        new_weights = weights * np.exp(eta * payoffs)
        return new_weights / new_weights.sum()
