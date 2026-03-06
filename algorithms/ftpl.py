import numpy as np
from .algorithm_base import AlgorithmBase

class FTPL(AlgorithmBase):
    def __init__(self, num_iterations=1000, perturbation_scale=None):
        self.num_iterations = num_iterations
        self.perturbation_scale = perturbation_scale
    
    @property
    def name(self):
        return f"FTPL({self.num_iterations})"
    
    def solve(self, A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        m, n = A.shape
        T = self.num_iterations
        eta = self.perturbation_scale if self.perturbation_scale else np.sqrt(T)
        
        # Normalize payoffs
        A_norm = A / (abs(A).max() + 1e-10)
        B_norm = B / (abs(B).max() + 1e-10)
        
        # Cumulative payoffs
        row_cum = np.zeros(m)
        col_cum = np.zeros(n)
        
        # Track strategies
        x_sum = np.zeros(m)
        y_sum = np.zeros(n)
        
        for t in range(T):
            # Add perturbation to cumulative payoffs and play best response
            row_perturbed = row_cum + np.random.exponential(eta, m)
            col_perturbed = col_cum + np.random.exponential(eta, n)
            
            # Play best response to perturbed cumulative payoffs
            i = np.argmax(row_perturbed)
            j = np.argmax(col_perturbed)
            
            x = np.zeros(m); x[i] = 1.0
            y = np.zeros(n); y[j] = 1.0
            
            x_sum += x
            y_sum += y
            
            # Update cumulative payoffs
            row_cum += A_norm @ y
            col_cum += B_norm.T @ x
        
        return x_sum / T, y_sum / T
