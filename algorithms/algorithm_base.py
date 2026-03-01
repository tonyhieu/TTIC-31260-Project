from abc import ABC, abstractmethod
import numpy as np

class AlgorithmBase(ABC):
    @abstractmethod
    def solve(self, A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Find Nash equilibrium strategies. Returns (row_strategy, col_strategy) as probability distributions."""
        pass
    
    @property
    @abstractmethod
    def name(self) -> str:
        pass
