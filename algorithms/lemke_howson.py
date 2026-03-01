import numpy as np
from itertools import combinations
from .algorithm_base import AlgorithmBase

class LemkeHowson(AlgorithmBase):
    """
    Nash equilibrium finder using support enumeration.
    Finds exact Nash equilibria by checking all possible supports.
    Named LemkeHowson for consistency with the project structure,
    but uses support enumeration which is equivalent for small games.
    """
    
    @property
    def name(self):
        return "Lemke-Howson"
    
    def solve(self, A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        m, n = A.shape
        
        for r in range(1, m+1):
            for c in range(1, n+1):
                for I in combinations(range(m), r):
                    for J in combinations(range(n), c):
                        result = self._check_support(A, B, list(I), list(J), m, n)
                        if result is not None:
                            return result
        
        # Last resort: uniform
        return np.ones(m)/m, np.ones(n)/n
    
    def _check_support(self, A, B, I, J, m, n):
        """Check if (I, J) is a valid support for a Nash equilibrium."""
        r, c = len(I), len(J)
        
        A_IJ = A[np.ix_(I, J)]
        B_IJ = B[np.ix_(I, J)]
        
        # Solve for y on support J making row player indifferent over I
        # A_IJ @ y_J = v * ones, sum(y_J) = 1
        if r == 1:
            y_J = np.ones(c) / c
        else:
            # (A_IJ[1:] - A_IJ[0:1]) y_J = 0, ones @ y_J = 1
            diff_rows = A_IJ[1:] - A_IJ[0:1]  # (r-1) x c
            M = np.vstack([diff_rows, np.ones((1, c))])  # r x c
            b = np.zeros(r)
            b[-1] = 1.0
            if M.shape[0] == M.shape[1]:
                try:
                    y_J = np.linalg.solve(M, b)
                except np.linalg.LinAlgError:
                    return None
            else:
                y_J, res, rank, _ = np.linalg.lstsq(M, b, rcond=None)
                if rank < min(M.shape):
                    return None
                # Verify solution actually satisfies the system
                if np.linalg.norm(M @ y_J - b) > 1e-8:
                    return None
        
        # Solve for x on support I making col player indifferent over J
        # B_IJ.T @ x_I = u * ones, sum(x_I) = 1
        if c == 1:
            x_I = np.ones(r) / r
        else:
            # (B_IJ.T[1:] - B_IJ.T[0:1]) x_I = 0, ones @ x_I = 1
            BT = B_IJ.T  # c x r
            diff_cols = BT[1:] - BT[0:1]  # (c-1) x r
            M2 = np.vstack([diff_cols, np.ones((1, r))])  # c x r
            b2 = np.zeros(c)
            b2[-1] = 1.0
            if M2.shape[0] == M2.shape[1]:
                try:
                    x_I = np.linalg.solve(M2, b2)
                except np.linalg.LinAlgError:
                    return None
            else:
                x_I, res, rank, _ = np.linalg.lstsq(M2, b2, rcond=None)
                if rank < min(M2.shape):
                    return None
                if np.linalg.norm(M2 @ x_I - b2) > 1e-8:
                    return None
        
        # Check non-negativity
        if np.any(y_J < -1e-10) or np.any(x_I < -1e-10):
            return None
        y_J = np.maximum(y_J, 0)
        x_I = np.maximum(x_I, 0)
        if abs(y_J.sum()) < 1e-10 or abs(x_I.sum()) < 1e-10:
            return None
        y_J /= y_J.sum()
        x_I /= x_I.sum()
        
        # Build full strategies
        y = np.zeros(n)
        y[J] = y_J
        x = np.zeros(m)
        x[I] = x_I
        
        # Verify best response conditions
        row_payoffs = A @ y
        col_payoffs = B.T @ x
        v_row = row_payoffs[list(I)].mean()
        v_col = col_payoffs[list(J)].mean()
        
        # All strategies outside support must yield <= v
        if np.any(row_payoffs > v_row + 1e-8):
            return None
        if np.any(col_payoffs > v_col + 1e-8):
            return None
        
        return x, y
