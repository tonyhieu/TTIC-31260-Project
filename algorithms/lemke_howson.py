import numpy as np
from .algorithm_base import AlgorithmBase

class LemkeHowson(AlgorithmBase):
    """
    Lemke-Howson algorithm for finding a Nash equilibrium in a bimatrix game.
    Uses complementary pivoting on the linear complementarity problem (LCP)
    formulation of the Nash equilibrium conditions.
    """

    @property
    def name(self):
        return "Lemke-Howson"

    def solve(self, A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        m, n = A.shape

        # Shift payoffs to be strictly positive (required for LH)
        shift = max(-A.min(), -B.min(), 0) + 1
        A_pos = A + shift
        B_pos = B + shift

        # Try each starting label; return first valid NE found
        for k in range(m + n):
            result = self._lh_pivot(A_pos, B_pos, k)
            if result is not None:
                x, y = result
                sx, sy = x.sum(), y.sum()
                if sx > 1e-10 and sy > 1e-10:
                    return x / sx, y / sy

        return np.ones(m) / m, np.ones(n) / n

    def _lh_pivot(self, A: np.ndarray, B: np.ndarray, init_k: int):
        """
        Run one Lemke-Howson path starting from label init_k.

        Variable encoding (indices 0..2N-1, N = m+n):
          0..m-1      : x  (row player probabilities)
          m..N-1      : y  (col player probabilities)
          N..N+m-1    : s  (row slack: s = 1 - A*y)
          N+m..2N-1   : t  (col slack: t = 1 - B^T*x)
        Complementary pairs: (k, k+N) for k in 0..N-1.

        LCP constraints:
          A*y + s = 1_m   =>  s_i = 1 - sum_j A[i,j]*y_j
          B^T*x + t = 1_n =>  t_j = 1 - sum_i B[i,j]*x_i
        Initial basis: s (rows 0..m-1), t (rows m..N-1).
        """
        m, n = A.shape
        N = m + n

        # T[i,j] = coefficient of j-th non-basic variable in equation for i-th basic var
        # (equation form: basic_var = rhs[i] - T[i,:] @ non_basic)
        T = np.zeros((N, N))
        T[:m, m:] = A    # s_i depends on y: s_i = 1 - A[i,:] @ y
        T[m:, :m] = B.T  # t_j depends on x: t_j = 1 - B.T[j,:] @ x

        rhs = np.ones(N)

        # basis[i] = global variable index (0..2N-1) of i-th basic variable
        basis = list(range(N, 2 * N))  # initially: s_0,...,s_{m-1}, t_0,...,t_{n-1}

        entering = init_k  # first non-basic variable to enter (column in T)

        for _ in range(20 * N * N + 200):
            # ---- Ratio test ----
            col = entering
            min_ratio = np.inf
            leaving_row = -1
            for i in range(N):
                if T[i, col] > 1e-9:
                    ratio = rhs[i] / T[i, col]
                    if ratio < min_ratio - 1e-10:
                        min_ratio = ratio
                        leaving_row = i
                    elif abs(ratio - min_ratio) < 1e-10:
                        # Bland's rule to avoid cycling
                        if basis[i] < basis[leaving_row]:
                            leaving_row = i

            if leaving_row < 0:
                return None  # unbounded (shouldn't happen for A, B > 0)

            leaving_var = basis[leaving_row]

            # ---- Simplex pivot ----
            piv = T[leaving_row, col]
            T[leaving_row, :] /= piv
            rhs[leaving_row] /= piv
            for i in range(N):
                if i != leaving_row:
                    f = T[i, col]
                    if abs(f) > 1e-15:
                        T[i, :] -= f * T[leaving_row, :]
                        rhs[i] -= f * rhs[leaving_row]

            basis[leaving_row] = entering

            # Next variable to enter = complement of the variable that just left
            next_entering = leaving_var + N if leaving_var < N else leaving_var - N

            # Termination: next_entering is already basic => found a NE
            if next_entering in basis:
                break

            entering = next_entering

        # Extract x and y from basic variables
        x = np.zeros(m)
        y = np.zeros(n)
        for i in range(N):
            v = basis[i]
            if 0 <= v < m:
                x[v] = max(rhs[i], 0.0)
            elif m <= v < N:
                y[v - m] = max(rhs[i], 0.0)

        if x.sum() < 1e-10 or y.sum() < 1e-10:
            return None
        return x, y
