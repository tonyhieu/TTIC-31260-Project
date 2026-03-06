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

        Variable encoding (global indices 0..2N-1, N = m+n):
          0..m-1      : x  (row player, primal)
          m..N-1      : y  (col player, primal)
          N..N+m-1    : s  (row slack: s = 1 - A*y)
          N+m..2N-1   : t  (col slack: t = 1 - B^T*x)
        Complementary pairs: (k, k+N) for k in 0..N-1.

        The tableau has N rows and N columns.  Columns are indexed by a
        dictionary nonbasis_col: {variable → column_index} that is updated
        as variables swap between basic and non-basic status.
        """
        m, n = A.shape
        N = m + n

        # Initial tableau: T[i,j] = coefficient of non-basic variable (column j)
        # in the equation for basic variable i.
        # Initially non-basic = primals (0..N-1), basic = slacks (N..2N-1).
        # s_i = 1 - sum_j A[i,j]*y_j   =>  row i (i<m), cols m..N-1
        # t_j = 1 - sum_i B[i,j]*x_i   =>  row m+j,  cols 0..m-1
        T = np.zeros((N, N))
        T[:m, m:] = A
        T[m:, :m] = B.T
        rhs = np.ones(N)

        # basis[i]  = global variable index occupying row i
        basis = list(range(N, 2 * N))
        # nonbasis_col: variable -> column index in T  (initially primals)
        nonbasis_col = {v: v for v in range(N)}

        entering = init_k

        for _ in range(20 * N * N + 200):
            col = nonbasis_col[entering]

            # ---- Ratio test (Bland's rule for tie-breaking) ----
            min_ratio = np.inf
            leaving_row = -1
            for i in range(N):
                if T[i, col] > 1e-9:
                    ratio = rhs[i] / T[i, col]
                    if ratio < min_ratio - 1e-10:
                        min_ratio = ratio
                        leaving_row = i
                    elif abs(ratio - min_ratio) < 1e-10:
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

            # ---- Update tracking structures ----
            # Column `col` now represents `leaving_var` as a non-basic variable
            basis[leaving_row] = entering
            nonbasis_col[leaving_var] = col
            del nonbasis_col[entering]

            # Next variable to enter = complement of the variable that just left
            next_entering = leaving_var + N if leaving_var < N else leaving_var - N

            # Termination: next_entering is already basic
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
