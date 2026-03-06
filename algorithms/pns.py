import numpy as np
from itertools import combinations
from .algorithm_base import AlgorithmBase


class PorterNudelmanShoham(AlgorithmBase):
    """
    Porter-Nudelman-Shoham (PNS) algorithm for finding a Nash equilibrium.

    Searches the space of support profiles using a backtracking procedure that:
    1. Orders support-size pairs (x1, x2) in increasing order of |x1-x2| first,
       then x1+x2 (favouring small, balanced supports which are more likely to
       yield a NE in practice).
    2. After fixing S1, prunes col actions that are conditionally dominated given
       S1 (fully vectorised with numpy broadcasting).
    3. For each candidate (S1, S2) solves the linear feasibility program to check
       for a NE with that support profile.

    Reference: Porter, Nudelman & Shoham, "Simple Search Methods for Finding a
    Nash Equilibrium", AAAI 2004.

    Parameters
    ----------
    max_support_size : int or None
        Maximum support size to search. If None, all support sizes up to the
        number of actions are checked (exact but potentially very slow for large
        games). Setting a small value (e.g. 4) keeps runtimes tractable when the
        game is known to have a small-support NE.
    """

    def __init__(self, max_support_size: int = None):
        self.max_support_size = max_support_size

    @property
    def name(self) -> str:
        return "PNS"

    def solve(self, A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        m, n = A.shape
        max_s = self.max_support_size

        x1_range = range(1, (min(m, max_s) if max_s else m) + 1)
        x2_range = range(1, (min(n, max_s) if max_s else n) + 1)
        size_pairs = sorted(
            [(x1, x2) for x1 in x1_range for x2 in x2_range],
            key=lambda p: (abs(p[0] - p[1]), p[0] + p[1]),
        )

        for x1, x2 in size_pairs:
            for S1 in combinations(range(m), x1):
                S1 = list(S1)

                # ----------------------------------------------------------
                # Vectorised: find col actions NOT dominated given S1.
                # B_S1[k, j] = payoff to col player from col j when row k ∈ S1.
                # dom_col[j', j] = True iff col j' strictly dominates col j
                #   over every row in S1, i.e. B_S1[:, j'] > B_S1[:, j] ∀k.
                # ----------------------------------------------------------
                B_S1 = B[S1, :]                               # (x1, n)
                dom_col = np.all(
                    B_S1[:, :, np.newaxis] > B_S1[:, np.newaxis, :],
                    axis=0,
                )                                             # (n, n)
                np.fill_diagonal(dom_col, False)
                A2_prime = np.where(~np.any(dom_col, axis=0))[0]  # col indices

                if len(A2_prime) == 0 or len(A2_prime) < x2:
                    continue

                # ----------------------------------------------------------
                # Vectorised: skip S1 if any of its actions are dominated
                # over A2_prime by any row in the full action set.
                # dom_row[i', idx] = True iff row i' strictly dominates
                #   S1[idx] over every col in A2_prime.
                # ----------------------------------------------------------
                A_S1_A2p = A[np.ix_(S1, A2_prime)]           # (x1, |A2p|)
                A_all_A2p = A[:, A2_prime]                    # (m,  |A2p|)
                dom_row = np.all(
                    A_all_A2p[:, np.newaxis, :] > A_S1_A2p[np.newaxis, :, :],
                    axis=2,
                )                                             # (m, x1)
                for idx, i in enumerate(S1):
                    dom_row[i, idx] = False
                if np.any(dom_row):
                    continue

                # ----------------------------------------------------------
                # Inner loop over S2 subsets of A2_prime.
                # Iterate over *local indices* into A2_prime so that per-S2
                # matrix slices reuse the precomputed A_all_A2p / A_S1_A2p.
                # ----------------------------------------------------------
                for S2_local in combinations(range(len(A2_prime)), x2):
                    S2_local = list(S2_local)
                    S2 = A2_prime[S2_local].tolist()          # global col indices

                    # Vectorised dominance check of S1 actions over S2
                    A_S1_S2 = A_S1_A2p[:, S2_local]          # (x1, x2)
                    A_all_S2 = A_all_A2p[:, S2_local]         # (m,  x2)
                    dom_s2 = np.all(
                        A_all_S2[:, np.newaxis, :] > A_S1_S2[np.newaxis, :, :],
                        axis=2,
                    )                                         # (m, x1)
                    for idx, i in enumerate(S1):
                        dom_s2[i, idx] = False
                    if np.any(dom_s2):
                        continue

                    result = self._check_support(A, B, S1, S2, m, n)
                    if result is not None:
                        return result

        return np.ones(m) / m, np.ones(n) / n

    # ------------------------------------------------------------------
    # Feasibility program: check whether (I, J) admits a NE
    # ------------------------------------------------------------------

    def _check_support(
        self, A: np.ndarray, B: np.ndarray,
        I: list, J: list, m: int, n: int,
    ):
        """
        Solve the linear feasibility program for support (I, J).
        Returns (x, y) if a NE with this support exists, else None.
        """
        r, c = len(I), len(J)
        A_IJ = A[np.ix_(I, J)]
        B_IJ = B[np.ix_(I, J)]

        # Find y_J: row player indifferent over I  (A_IJ @ y_J = v * 1_r)
        if r == 1:
            y_J = np.ones(c) / c          # any y works when |I|=1
        else:
            diff = A_IJ[1:] - A_IJ[0:1]                    # (r-1, c)
            M = np.vstack([diff, np.ones((1, c))])           # (r, c)
            b = np.zeros(r); b[-1] = 1.0
            y_J = self._solve_system(M, b)
            if y_J is None:
                return None

        # Find x_I: col player indifferent over J  (B_IJ.T @ x_I = u * 1_c)
        if c == 1:
            x_I = np.ones(r) / r          # any x works when |J|=1
        else:
            BT = B_IJ.T                                      # (c, r)
            diff2 = BT[1:] - BT[0:1]                        # (c-1, r)
            M2 = np.vstack([diff2, np.ones((1, r))])         # (c, r)
            b2 = np.zeros(c); b2[-1] = 1.0
            x_I = self._solve_system(M2, b2)
            if x_I is None:
                return None

        # Non-negativity and normalisation
        if np.any(y_J < -1e-10) or np.any(x_I < -1e-10):
            return None
        y_J = np.maximum(y_J, 0)
        x_I = np.maximum(x_I, 0)
        if y_J.sum() < 1e-10 or x_I.sum() < 1e-10:
            return None
        y_J /= y_J.sum()
        x_I /= x_I.sum()

        # Build full strategies
        x = np.zeros(m); x[I] = x_I
        y = np.zeros(n); y[J] = y_J

        # Verify best-response conditions
        row_payoffs = A @ y
        col_payoffs = B.T @ x
        v_row = row_payoffs[I].mean()
        v_col = col_payoffs[J].mean()
        if np.any(row_payoffs > v_row + 1e-8):
            return None
        if np.any(col_payoffs > v_col + 1e-8):
            return None

        return x, y

    def _solve_system(self, M: np.ndarray, b: np.ndarray):
        """Solve M @ z = b; return z or None if infeasible / rank-deficient."""
        if M.shape[0] == M.shape[1]:
            try:
                return np.linalg.solve(M, b)
            except np.linalg.LinAlgError:
                return None
        z, _, rank, _ = np.linalg.lstsq(M, b, rcond=None)
        if rank < min(M.shape):
            return None
        if np.linalg.norm(M @ z - b) > 1e-8:
            return None
        return z

