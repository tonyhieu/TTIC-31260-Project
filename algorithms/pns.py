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
    3. For each S1, all candidate S2 subsets are checked in a single batched
       operation using analytical closed-form solvers (k=1..4) or batched
       numpy.linalg.solve (k≥5), eliminating per-pair Python and LAPACK overhead.

    Reference: Porter, Nudelman & Shoham, "Simple Search Methods for Finding a
    Nash Equilibrium", AAAI 2004.

    Parameters
    ----------
    max_support_size : int or None
        Maximum support size to search. If None, all support sizes up to the
        number of actions are checked (exact but potentially very slow for large
        games).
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
        all_pairs = sorted(
            [(x1, x2) for x1 in x1_range for x2 in x2_range],
            key=lambda p: (abs(p[0] - p[1]), p[0] + p[1]),
        )

        # For zero-sum games (B ≈ -A) the NE always has equal support sizes,
        # so non-square pairs can never contain the NE — skip them entirely.
        is_zero_sum = np.allclose(A + B, 0)
        size_pairs = [(x1, x2) for x1, x2 in all_pairs if (not is_zero_sum or x1 == x2)]

        combo_cache: dict = {}

        for x1, x2 in size_pairs:
            for S1 in combinations(range(m), x1):
                S1 = np.asarray(S1, dtype=np.intp)

                # ── A2_prime: columns not strictly dominated given S1 ────────
                B_S1 = B[S1]                                  # (x1, n)
                dom_col = np.all(
                    B_S1[:, :, np.newaxis] > B_S1[:, np.newaxis, :], axis=0,
                )                                             # (n, n)
                np.fill_diagonal(dom_col, False)
                A2_prime = np.where(~np.any(dom_col, axis=0))[0]

                if len(A2_prime) < x2:
                    continue

                A_S1_A2p = A[S1][:, A2_prime]                # (x1, |A2p|)
                A_all_A2p = A[:, A2_prime]                    # (m,  |A2p|)

                # ── Skip S1 if any action is dominated over A2_prime ─────────
                dom_row = np.all(
                    A_all_A2p[:, np.newaxis, :] > A_S1_A2p[np.newaxis, :, :],
                    axis=2,
                )                                             # (m, x1)
                dom_row[S1, np.arange(x1)] = False
                if np.any(dom_row):
                    continue

                # ── Build batch of all S2 candidates ─────────────────────────
                na2 = len(A2_prime)
                key = (na2, x2)
                if key not in combo_cache:
                    combo_cache[key] = np.array(
                        list(combinations(range(na2), x2)), dtype=np.intp
                    )
                combos = combo_cache[key]                     # (P, x2)

                result = self._batch_check(
                    S1, A2_prime, combos, x1, x2, m, n,
                    A_S1_A2p, B_S1[:, A2_prime],
                    A_all_A2p, B_S1,
                )
                if result is not None:
                    return result

        return np.ones(m) / m, np.ones(n) / n

    # ──────────────────────────────────────────────────────────────────────────
    # Batch feasibility check for all S2 combos given a fixed S1
    # ──────────────────────────────────────────────────────────────────────────

    def _batch_check(
        self,
        S1: np.ndarray, A2_prime: np.ndarray,
        combos: np.ndarray,
        x1: int, x2: int,
        m: int, n: int,
        A_S1_A2p: np.ndarray,   # (x1, na2)  A[S1, :][:, A2_prime]
        B_S1_A2p: np.ndarray,   # (x1, na2)  B[S1, :][:, A2_prime]
        A_all_A2p: np.ndarray,  # (m,  na2)  A[:, A2_prime]
        B_S1: np.ndarray,       # (x1, n)    B[S1, :]  (all cols, for col-BR check)
    ):
        P = len(combos)

        # A_IJ_batch[p] = A[S1, :][:, A2_prime[combos[p]]]   shape (x1, x2)
        # Index: A_S1_A2p[:, combos] → (x1, P, x2) → transpose → (P, x1, x2)
        A_IJ = np.ascontiguousarray(A_S1_A2p[:, combos].transpose(1, 0, 2))
        B_IJ = np.ascontiguousarray(B_S1_A2p[:, combos].transpose(1, 0, 2))

        # ── Solve for y_J (row player indifference) ───────────────────────────
        y_raw = self._solve_batch(A_IJ, x1, x2, P)           # (P, x2) unnorm
        if y_raw is None:
            return None

        y_sum = y_raw.sum(axis=-1)                            # (P,)
        valid = (np.abs(y_sum) > 1e-12) & np.all(
            y_raw * np.sign(y_sum[:, np.newaxis]) >= -1e-10, axis=-1
        )
        if not np.any(valid):
            return None

        idx_v    = np.where(valid)[0]
        y_v      = y_raw[idx_v]                               # (Pv, x2)
        B_v      = B_IJ[idx_v]                               # (Pv, x1, x2)
        combos_v = combos[idx_v]                              # (Pv, x2)

        # ── Solve for x_I (col player indifference) ───────────────────────────
        BT_v  = np.ascontiguousarray(B_v.transpose(0, 2, 1)) # (Pv, x2, x1)
        x_raw = self._solve_batch(BT_v, x2, x1, len(idx_v))  # (Pv, x1) unnorm
        if x_raw is None:
            return None

        x_sum = x_raw.sum(axis=-1)
        valid2 = (np.abs(x_sum) > 1e-12) & np.all(
            x_raw * np.sign(x_sum[:, np.newaxis]) >= -1e-10, axis=-1
        )
        if not np.any(valid2):
            return None

        # ── Vectorised best-response check for all remaining candidates ───────
        v2_idx   = np.where(valid2)[0]
        combos_f = combos_v[v2_idx]                          # (Pf, x2)
        y_f      = y_v[v2_idx]                               # (Pf, x2) unnorm
        x_f      = x_raw[v2_idx]                             # (Pf, x1) unnorm
        Pf       = len(v2_idx)

        # Normalise (handle negative-sum cofactor results by dividing by the sum)
        y_n = y_f / y_f.sum(axis=-1, keepdims=True)          # (Pf, x2)
        y_n = np.maximum(y_n, 0)
        y_n /= y_n.sum(axis=-1, keepdims=True)
        x_n = x_f / x_f.sum(axis=-1, keepdims=True)          # (Pf, x1)
        x_n = np.maximum(x_n, 0)
        x_n /= x_n.sum(axis=-1, keepdims=True)

        # Row payoffs: A_all_A2p[:, combos_f] shape (m, Pf, x2)
        #   * y_n (Pf, x2)  →  sum over x2  →  (m, Pf)
        row_pay = (A_all_A2p[:, combos_f] * y_n[np.newaxis]).sum(axis=-1)  # (m, Pf)
        v_row   = row_pay[S1].mean(axis=0)                                  # (Pf,)
        row_ok  = ~np.any(row_pay > v_row[np.newaxis] + 1e-8, axis=0)       # (Pf,)

        # Col payoffs: B_S1.T @ x_n.T  →  (n, Pf)
        col_pay = B_S1.T @ x_n.T                                             # (n, Pf)
        S2_all  = A2_prime[combos_f]                                         # (Pf, x2)
        # Mean over S2 per candidate: gather col_pay at S2 indices
        v_col   = np.take_along_axis(col_pay.T, S2_all, axis=1).mean(axis=1) # (Pf,)
        col_ok  = ~np.any(col_pay > v_col[np.newaxis] + 1e-8, axis=0)        # (Pf,)

        both_ok = np.where(row_ok & col_ok)[0]
        if len(both_ok) == 0:
            return None

        p = both_ok[0]
        S2 = S2_all[p]
        y  = np.zeros(n); y[S2] = y_n[p]
        x  = np.zeros(m); x[S1] = x_n[p]
        return x, y

    # ──────────────────────────────────────────────────────────────────────────
    # Batched indifference solver  (rows = support size of the *solver* player)
    # ──────────────────────────────────────────────────────────────────────────

    def _solve_batch(
        self, M: np.ndarray, rows: int, cols: int, P: int
    ) -> np.ndarray | None:
        """
        For each of P matrices M[p] (shape rows×cols), solve the system:
            [M[p][1:] - M[p][0]; 1_row] @ z = [0,...,0, 1]
        and return unnormalised z (shape P×cols).

        Uses closed-form analytical cofactor expansions for k ≤ 4 (no LAPACK),
        and batched np.linalg.solve for k ≥ 5.
        """
        if rows == 1:
            return np.ones((P, cols))

        k = rows  # system is k×k when rows == cols (square case)

        if rows == cols:
            if k == 2:
                return self._k2(M, P)
            if k == 3:
                return self._k3(M, P)
            if k == 4:
                return self._k4(M, P)
            # k >= 5: batched numpy solve
            diff = M[:, 1:, :] - M[:, :1, :]
            ones = np.ones((P, 1, k))
            Msys = np.concatenate([diff, ones], axis=1)   # (P, k, k)
            b = np.zeros(k); b[-1] = 1.0
            b_batch = np.broadcast_to(b, (P, k))          # (P, k) for batched solve
            try:
                return np.linalg.solve(Msys, b_batch)
            except np.linalg.LinAlgError:
                return None

        # Non-square: overdetermined (rows > cols) or underdetermined (rows < cols).
        # Build Mv = [diff_rows; ones_row] of shape (P, rows, cols), b = [0,..,0,1].
        diff = M[:, 1:, :] - M[:, :1, :]          # (P, rows-1, cols)
        ones = np.ones((P, 1, cols))
        Mv = np.concatenate([diff, ones], axis=1)  # (P, rows, cols)
        b = np.zeros(rows); b[-1] = 1.0
        b3d = np.broadcast_to(b, (P, rows))[:, :, np.newaxis]  # (P, rows, 1)
        MvT = Mv.transpose(0, 2, 1)                # (P, cols, rows)

        if rows > cols:
            # Overdetermined: normal equations  (MvT @ Mv) y = MvT @ b
            A_ne = MvT @ Mv                        # (P, cols, cols)
            b_ne = (MvT @ b3d).squeeze(-1)         # (P, cols)
            try:
                y = np.linalg.solve(A_ne, b_ne)    # (P, cols)
            except (np.linalg.LinAlgError, ValueError):
                return None
            # Check residual (overdetermined: solution only exists if consistent)
            res = np.linalg.norm(
                (Mv @ y[:, :, np.newaxis]).squeeze(-1)
                - np.broadcast_to(b, (P, rows)),
                axis=-1,
            )
            y[res > 1e-7] = np.nan
        else:
            # Underdetermined: minimum-norm via  (Mv @ MvT) λ = b,  y = MvT λ
            A_un = Mv @ MvT                        # (P, rows, rows)
            try:
                lam = np.linalg.solve(A_un, b3d)   # (P, rows, 1)
            except (np.linalg.LinAlgError, ValueError):
                return None
            y = (MvT @ lam).squeeze(-1)            # (P, cols)

        return y

    # ── Analytical cofactor-based solvers (no LAPACK, fully vectorised) ───────

    def _k2(self, M: np.ndarray, P: int) -> np.ndarray:
        """k=2 closed form. M: (P, 2, 2)."""
        d = M[:, 1, :] - M[:, 0, :]        # (P, 2)
        # Cramer's rule for [[d0,d1],[1,1]] @ y = [0,1]:
        #   y0 = -d1 / (d0-d1),  y1 = d0 / (d0-d1)  → unnorm: [-d1, d0]
        return np.stack([-d[:, 1], d[:, 0]], axis=-1)

    def _k3(self, M: np.ndarray, P: int) -> np.ndarray:
        """k=3 closed form. M: (P, 3, 3).
        y_unnorm[i] = (-1)^(2+i) × det2([d1;d2] excluding col i).
        """
        d1 = M[:, 1, :] - M[:, 0, :]      # (P, 3)
        d2 = M[:, 2, :] - M[:, 0, :]      # (P, 3)
        y0 = +(d1[:, 1]*d2[:, 2] - d1[:, 2]*d2[:, 1])
        y1 = -(d1[:, 0]*d2[:, 2] - d1[:, 2]*d2[:, 0])
        y2 = +(d1[:, 0]*d2[:, 1] - d1[:, 1]*d2[:, 0])
        return np.stack([y0, y1, y2], axis=-1)

    def _k4(self, M: np.ndarray, P: int) -> np.ndarray:
        """k=4 closed form. M: (P, 4, 4).
        y_unnorm[i] = (-1)^(3+i) × det3([d1;d2;d3] excluding col i).
        _det3 is inlined to avoid Python function-call overhead.
        """
        d1 = M[:, 1, :] - M[:, 0, :]      # (P, 4)
        d2 = M[:, 2, :] - M[:, 0, :]
        d3 = M[:, 3, :] - M[:, 0, :]
        # Minors: exclude col 0,1,2,3 in turn from rows [d1;d2;d3]
        # Inline: det3(a,b,c, d,e,f, g,h,k) = a*(e*k-f*h) - b*(d*k-f*g) + c*(d*h-e*g)
        c0 = (d1[:,1]*(d2[:,2]*d3[:,3] - d2[:,3]*d3[:,2])
            - d1[:,2]*(d2[:,1]*d3[:,3] - d2[:,3]*d3[:,1])
            + d1[:,3]*(d2[:,1]*d3[:,2] - d2[:,2]*d3[:,1]))
        c1 = (d1[:,0]*(d2[:,2]*d3[:,3] - d2[:,3]*d3[:,2])
            - d1[:,2]*(d2[:,0]*d3[:,3] - d2[:,3]*d3[:,0])
            + d1[:,3]*(d2[:,0]*d3[:,2] - d2[:,2]*d3[:,0]))
        c2 = (d1[:,0]*(d2[:,1]*d3[:,3] - d2[:,3]*d3[:,1])
            - d1[:,1]*(d2[:,0]*d3[:,3] - d2[:,3]*d3[:,0])
            + d1[:,3]*(d2[:,0]*d3[:,1] - d2[:,1]*d3[:,0]))
        c3 = (d1[:,0]*(d2[:,1]*d3[:,2] - d2[:,2]*d3[:,1])
            - d1[:,1]*(d2[:,0]*d3[:,2] - d2[:,2]*d3[:,0])
            + d1[:,2]*(d2[:,0]*d3[:,1] - d2[:,1]*d3[:,0]))
        # Signs: (-1)^3=-1, (-1)^4=+1, (-1)^5=-1, (-1)^6=+1
        return np.stack([-c0, c1, -c2, c3], axis=-1)

