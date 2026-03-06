import unittest
import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from algorithms.mwu import MWU
from algorithms.ftpl import FTPL
from algorithms.lemke_howson import LemkeHowson
from algorithms.rmw import RMW
from algorithms.pns import PorterNudelmanShoham

class TestMWUWeightUpdate(unittest.TestCase):
    def test_weight_update_increases_good_action(self):
        """Weight update should increase weights for high-payoff actions."""
        mwu = MWU()
        weights = np.array([1.0, 1.0])
        payoffs = np.array([0.5, -0.5])
        eta = 0.1
        new_weights = mwu.update_weights(weights, payoffs, eta)
        self.assertGreater(new_weights[0], new_weights[1])
    
    def test_weight_update_sums_to_one(self):
        """Updated weights should form a probability distribution."""
        mwu = MWU()
        weights = np.array([2.0, 1.0, 3.0])
        payoffs = np.array([0.1, 0.5, -0.2])
        eta = 0.05
        new_weights = mwu.update_weights(weights, payoffs, eta)
        self.assertAlmostEqual(new_weights.sum(), 1.0, places=10)
    
    def test_weight_update_non_negative(self):
        mwu = MWU()
        weights = np.array([1.0, 1.0, 1.0])
        payoffs = np.array([-1.0, 0.0, 1.0])
        new_weights = mwu.update_weights(weights, payoffs, 0.1)
        self.assertTrue(np.all(new_weights >= 0))

class TestMWUConvergence(unittest.TestCase):
    def test_mwu_rps_uniform(self):
        """MWU should converge near uniform on rock-paper-scissors."""
        A = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]], dtype=float)
        B = -A
        mwu = MWU(num_iterations=5000)
        x, y = mwu.solve(A, B)
        expected = np.array([1/3, 1/3, 1/3])
        np.testing.assert_allclose(x, expected, atol=0.1)
        np.testing.assert_allclose(y, expected, atol=0.1)
    
    def test_mwu_returns_valid_distribution(self):
        """MWU should return valid probability distributions."""
        A = np.random.rand(3, 3)
        B = np.random.rand(3, 3)
        mwu = MWU(num_iterations=100)
        x, y = mwu.solve(A, B)
        self.assertAlmostEqual(x.sum(), 1.0, places=5)
        self.assertAlmostEqual(y.sum(), 1.0, places=5)
        self.assertTrue(np.all(x >= -1e-10))
        self.assertTrue(np.all(y >= -1e-10))

class TestLemkeHowson(unittest.TestCase):
    def test_prisoners_dilemma(self):
        """In the Prisoner's Dilemma, the NE is (Defect, Defect)."""
        A = np.array([[2, 0], [3, 1]], dtype=float)
        B = np.array([[2, 3], [0, 1]], dtype=float)
        lh = LemkeHowson()
        x, y = lh.solve(A, B)
        self.assertAlmostEqual(x[1], 1.0, places=5)
        self.assertAlmostEqual(y[1], 1.0, places=5)
    
    def test_returns_valid_distribution(self):
        A = np.random.rand(3, 3)
        B = np.random.rand(3, 3)
        lh = LemkeHowson()
        x, y = lh.solve(A, B)
        self.assertAlmostEqual(x.sum(), 1.0, places=5)
        self.assertAlmostEqual(y.sum(), 1.0, places=5)
        self.assertTrue(np.all(x >= -1e-10))
        self.assertTrue(np.all(y >= -1e-10))
    
    def test_known_mixed_ne(self):
        """2x2 matching pennies has mixed NE at (0.5, 0.5)."""
        A = np.array([[1, -1], [-1, 1]], dtype=float)
        B = -A
        lh = LemkeHowson()
        x, y = lh.solve(A, B)
        np.testing.assert_allclose(x, [0.5, 0.5], atol=0.05)
        np.testing.assert_allclose(y, [0.5, 0.5], atol=0.05)

class TestFTPL(unittest.TestCase):
    def test_returns_valid_distribution(self):
        A = np.random.rand(3, 3)
        B = np.random.rand(3, 3)
        ftpl = FTPL(num_iterations=200)
        x, y = ftpl.solve(A, B)
        self.assertAlmostEqual(x.sum(), 1.0, places=5)
        self.assertAlmostEqual(y.sum(), 1.0, places=5)
        self.assertTrue(np.all(x >= -1e-10))
        self.assertTrue(np.all(y >= -1e-10))
    
    def test_ftpl_rps_approximate_uniform(self):
        """FTPL should approximately converge on rock-paper-scissors."""
        A = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]], dtype=float)
        B = -A
        ftpl = FTPL(num_iterations=5000)
        x, y = ftpl.solve(A, B)
        np.testing.assert_allclose(x, [1/3, 1/3, 1/3], atol=0.15)
        np.testing.assert_allclose(y, [1/3, 1/3, 1/3], atol=0.15)


class TestLemkeHowsonPivoting(unittest.TestCase):
    """Tests that verify the pivoting-based Lemke-Howson implementation."""

    def test_prisoners_dilemma_pivot(self):
        """Prisoner's Dilemma NE is (Defect, Defect) — pure strategy."""
        A = np.array([[2, 0], [3, 1]], dtype=float)
        B = np.array([[2, 3], [0, 1]], dtype=float)
        lh = LemkeHowson()
        x, y = lh.solve(A, B)
        self.assertAlmostEqual(x[1], 1.0, places=4)
        self.assertAlmostEqual(y[1], 1.0, places=4)

    def test_matching_pennies_pivot(self):
        """Matching Pennies NE is (0.5, 0.5) for both players."""
        A = np.array([[1, -1], [-1, 1]], dtype=float)
        B = -A
        lh = LemkeHowson()
        x, y = lh.solve(A, B)
        np.testing.assert_allclose(x, [0.5, 0.5], atol=0.05)
        np.testing.assert_allclose(y, [0.5, 0.5], atol=0.05)

    def test_valid_distribution_pivot(self):
        """Pivoting LH must return valid probability distributions."""
        rng = np.random.default_rng(42)
        A = rng.uniform(0, 1, (4, 4))
        B = rng.uniform(0, 1, (4, 4))
        lh = LemkeHowson()
        x, y = lh.solve(A, B)
        self.assertAlmostEqual(x.sum(), 1.0, places=5)
        self.assertAlmostEqual(y.sum(), 1.0, places=5)
        self.assertTrue(np.all(x >= -1e-10))
        self.assertTrue(np.all(y >= -1e-10))

    def test_rps_mixed_ne_pivot(self):
        """Rock-Paper-Scissors NE is uniform (1/3, 1/3, 1/3)."""
        A = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]], dtype=float)
        B = -A
        lh = LemkeHowson()
        x, y = lh.solve(A, B)
        np.testing.assert_allclose(x, [1/3, 1/3, 1/3], atol=0.05)
        np.testing.assert_allclose(y, [1/3, 1/3, 1/3], atol=0.05)

    def test_pure_strategy_ne(self):
        """Game with a dominant pure-strategy NE."""
        # Both players prefer action 0 regardless of opponent
        A = np.array([[5, 3], [2, 1]], dtype=float)
        B = np.array([[5, 2], [3, 1]], dtype=float)
        lh = LemkeHowson()
        x, y = lh.solve(A, B)
        self.assertAlmostEqual(x[0], 1.0, places=4)
        self.assertAlmostEqual(y[0], 1.0, places=4)


class TestPNS(unittest.TestCase):
    """Tests for the Porter-Nudelman-Shoham algorithm."""

    def test_prisoners_dilemma_pns(self):
        """PNS must find (Defect, Defect) in Prisoner's Dilemma."""
        A = np.array([[2, 0], [3, 1]], dtype=float)
        B = np.array([[2, 3], [0, 1]], dtype=float)
        pns = PorterNudelmanShoham()
        x, y = pns.solve(A, B)
        self.assertAlmostEqual(x[1], 1.0, places=4)
        self.assertAlmostEqual(y[1], 1.0, places=4)

    def test_matching_pennies_pns(self):
        """PNS must find the mixed NE of Matching Pennies."""
        A = np.array([[1, -1], [-1, 1]], dtype=float)
        B = -A
        pns = PorterNudelmanShoham()
        x, y = pns.solve(A, B)
        np.testing.assert_allclose(x, [0.5, 0.5], atol=0.05)
        np.testing.assert_allclose(y, [0.5, 0.5], atol=0.05)

    def test_valid_distribution_pns(self):
        """PNS must return valid probability distributions."""
        rng = np.random.default_rng(7)
        A = rng.uniform(0, 1, (3, 3))
        B = rng.uniform(0, 1, (3, 3))
        pns = PorterNudelmanShoham()
        x, y = pns.solve(A, B)
        self.assertAlmostEqual(x.sum(), 1.0, places=5)
        self.assertAlmostEqual(y.sum(), 1.0, places=5)
        self.assertTrue(np.all(x >= -1e-10))
        self.assertTrue(np.all(y >= -1e-10))

    def test_rps_pns(self):
        """PNS must find the uniform NE for Rock-Paper-Scissors."""
        A = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]], dtype=float)
        B = -A
        pns = PorterNudelmanShoham()
        x, y = pns.solve(A, B)
        np.testing.assert_allclose(x, [1/3, 1/3, 1/3], atol=0.05)
        np.testing.assert_allclose(y, [1/3, 1/3, 1/3], atol=0.05)

    def test_pns_is_exact_ne(self):
        """PNS output must satisfy Nash equilibrium conditions (exploitability ≈ 0)."""
        rng = np.random.default_rng(99)
        A = rng.uniform(0, 1, (3, 3))
        B = rng.uniform(0, 1, (3, 3))
        pns = PorterNudelmanShoham()
        x, y = pns.solve(A, B)
        exploitability = (np.max(A @ y) - x @ A @ y) + (np.max(B.T @ x) - x @ B @ y)
        self.assertLess(exploitability, 1e-6)


class TestRMW(unittest.TestCase):
    """Tests for the Randomized Moving Weights algorithm."""

    def test_valid_distribution_rmw(self):
        """RMW must return valid probability distributions."""
        rng = np.random.default_rng(0)
        A = rng.uniform(0, 1, (3, 3))
        B = rng.uniform(0, 1, (3, 3))
        rmw = RMW(num_iterations=200)
        np.random.seed(0)
        x, y = rmw.solve(A, B)
        self.assertAlmostEqual(x.sum(), 1.0, places=5)
        self.assertAlmostEqual(y.sum(), 1.0, places=5)
        self.assertTrue(np.all(x >= -1e-10))
        self.assertTrue(np.all(y >= -1e-10))

    def test_rmw_rps_approximate_uniform(self):
        """RMW should converge near uniform on Rock-Paper-Scissors."""
        A = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]], dtype=float)
        B = -A
        np.random.seed(12345)
        rmw = RMW(num_iterations=10000)
        x, y = rmw.solve(A, B)
        np.testing.assert_allclose(x, [1/3, 1/3, 1/3], atol=0.1)
        np.testing.assert_allclose(y, [1/3, 1/3, 1/3], atol=0.1)

    def test_rmw_pure_dominant_action(self):
        """RMW should concentrate on the dominant action."""
        # Row 0 strictly dominates row 1 regardless of col play
        A = np.array([[3, 3], [1, 1]], dtype=float)
        B = np.array([[2, 1], [2, 1]], dtype=float)
        np.random.seed(42)
        rmw = RMW(num_iterations=5000)
        x, y = rmw.solve(A, B)
        self.assertGreater(x[0], 0.8)

    def test_rmw_exploitability_decreases(self):
        """RMW exploitability should be lower with more iterations."""
        A = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]], dtype=float)
        B = -A
        np.random.seed(0)
        rmw_small = RMW(num_iterations=100)
        rmw_large = RMW(num_iterations=5000)
        x1, y1 = rmw_small.solve(A, B)
        np.random.seed(0)
        x2, y2 = rmw_large.solve(A, B)
        expl1 = (np.max(A @ y1) - x1 @ A @ y1) + (np.max(B.T @ x1) - x1 @ B @ y1)
        expl2 = (np.max(A @ y2) - x2 @ A @ y2) + (np.max(B.T @ x2) - x2 @ B @ y2)
        self.assertLess(expl2, expl1)


if __name__ == '__main__':
    unittest.main()
