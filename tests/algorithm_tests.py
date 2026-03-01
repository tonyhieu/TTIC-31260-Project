import unittest
import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from algorithms.mwu import MWU
from algorithms.ftpl import FTPL
from algorithms.lemke_howson import LemkeHowson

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

if __name__ == '__main__':
    unittest.main()
