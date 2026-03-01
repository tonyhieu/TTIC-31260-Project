import unittest
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from metrics.game_generator import generate_random_game, generate_zero_sum_game, generate_game_sizes
from metrics.metrics_gathering import measure_runtime, compute_exploitability, compute_payoff_difference
from algorithms.lemke_howson import LemkeHowson

class TestGameGenerator(unittest.TestCase):
    def test_random_game_shape(self):
        A, B = generate_random_game(3, 4)
        self.assertEqual(A.shape, (3, 4))
        self.assertEqual(B.shape, (3, 4))
    
    def test_random_game_values_in_range(self):
        A, B = generate_random_game(5, 5)
        self.assertTrue(np.all(A >= 0) and np.all(A <= 1))
        self.assertTrue(np.all(B >= 0) and np.all(B <= 1))
    
    def test_random_game_seed_reproducible(self):
        A1, B1 = generate_random_game(3, 3, seed=42)
        A2, B2 = generate_random_game(3, 3, seed=42)
        np.testing.assert_array_equal(A1, A2)
    
    def test_zero_sum_game(self):
        A, B = generate_zero_sum_game(3, 3)
        np.testing.assert_array_almost_equal(A + B, np.zeros((3, 3)))
    
    def test_game_sizes_exponential(self):
        sizes = generate_game_sizes(max_size=8, base=2)
        self.assertEqual(sizes, [2, 4, 8])

class TestMetricsGathering(unittest.TestCase):
    def test_measure_runtime_returns_result_and_time(self):
        A, B = generate_random_game(2, 2, seed=0)
        lh = LemkeHowson()
        result, elapsed = measure_runtime(lh, A, B)
        self.assertIsInstance(result, tuple)
        self.assertGreater(elapsed, 0)
    
    def test_exploitability_at_ne_is_small(self):
        """At a Nash equilibrium, exploitability should be near 0."""
        A = np.array([[2, 0], [3, 1]], dtype=float)
        B = np.array([[2, 3], [0, 1]], dtype=float)
        x_ne = np.array([0.0, 1.0])
        y_ne = np.array([0.0, 1.0])
        exp = compute_exploitability(A, B, x_ne, y_ne)
        self.assertLess(exp, 1e-8)
    
    def test_exploitability_non_ne_is_positive(self):
        """Away from NE, exploitability should be positive."""
        A = np.array([[2, 0], [3, 1]], dtype=float)
        B = np.array([[2, 3], [0, 1]], dtype=float)
        x = np.array([0.5, 0.5])
        y = np.array([0.5, 0.5])
        exp = compute_exploitability(A, B, x, y)
        self.assertGreater(exp, 0)
    
    def test_payoff_difference_at_ne_is_zero(self):
        """Payoff difference should be 0 when comparing NE to itself."""
        A, B = generate_random_game(3, 3, seed=1)
        lh = LemkeHowson()
        x_ne, y_ne = lh.solve(A, B)
        row_diff, col_diff = compute_payoff_difference(A, B, x_ne, y_ne, x_ne, y_ne)
        self.assertAlmostEqual(row_diff, 0.0, places=10)
        self.assertAlmostEqual(col_diff, 0.0, places=10)

if __name__ == '__main__':
    unittest.main()
