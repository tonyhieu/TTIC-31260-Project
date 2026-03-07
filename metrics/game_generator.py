import numpy as np

def generate_random_game(m: int, n: int, seed=None) -> tuple[np.ndarray, np.ndarray]:
    """Generate a random bimatrix game with payoffs in [0, 1]."""
    rng = np.random.default_rng(seed)
    A = rng.uniform(0, 1, (m, n))
    B = rng.uniform(0, 1, (m, n))
    return A, B

def generate_zero_sum_game(m: int, n: int, seed=None) -> tuple[np.ndarray, np.ndarray]:
    """Generate a random zero-sum game."""
    rng = np.random.default_rng(seed)
    A = rng.uniform(-1, 1, (m, n))
    B = -A
    return A, B

def generate_game_sizes(start: int = 2, max_size: int = 32, base: int = 2) -> list[int]:
    """Generate exponentially growing game sizes."""
    sizes = []
    s = start
    while s <= max_size:
        sizes.append(s)
        s *= base
    return sizes
