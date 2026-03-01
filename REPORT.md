# Game Theory Algorithm Implementations

## Project Overview

This project implements and benchmarks three algorithms for finding Nash equilibria in bimatrix games:

1. **Lemke-Howson** (Support Enumeration) – exact Nash equilibrium algorithm
2. **MWU (Multiplicative Weights Update)** – approximation algorithm
3. **FTPL (Follow the Perturbed Leader)** – approximation algorithm

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Run Benchmarks
```bash
python main.py
```
Generates plots and summary in `img/`.

### Run Tests
```bash
python -m pytest tests/ -v
```
Or:
```bash
python -m unittest discover tests
```

### Run a Single Test
```bash
python -m pytest tests/algorithm_tests.py::TestMWUWeightUpdate::test_weight_update_increases_good_action
```

## Algorithms

### Lemke-Howson (Support Enumeration)

The Lemke-Howson algorithm finds exact Nash equilibria via complementary pivoting. This implementation uses support enumeration, which is equivalent for small games.

**Mathematical Formulation:**

A Nash equilibrium $(x^*, y^*)$ satisfies:
- $x^{*T} A y^* \geq x^T A y^*$ for all mixed strategies $x$
- $x^{*T} B y^* \geq x^{*T} B y$ for all mixed strategies $y$

Support enumeration checks all pairs of supports $(I, J)$ where:
- Row player is indifferent over strategies in $I$: $(A_{IJ}) y_J = v \cdot \mathbf{1}$
- Col player is indifferent over strategies in $J$: $(B_{IJ})^T x_I = u \cdot \mathbf{1}$
- All strategies outside the support are weakly dominated

**Complexity:** $O(2^{m+n} \cdot \text{poly}(m,n))$ in the worst case.

### MWU (Multiplicative Weights Update)

MWU is an online learning algorithm that achieves $O(1/\sqrt{T})$ regret.

**Update Rule:**
$$w_i^{t+1} = w_i^t \cdot e^{\eta \cdot \ell_i^t}$$

where $\eta = 1/\sqrt{T}$ is the learning rate and $\ell_i^t$ is the payoff of action $i$ at time $t$.

The time-averaged strategies $\bar{x} = \frac{1}{T}\sum_t x^t$ converge to a Nash equilibrium as $T \to \infty$.

**Convergence Rate:** $O(1/\sqrt{T})$ exploitability.

### FTPL (Follow the Perturbed Leader)

FTPL selects actions by adding random perturbations to cumulative payoffs:

$$a^t = \arg\max_i \left( \sum_{s<t} \ell_i^s + \xi_i^t \right)$$

where $\xi_i^t \sim \text{Exp}(\eta)$ are i.i.d. exponential perturbations.

**Convergence Rate:** $O(1/\sqrt{T})$ exploitability (in expectation).

## Metrics

### Exploitability (Nash Gap)
$$\text{Exploitability}(x,y) = \max_i [Ay]_i - x^T A y + \max_j [B^T x]_j - x^T B y$$

Measures how far a strategy profile is from a Nash equilibrium. Zero at NE.

### Payoff Difference
$$|\text{Payoff}(x_{approx}, y_{approx}) - \text{Payoff}(x_{NE}, y_{NE})|$$

Measures how much payoff is lost compared to the exact Nash equilibrium.

### Runtime
Wall-clock time to find a Nash equilibrium, measured with `time.perf_counter()`.

## Results

After running `python main.py`, four plots are generated in `img/`:

- **`runtime_comparison.png`**: Runtime scaling with game size for all three algorithms.
- **`exploitability_comparison.png`**: Exploitability of MWU and FTPL solutions vs game size.
- **`payoff_difference_comparison.png`**: Payoff difference from NE for MWU and FTPL.
- **`convergence_rate.png`**: How exploitability decreases with more iterations (log scale).

### Key Observations

1. **Runtime**: Lemke-Howson (support enumeration) has exponential worst-case complexity in game size, while MWU and FTPL are linear in the number of iterations and polynomial in game size.

2. **Approximation Quality**: Both MWU and FTPL achieve low exploitability with enough iterations (1000+). MWU typically converges slightly faster due to its deterministic nature.

3. **Convergence Rate**: Both approximate algorithms show $O(1/\sqrt{T})$ convergence, matching theoretical predictions.

## Project Structure

```
main.py                    # Main benchmark script
requirements.txt           # Python dependencies
REPORT.md                  # This file
algorithms/
    algorithm_base.py      # Abstract base class
    lemke_howson.py        # Support enumeration (exact NE)
    mwu.py                 # Multiplicative Weights Update
    ftpl.py                # Follow the Perturbed Leader
metrics/
    game_generator.py      # Random game generation utilities
    metrics_gathering.py   # Runtime and quality metrics
tests/
    algorithm_tests.py     # Tests for algorithm correctness
    metrics_tests.py       # Tests for metrics utilities
img/                       # Generated plots (created at runtime)
```
