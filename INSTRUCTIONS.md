# Game Theory Algorithm Implementations

## Description

This repository is a project. The project goal is to implement different algorithms to find Nash equilibria and judge their performance based on runtime relative to input size. We will also compare two approximation algorithms based on their closeness to the exact Nash equilibria. 

The three algorithms implemented will be the Lemke-Howson algorithm, the Multiplicative Weights Updating (MWU) algorithm, and the Follow the Perturbed Leader (FTPL) algorithm. The first will be used as the exact algorithm to compare the other two against.

To test these algorithms, we will gather metrics using randomly generated payoff matrices. Each algorithm will be tested against a variety of sizes growing exponentially. The results for each algorithm should be displayed using a plotting library (e.g. `matplotlib.pyplot`). The metrics tested are:
- Runtime
- Convergence rate to NE (for approximation algorithms)
- Difference in payoff compared to NE (for approximation algorithms)

To verify that the implementations are correct, build a testing suite for parts of the algorithms (e.g. the weight updates for MWU) and for the metric gathering module. Create this testing suite first with expected behavior before implementing anything. 

The program will be run using a Python script called `main.py`. When run, it should display a progress bar of how far into testing it is. After testing is done, it should dump the plots into a directory called `img/` with appropriate names for each plot as well as a summary.

After completing this task, write a report about what you did and how you implemented this project in a file titled `REPORT.md`. Feel free to use libraries like `numpy` and `matplotlib`, and add any library you used into a `requirements.txt` file.

## Implementation

The structure will be as follows:

- main.py
- REPORT.md
- img/
- algorithms/ 
    - algorithm_base.py
    - lemke-howson.py
    - mwu.py
    - ftpl.py
- metrics/
    - game_generator.py
    - metrics_gathering.py
- tests/
    - algorithm_tests.py
    - metrics_tests.py

After completing the testing suite, explain how to run the tests in `REPORT.md`. Make sure to use the testing suite throughout your implementation in order to ensure that it is correct.