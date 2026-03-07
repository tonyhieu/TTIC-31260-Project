import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import time
from tqdm import tqdm

from algorithms.lemke_howson import LemkeHowson
from algorithms.mwu import MWU
from algorithms.ftpl import FTPL
from algorithms.pns import PorterNudelmanShoham
from algorithms.rmw import RMW
from metrics.game_generator import generate_zero_sum_game, generate_game_sizes
from metrics.metrics_gathering import measure_runtime, compute_exploitability, compute_payoff_difference, run_convergence_experiment, compute_regret

def main():
    os.makedirs('img', exist_ok=True)
    
    sizes = generate_game_sizes(start=32, max_size=1024, base=2)  # [2, 4, 8, 16]
    num_trials = 20
    
    lh = LemkeHowson()
    pns = PorterNudelmanShoham(max_support_size=4)
    exact_algorithms = [lh]

    # Three variants of each approximation algorithm at different iteration counts
    approx_algorithms = [
        MWU(num_iterations=100),
        MWU(num_iterations=1000),
        MWU(num_iterations=10000),
        FTPL(num_iterations=100),
        FTPL(num_iterations=1000),
        FTPL(num_iterations=10000),
        RMW(num_iterations=100),
        RMW(num_iterations=1000),
        RMW(num_iterations=10000),
    ]

    algorithms = exact_algorithms + approx_algorithms
    
    # --- Runtime experiment ---
    runtimes = {alg.name: [] for alg in algorithms}
    
    total_tasks = len(sizes) * num_trials * len(algorithms)
    print("Running runtime experiments...")
    
    with tqdm(total=total_tasks, desc="Runtime experiments") as pbar:
        for size in sizes:
            size_runtimes = {alg.name: [] for alg in algorithms}
            for trial in range(num_trials):
                A, B = generate_zero_sum_game(size, size, seed=trial * 100 + size)
                for alg in algorithms:
                    _, elapsed = measure_runtime(alg, A, B)
                    size_runtimes[alg.name].append(elapsed)
                    pbar.update(1)
            for alg in algorithms:
                runtimes[alg.name].append(np.mean(size_runtimes[alg.name]))
    
    # Plot runtimes
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = list(plt.cm.tab20.colors)
    ax.set_prop_cycle(color=colors[:len(algorithms)])
    for alg in algorithms:
        ax.plot(sizes, runtimes[alg.name], marker='o', label=alg.name)
    ax.set_yscale('log')
    ax.set_xlabel('Game Size (n x n)')
    ax.set_ylabel('Average Runtime (seconds)')
    ax.set_title('Algorithm Runtime vs. Game Size')
    ax.set_xticks(sizes)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('img/runtime_comparison.png', dpi=150)
    plt.close()
    print("Saved img/runtime_comparison.png")
    
    # --- Exploitability / Payoff difference / Regret experiments ---
    exploitabilities = {alg.name: [] for alg in approx_algorithms}
    row_diffs = {alg.name: [] for alg in approx_algorithms}
    col_diffs = {alg.name: [] for alg in approx_algorithms}
    regrets = {alg.name: [] for alg in approx_algorithms}

    print("\nRunning quality experiments...")
    total_tasks2 = len(sizes) * num_trials * (len(approx_algorithms) + 1)
    with tqdm(total=total_tasks2, desc="Quality experiments") as pbar:
        for size in sizes:
            size_expl = {alg.name: [] for alg in approx_algorithms}
            size_rdiff = {alg.name: [] for alg in approx_algorithms}
            size_cdiff = {alg.name: [] for alg in approx_algorithms}
            size_regret = {alg.name: [] for alg in approx_algorithms}
            for trial in range(num_trials):
                A, B = generate_zero_sum_game(size, size, seed=trial * 100 + size)
                x_ne, y_ne = lh.solve(A, B)
                pbar.update(1)
                for alg in approx_algorithms:
                    x_approx, y_approx = alg.solve(A, B)
                    exp = compute_exploitability(A, B, x_approx, y_approx)
                    rd, cd = compute_payoff_difference(A, B, x_approx, y_approx, x_ne, y_ne)
                    r_row, r_col = compute_regret(alg, A, B)
                    size_expl[alg.name].append(exp)
                    size_rdiff[alg.name].append(rd)
                    size_cdiff[alg.name].append(cd)
                    size_regret[alg.name].append(r_row + r_col)
                    pbar.update(1)
            for alg in approx_algorithms:
                exploitabilities[alg.name].append(np.mean(size_expl[alg.name]))
                row_diffs[alg.name].append(np.mean(size_rdiff[alg.name]))
                col_diffs[alg.name].append(np.mean(size_cdiff[alg.name]))
                regrets[alg.name].append(np.mean(size_regret[alg.name]))
    
    # Plot exploitability
    fig, ax = plt.subplots(figsize=(8, 5))
    for alg in approx_algorithms:
        ax.plot(sizes, exploitabilities[alg.name], marker='o', label=alg.name)
    ax.set_xlabel('Game Size (n x n)')
    ax.set_ylabel('Exploitability (Nash Gap)')
    ax.set_title('Exploitability vs. Game Size')
    ax.set_xticks(sizes)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('img/exploitability_comparison.png', dpi=150)
    plt.close()
    print("Saved img/exploitability_comparison.png")
    
    # Plot payoff differences
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for alg in approx_algorithms:
        axes[0].plot(sizes, row_diffs[alg.name], marker='o', label=alg.name)
        axes[1].plot(sizes, col_diffs[alg.name], marker='o', label=alg.name)
    axes[0].set_title('Row Player Payoff Difference vs NE')
    axes[1].set_title('Column Player Payoff Difference vs NE')
    for ax in axes:
        ax.set_xlabel('Game Size (n x n)')
        ax.set_ylabel('|Payoff - NE Payoff|')
        ax.set_xticks(sizes)
        ax.legend()
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('img/payoff_difference_comparison.png', dpi=150)
    plt.close()
    print("Saved img/payoff_difference_comparison.png")

    # Plot regret
    fig, ax = plt.subplots(figsize=(8, 5))
    for alg in approx_algorithms:
        ax.plot(sizes, regrets[alg.name], marker='o', label=alg.name)
    ax.set_xlabel('Game Size (n x n)')
    ax.set_ylabel('Total Regret (row + col)')
    ax.set_title('Total External Regret vs. Game Size')
    ax.set_xticks(sizes)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('img/regret_comparison.png', dpi=150)
    plt.close()
    print("Saved img/regret_comparison.png")
    
    # --- Convergence experiment ---
    print("\nRunning convergence experiment...")
    A_fixed, B_fixed = generate_zero_sum_game(4, 4, seed=999)
    checkpoints = [10, 50, 100, 200, 500, 1000, 2000, 5000]
    # Use one representative per algorithm type for the convergence plot
    convergence_algs = [MWU(num_iterations=1000), FTPL(num_iterations=1000), RMW(num_iterations=1000)]
    
    convergence_data = {}
    fig, ax = plt.subplots(figsize=(8, 5))
    for alg in convergence_algs:
        expl_vals = run_convergence_experiment(alg, A_fixed, B_fixed, checkpoints)
        convergence_data[alg.__class__.__name__] = expl_vals
        ax.plot(checkpoints, expl_vals, marker='o', label=alg.__class__.__name__)
    ax.set_xlabel('Number of Iterations')
    ax.set_ylabel('Exploitability')
    ax.set_title('Convergence Rate: Exploitability vs. Iterations (4x4 game)')
    ax.set_xscale('log')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('img/convergence_rate.png', dpi=150)
    plt.close()
    print("Saved img/convergence_rate.png")
    
    # --- Summary ---
    summary_lines = []
    summary_lines.append("# Experiment Summary\n")
    summary_lines.append(f"Game sizes tested: {sizes}\n")
    summary_lines.append(f"Trials per size: {num_trials}\n\n")
    
    summary_lines.append("## Runtime (seconds, averaged over trials)\n")
    summary_lines.append(f"{'Size':<8}" + "".join(f"{alg.name:<20}" for alg in algorithms) + "\n")
    for i, size in enumerate(sizes):
        row = f"{size:<8}" + "".join(f"{runtimes[alg.name][i]:<20.6f}" for alg in algorithms)
        summary_lines.append(row + "\n")
    
    summary_lines.append("\n## Exploitability (averaged over trials)\n")
    summary_lines.append(f"{'Size':<8}" + "".join(f"{alg.name:<20}" for alg in approx_algorithms) + "\n")
    for i, size in enumerate(sizes):
        row = f"{size:<8}" + "".join(f"{exploitabilities[alg.name][i]:<20.6f}" for alg in approx_algorithms)
        summary_lines.append(row + "\n")
    
    summary_lines.append("\n## Row Player Payoff Difference (averaged over trials)\n")
    summary_lines.append(f"{'Size':<8}" + "".join(f"{alg.name:<20}" for alg in approx_algorithms) + "\n")
    for i, size in enumerate(sizes):
        row = f"{size:<8}" + "".join(f"{row_diffs[alg.name][i]:<20.6f}" for alg in approx_algorithms)
        summary_lines.append(row + "\n")

    summary_lines.append("\n## Column Player Payoff Difference (averaged over trials)\n")
    summary_lines.append(f"{'Size':<8}" + "".join(f"{alg.name:<20}" for alg in approx_algorithms) + "\n")
    for i, size in enumerate(sizes):
        row = f"{size:<8}" + "".join(f"{col_diffs[alg.name][i]:<20.6f}" for alg in approx_algorithms)
        summary_lines.append(row + "\n")

    summary_lines.append("\n## Convergence: Exploitability vs. Iterations (4x4 game)\n")
    alg_names = [alg.__class__.__name__ for alg in convergence_algs]
    summary_lines.append(f"{'Iterations':<12}" + "".join(f"{name:<20}" for name in alg_names) + "\n")
    for j, cp in enumerate(checkpoints):
        row = f"{cp:<12}" + "".join(f"{convergence_data[name][j]:<20.6f}" for name in alg_names)
        summary_lines.append(row + "\n")

    summary_lines.append("\n## Total Regret (row + col, averaged over trials)\n")
    summary_lines.append(f"{'Size':<8}" + "".join(f"{alg.name:<20}" for alg in approx_algorithms) + "\n")
    for i, size in enumerate(sizes):
        row = f"{size:<8}" + "".join(f"{regrets[alg.name][i]:<20.6f}" for alg in approx_algorithms)
        summary_lines.append(row + "\n")

    with open('img/summary.txt', 'w') as f:
        f.writelines(summary_lines)
    print("Saved img/summary.txt")
    print("\nAll done! Results in img/")

if __name__ == '__main__':
    main()
