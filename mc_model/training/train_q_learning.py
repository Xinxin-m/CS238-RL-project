#!/home/xinzeng/cs238/code/rl-venv/bin/python3
"""
Training script for Q-learning with configurable number of episodes.
This script will generate training graphs automatically.

Generated Files:
================

This script generates the following files in results/mc_model/{folder_name}/:

MODEL FILES (.pkl):
-------------------
- Q_dt1_T100_..._n{episodes}_{run_number}.pkl (one per training run)
  Each .pkl file contains:
  * Q-table: Dictionary mapping states (time, inventory) to action-value arrays
  * Environment arguments: Model parameters used for training
  * Training statistics: rewards_average, Q_zero_average, x_values (episode indices)

PLOTS:
------
- results_graph.png: Training rewards and Q-values over time (with std dev bands)
- box_plot_different_runs.png: Comparison of different Q-learning runs
- box_plot_benchmarking.png: Performance vs benchmarks (constant, random, Q-learning)
- opt_bid_strategy.png: Optimal bid depth strategy (line plot over time)
- opt_ask_strategy.png: Optimal ask depth strategy (line plot over time)
- opt_bid_heat.png: Optimal bid depth heatmap (inventory vs time)
- opt_ask_heat.png: Optimal ask depth heatmap (inventory vs time)
- opt_mo_heat.png: Optimal market order heatmap (inventory vs time)
- heatmap_of_std.png: Standard deviation of Q-values across runs
- n_unique_opt_actions.png: Number of unique optimal actions per state
- n_errors_compared_to_mean.png: Errors compared to mean Q-values

TEXT FILES:
-----------
- parameters.txt: Training parameters and configuration
- table_benchmarking: Performance metrics table (mean, std for each strategy)
- table_different_runs: Comparison table for different Q-learning runs

Configuration:
--------------
- Number of models trained: Set 'n_runs' in hyperparams (default: 4)
- Training episodes: Set 'n_train' in hyperparams
- Output folder: Set 'folder_name' in folder settings
"""

import sys
import os

# Change to the code directory (where the script should be run from)
code_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.basename(code_dir) == 'code':
    os.chdir(code_dir)
    sys.path.append('.')

from mc_model.evaluation.mc_model_evaluation import Q_learning_comparison

# Define model parameters (matching your current model)
model_params = {
    "dt": 1,                    # the length of the time steps
    "T": 100,                   # the length of the episode
    "num_time_buckets": 100,    # how many bins that should be used for the time
    "kappa": 3,                 # the size of the inventory bins
    "num_levels": 10,           # how many depth levels that should be included in the LOB
    "default_order_size": 5,    # the size of the orders the MM places
    "max_quote_depth": 5,       # how deep the MM can put its quotes
}

# Define Q-learning hyperparameters
Q_learning_params = {
    # epsilon-greedy values (linear decay)
    "epsilon_start": 1,
    "epsilon_end": 0.05,
    "epsilon_cutoff": 0.5,

    # learning-rate values (exponential decay)
    "alpha_start": 0.5,
    "alpha_end": 0.001,
}

# Training parameters
# NOTE: n_runs controls how many independent models are trained (default: 4)
hyperparams = {
    "n_train": 30000,  # Number of training episodes per model
    "n_test": 3e2,     # Number of test episodes for evaluation
    "n_runs": 4        # Number of independent training runs (change this to train more/fewer models)
}

# Folder settings
folder_mode = True
folder_name = "mc_model_30000"  # Different folder name to avoid overwriting
save_mode = True  # Set to True to save graphs, False to display them

if __name__ == "__main__":
    print("=" * 60)
    print("Starting Q-Learning Training with 30,000 episodes")
    print("=" * 60)
    print(f"Model parameters: {model_params}")
    print(f"Training episodes: {hyperparams['n_train']}")
    print(f"Number of runs: {hyperparams['n_runs']}")
    print(f"Results will be saved to: results/mc_model/{folder_name}/")
    print("=" * 60)
    print()
    
    # Run training - this will automatically generate training graphs
    Q_learning_comparison(
        **hyperparams,
        args=model_params,
        Q_learning_args=Q_learning_params,
        folder_mode=folder_mode,
        folder_name=folder_name,
        save_mode=save_mode
    )
    
    print()
    print("=" * 60)
    print("Training completed!")
    print(f"Results saved to: results/mc_model/{folder_name}/")
    print("Training graphs saved as: results_graph.png")
    print("=" * 60)

