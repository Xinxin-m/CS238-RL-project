#!/home/xinzeng/cs238/code/rl-venv/bin/python3
"""
Training script for Deep RL (DDQN) with configurable number of episodes.
This script will train multiple agents and generate evaluation plots automatically.

Generated Files:
================
*_best_checkpoint_<run> folders are the best validation checkpoints per run (validation every 100k steps).
Run1 best at 1,000,000; Run2 best at 200,000; Run3 best at 300,000; Run4 best at 300,000.
*_finish_<run> folders are the final checkpoints when training stopped (early-stop after 5 checkpoints with no improvement).
Run1 stopped at 1,300,000; Run2 at 500,000; Run3 at 600,000; Run4 at 600,000.
checkpoint_info_<run>.pkl records those best/final steps; market_replay_checkpoints holds deterministic market traces for validation.

This script generates the following files in results/mc_model_deep/{folder_name}/:

MODEL FILES:
------------
- models/{n_train}_finish_{run_number}/ (one folder per training run)
  Each folder contains:
  * model.pt - Main neural network weights
  * target_model.pt - Target network weights (for Double DQN)
  * optimizer.pt - Optimizer state

ESTIMATE FILES:
---------------
- estimates/estimate_{run_number} (one per run)
  Contains training statistics: [t_estimate, q_estimate, r_estimate, loss]

PLOTS (in images/ folder):
---------------------------
- training_graph.png - Training curves (Q-values, rewards, loss over time)
- visualization_mean.png - Mean strategy performance with confidence intervals:
  * Inventory process Q_t over time
  * Cash process X_t over time
  * Value process V_t = X_t + H_t over time
- visualization_all.png - All individual runs overlaid
- ask_heat_randomized_{Q}.png - Optimal ask depths heatmap
- bid_heat_randomized_{Q}.png - Optimal bid depths heatmap
- box_plot_benchmarking.png - Performance vs benchmarks (constant, random, DDQN)
- box_plot_different_runs.png - Performance across different runs
- heatmap_standard_deviation_{n_test}.png - Strategy stability across runs
- heatmap_n_unique_actions_{n_test}.png - Action diversity per state

TEXT FILES:
-----------
- parameters.txt - Training parameters and configuration
- table_benchmarking - Performance metrics table
- table_different_runs - Comparison table for different runs
- arguments.pkl - Environment and training parameters (pickled)
- file_names.pkl - Model and estimate file paths (pickled)

Configuration:
--------------
- Number of models trained: Set 'n_runs' in hyperparams (default: 4)
- Training steps: Set 'n_train' in hyperparams
- Output folder: Set 'folder_name' in folder settings
- GPU usage: Set 'gpu' parameter (-1 for CPU, 0+ for GPU)
"""

import sys
import os
import logging

# Change to the code directory (where the script should be run from)
code_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if os.path.basename(code_dir) == 'code':
    os.chdir(code_dir)
    sys.path.append('.')

from mc_model.training.deep_rl_batch import (
    train_multiple_agents_batch,
    evaluate_DDQN_batch
)

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ============================================================================
# OLD PARAMETERS (COMMENTED OUT)
# ============================================================================
# # Define model parameters
# model_params = {
#     "dt": 1,                    # Length of time steps
#     "T": 100,                   # Length of episode
#     "num_levels": 10,           # Number of depth levels in LOB
#     "default_order_size": 5,    # Size of orders the MM places
#     "max_quote_depth": 5,       # Maximum depth MM can quote
#     "reward_scale": 0.1,        # Reward scaling factor
#     "randomize_reset": True,     # Randomize initial states
# }
# 
# # Define DDQN training hyperparameters
# ddqn_info = {
#     # Network architecture
#     "hidden_size": 64,          # Hidden layer size
#     
#     # Experience replay
#     "buffer_size": 1000,         # Replay buffer size
#     "replay_start_size": 1000,   # Steps before starting replay
#     "minibatch_size": 16,        # Batch size for training
#     
#     # Training schedule
#     "n_train": 200000,           # Number of training steps
#     "update_interval": 2,        # Network update frequency
#     "target_update_interval": 2000,  # Target network update frequency
#     
#     # Exploration (epsilon-greedy)
#     "exploration_initial_eps": 1.0,      # Starting epsilon
#     "exploration_final_eps": 0.05,       # Final epsilon
#     "exploration_fraction": 0.5,         # Fraction of training for epsilon decay
#     
#     # Learning
#     "learning_rate_dqn": 0.0001,  # Learning rate
#     
#     # Batch training
#     "num_envs": 10,              # Number of parallel environments
#     
#     # Logging and evaluation
#     "log_interval": 2000,       # Steps between logging
#     "num_estimate": 10000,      # States for Q-value estimation
#     "n_states": 10,             # States for strategy visualization
# }
# 
# # Training parameters
# # NOTE: n_runs controls how many independent models are trained (default: 4)
# hyperparams = {
#     "n_train": 200000,  # Number of training steps per model
#     "n_test": 100,      # Number of test episodes for evaluation
#     "n_runs": 4         # Number of independent training runs (change this to train more/fewer models)
# }

# ============================================================================
# NEW PARAMETERS (Long-Horizon DDQN)
# ============================================================================

# Define model parameters (Long-Horizon setting)
model_params = {
    "dt": 1,                    # Time step: 1 second
    "T": 1000,                  # Time horizon: 1,000 actions per episode
    "num_levels": 10,           # Number of depth levels in LOB
    "default_order_size": 5,    # Order size: 5
    "max_quote_depth": 5,       # Maximum depth MM can quote (1-5 ticks)
    "reward_scale": 0.01,       # Reward scale: 0.01 (to clip rewards close to [0, 1])
    "randomize_reset": True,    # Randomize initial states
}

# Define DDQN training hyperparameters (Long-Horizon DDQN)
ddqn_info = {
    # Network architecture
    "hidden_size": 64,          # Hidden layer size: 64
    
    # Experience replay
    "buffer_size": 50000,       # Replay buffer size: 50,000
    "replay_start_size": 50000, # Replay start size: 50,000
    "minibatch_size": 64,       # Batch size: 64
    
    # Training schedule
    "n_train": 10000000,        # Total training steps: 10,000,000 = 10,000 episodes * 1000 steps per episode
    "update_interval": 4,      # Update interval: 4 steps
    "target_update_interval": 5000,  # Target network update interval: 5,000 steps
    
    # Exploration (epsilon-greedy)
    "exploration_initial_eps": 1.0,      
    "exploration_final_eps": 0.05,       
    "exploration_fraction": 0.5,         # Epsilon decay during first 50% of training
    
    # Learning
    "learning_rate_dqn": 7e-5,  
    
    # Batch training
    "num_envs": 10,            # Number of parallel environments: 10
    
    # Logging and evaluation
    "log_interval": 10000,     # Steps between logging (must be >= (T/dt) * num_envs = 10000)
    "num_estimate": 10000,     # States for Q-value estimation
    "n_states": 10,            # States for strategy visualization
}

# Training parameters
# NOTE: n_runs controls how many independent models are trained (default: 4)
hyperparams = {
    "n_train": 10000000,  # Number of training steps per model: 10,000,000
    "n_test": 100,       # Number of test episodes for evaluation
    "n_runs": 4          # Number of independent training runs (change this to train more/fewer models)
}

# Folder settings
folder_name = "LH_ddqn"  # Output folder name
gpu = 0  # -1 for CPU, 0+ for GPU (using GPU 0)

# Evaluation settings (after training)
evaluation_params = {
    "n_test": 100,              # Number of test episodes
    "c": 1,                     # Constant strategy depth for benchmarking
    "Q": 3,                     # Inventory level for strategy visualization
    "randomize_start": False,   # Whether to randomize initial states in evaluation
}

if __name__ == "__main__":
    # Update training-related fields in ddqn_info to match hyperparams/model_params
    ddqn_info["n_train"] = hyperparams["n_train"]
    # Ensure reward_scale is available to the deep RL training code
    ddqn_info["reward_scale"] = model_params["reward_scale"]
    
    # Construct output directory
    outdir = f"results/mc_model_deep/{folder_name}/"
    
    print("=" * 60)
    print("Starting Deep RL (DDQN) Training")
    print("=" * 60)
    print(f"Model parameters: {model_params}")
    print(f"Training steps per model: {hyperparams['n_train']}")
    print(f"Number of runs: {hyperparams['n_runs']}")
    print(f"GPU: {'CPU' if gpu == -1 else f'GPU {gpu}'}")
    print(f"Results will be saved to: {outdir}")
    print("=" * 60)
    print()
    
    # Create output directory
    os.makedirs(outdir, exist_ok=True)
    os.makedirs(f"{outdir}model_folder", exist_ok=True)
    
    # Run training
    logger.info("Starting training...")
    train_multiple_agents_batch(
        info=ddqn_info,
        args=model_params,
        n=hyperparams["n_train"],
        outdir=outdir,
        n_runs=hyperparams["n_runs"],
        gpu=gpu
    )
    
    print()
    print("=" * 60)
    print("Training completed! Starting Evaluation and Plot Generation...")
    print("=" * 60)
    print()
    
    logger.info("Generating evaluation plots...")
    
    evaluate_DDQN_batch(
        outdir=outdir,
        n_test=evaluation_params["n_test"],
        c=evaluation_params["c"],
        Q=evaluation_params["Q"],
        gpu=gpu,
        randomize_start=evaluation_params["randomize_start"]
    )
    
    print()
    print("=" * 60)
    print("Evaluation completed!")
    print(f"Results saved to: {outdir}")
    print(f"Plots saved to: {outdir}images/")
    print("=" * 60)

