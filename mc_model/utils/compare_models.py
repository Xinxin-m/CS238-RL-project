# source code/rl-venv/bin/activate && python code/mc_model/utils/compare_models.py

"""
Example usage of single_run_plotting functions.

This file demonstrates how to:
1. Plot single runs for Q-learning models
2. Plot single runs for DDQN models
3. Compare multiple models using the same seed
4. Compute and display performance metrics
"""

import sys
import os
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend so script exits automatically
import matplotlib.pyplot as plt

# Add paths for imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from mc_model.evaluation import mc_model_evaluation as mc_q
from mc_model.training import deep_rl_batch as mc_deep
from mc_model.training.q_learning import load_Q
from mc_model.utils.single_run_plotting import (
    simulate_single_run_qlearning,
    simulate_single_run_ddqn,
    simulate_single_run_ddqn_mean,
    plot_single_run,
    compare_models_same_seed,
    compute_performance_metrics,
    plot_strategy_comparison
)
from mc_model.utils.market_replay import record_market_instance, load_market_instance


# ============================================================================
# CONFIGURABLE PATHS - Can be set via command-line arguments
# ============================================================================
# Default paths (can be overridden via command-line arguments)
DEFAULT_Q_LEARNING_FOLDER = "/home/xinzeng/cs238/code/mc_model/results/mc_model_30000"
DEFAULT_DDQN_FOLDER = "/home/xinzeng/cs238/code/mc_model/results/mc_model_deep"
DEFAULT_MARKET_REPLAY_DIR = "/home/xinzeng/cs238/code/mc_model/results/mc_model_deep/market_replay"
DEFAULT_OUTPUT_IMAGES_DIR = "/home/xinzeng/cs238/code/mc_model/results/mc_model_deep/images"


def parse_arguments():
    """
    Parse command-line arguments for configurable paths.
    
    Returns:
        argparse.Namespace: Parsed arguments
    """
    parser = argparse.ArgumentParser(
        description="Compare Q-Learning and DDQN models with configurable paths"
    )
    
    parser.add_argument(
        "--q-learning-folder",
        type=str,
        default=DEFAULT_Q_LEARNING_FOLDER,
        help=f"Path to Q-learning model folder containing parameters.txt (default: {DEFAULT_Q_LEARNING_FOLDER})"
    )
    
    parser.add_argument(
        "--ddqn-folder",
        type=str,
        default=DEFAULT_DDQN_FOLDER,
        help=f"Path to DDQN/deep learning model folder containing parameters.txt (default: {DEFAULT_DDQN_FOLDER})"
    )
    
    parser.add_argument(
        "--market-replay-dir",
        type=str,
        default=DEFAULT_MARKET_REPLAY_DIR,
        help=f"Directory path for market replay recordings (default: {DEFAULT_MARKET_REPLAY_DIR})"
    )
    
    parser.add_argument(
        "--output-images-dir",
        type=str,
        default=DEFAULT_OUTPUT_IMAGES_DIR,
        help=f"Directory path for output images (default: {DEFAULT_OUTPUT_IMAGES_DIR})"
    )
    
    parser.add_argument(
        "--q-table-file",
        type=str,
        default=None,
        help="Direct path to Q-table .pkl file. Example: --q-table-file /path/to/Q_file.pkl"
    )
    
    parser.add_argument(
        "--ddqn-model-path",
        type=str,
        default=None,
        help="Direct path to DDQN model directory. Example: --ddqn-model-path /path/to/models/200000_finish_4"
    )
    
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for market conditions. Controls order arrivals, cancellations, market orders, and order book initialization. Different seeds create different market scenarios. (default: 42)"
    )
    
    return parser.parse_args()


def compute_benchmark_strategies(args, n_test=1000):
    """
    Compute constant and random benchmark strategies.
    Returns averaged trajectories over n_test episodes.
    """
    print("Computing benchmark strategies (constant and random)...")
    
    # CONSTANT strategy
    env = mc_q.MonteCarloEnv(**args, debug=False)
    c = 1
    
    Q_t = []
    X_t = []
    V_t = []
    
    for episode in range(int(n_test)):
        env.reset()
        q_t = [0]
        x_t = [0]
        v_t = [0]
        
        while env.t < env.T:
            state = env.state()
            action = mc_q.tuple_action_to_dict((c, c, 0))
            env.step(action)
            q_t.append(env.Q_t)
            x_t.append(env.X_t)
            v_t.append(env.X_t + env.H_t)
        
        Q_t.append(q_t)
        X_t.append(x_t)
        V_t.append(v_t)
    
    Q_t_constant = np.mean(Q_t, axis=0)
    X_t_constant = np.mean(X_t, axis=0)
    V_t_constant = np.mean(V_t, axis=0)
    
    # RANDOM strategy
    env = mc_q.MonteCarloEnv(**args, debug=False)
    
    Q_t = []
    X_t = []
    V_t = []
    
    for episode in range(int(n_test)):
        env.reset()
        q_t = [0]
        x_t = [0]
        v_t = [0]
        
        while env.t < env.T:
            state = env.state()
            action = env.action_space.sample()
            env.step(action)
            q_t.append(env.Q_t)
            x_t.append(env.X_t)
            v_t.append(env.X_t + env.H_t)
        
        Q_t.append(q_t)
        X_t.append(x_t)
        V_t.append(v_t)
    
    Q_t_random = np.mean(Q_t, axis=0)
    X_t_random = np.mean(X_t, axis=0)
    V_t_random = np.mean(V_t, axis=0)
    
    return (Q_t_constant, X_t_constant, V_t_constant,
            Q_t_random, X_t_random, V_t_random)


def example_qlearning_single_run():
    """
    Example: Generate the same plots as the notebook.
    This includes:
    1. Single run detailed plots
    2. Main strategy comparison plots (Q_t, X_t, V_t for all strategies)
    """
    print("=" * 80)
    print("EXAMPLE 1: Q-Learning - Full Comparison (Same as Notebook)")
    print("=" * 80)
    
    # Load Q-learning model
    folder_name = "/home/xinzeng/cs238/code/mc_model/results/mc_model"
    args = mc_q.get_args_from_txt(folder_name)
    
    # Filter out incompatible parameters (e.g., reward_scale)
    incompatible_params = ['reward_scale']
    args = {k: v for k, v in args.items() if k not in incompatible_params}
    
    # Load Q-tables
    n_runs = 4
    n_train = 3000
    file_names = mc_q.args_to_file_names(args, n_runs=n_runs, n=n_train)
    Q_mean, Q_tables = mc_q.calculate_mean_Q(file_names, folder_mode=True, folder_name=folder_name)
    
    # Find best Q-learning model
    print("Evaluating Q-learning models to find the best one...")
    n_test = 1000
    mean_rewards_q = []
    for idx in range(n_runs):
        env = mc_q.MonteCarloEnv(**args, debug=False)
        Q_tab = Q_tables[idx]
        rewards = []
        for episode in range(int(n_test)):
            env.reset()
            disc_reward = 0
            while env.t < env.T:
                state = env.state()
                action = np.unravel_index(Q_tab[state].argmax(), Q_tab[state].shape)
                action = mc_q.tuple_action_to_dict(action)
                new_state, action_reward = env.step(action)
                disc_reward += action_reward
            rewards.append(disc_reward)
        mean_reward = np.mean(rewards)
        mean_rewards_q.append(mean_reward)
        print(f"  Model {idx}: mean reward = {mean_reward:.4f}")
    
    best_idx_q = np.argmax(mean_rewards_q)
    print(f"Best Q-learning model: index {best_idx_q} with mean reward = {mean_rewards_q[best_idx_q]:.4f}\n")
    
    # Compute Q-learning trajectories (mean and best)
    print("Computing Q-learning trajectories...")
    Q_t = []
    X_t = []
    V_t = []
    
    # Q-learning mean strategy
    for episode in range(int(n_test)):
        env = mc_q.MonteCarloEnv(**args, debug=False)
        env.reset()
        q_t = [0]
        x_t = [0]
        v_t = [0]
        while env.t < env.T:
            state = env.state()
            action = np.unravel_index(Q_mean[state].argmax(), Q_mean[state].shape)
            action = mc_q.tuple_action_to_dict(action)
            env.step(action)
            q_t.append(env.Q_t)
            x_t.append(env.X_t)
            v_t.append(env.X_t + env.H_t)
        Q_t.append(q_t)
        X_t.append(x_t)
        V_t.append(v_t)
    
    Q_t_Q_mean = np.mean(Q_t, axis=0)
    X_t_Q_mean = np.mean(X_t, axis=0)
    V_t_Q_mean = np.mean(V_t, axis=0)
    
    # Q-learning best run
    Q_t = []
    X_t = []
    V_t = []
    for episode in range(int(n_test)):
        env = mc_q.MonteCarloEnv(**args, debug=False)
        env.reset()
        q_t = [0]
        x_t = [0]
        v_t = [0]
        while env.t < env.T:
            state = env.state()
            action = np.unravel_index(Q_tables[best_idx_q][state].argmax(), Q_tables[best_idx_q][state].shape)
            action = mc_q.tuple_action_to_dict(action)
            env.step(action)
            q_t.append(env.Q_t)
            x_t.append(env.X_t)
            v_t.append(env.X_t + env.H_t)
        Q_t.append(q_t)
        X_t.append(x_t)
        V_t.append(v_t)
    
    Q_t_best = np.mean(Q_t, axis=0)
    X_t_best = np.mean(X_t, axis=0)
    V_t_best = np.mean(V_t, axis=0)
    
    # Compute benchmark strategies
    (Q_t_constant, X_t_constant, V_t_constant,
     Q_t_random, X_t_random, V_t_random) = compute_benchmark_strategies(args, n_test)
    
    # For DDQN, we'll use placeholder zeros if not available
    # (You can load DDQN models if needed)
    print("\nNote: DDQN trajectories set to zeros. Load DDQN models to include them.")
    Q_t_mean_DDQN = np.zeros_like(Q_t_Q_mean)
    X_t_mean_DDQN = np.zeros_like(X_t_Q_mean)
    V_t_mean_DDQN = np.zeros_like(V_t_Q_mean)
    Q_t_best_DDQN = np.zeros_like(Q_t_best)
    X_t_best_DDQN = np.zeros_like(X_t_best)
    V_t_best_DDQN = np.zeros_like(V_t_best)
    
    # Generate the main comparison plot (same as notebook Cell 16/27)
    print("\nGenerating main strategy comparison plot...")
    plot_strategy_comparison(
        Q_t_Q_mean, X_t_Q_mean, V_t_Q_mean,
        Q_t_best, X_t_best, V_t_best,
        Q_t_mean_DDQN, X_t_mean_DDQN, V_t_mean_DDQN,
        Q_t_best_DDQN, X_t_best_DDQN, V_t_best_DDQN,
        Q_t_constant, X_t_constant, V_t_constant,
        Q_t_random, X_t_random, V_t_random
    )
    
    # Also generate single run detailed plot
    print("\nGenerating single run detailed plot...")
    seed = 42
    data_q_mean = simulate_single_run_qlearning(Q_mean, args, seed=seed)
    plot_single_run(data_q_mean, title="Q-Learning Mean Strategy - Single Run")
    
    # Compute and print metrics
    metrics = compute_performance_metrics(data_q_mean)
    print("\nPerformance Metrics:")
    for key, value in metrics.items():
        print(f"  {key:25s}: {value:12.4f}")
    
    return {
        'Q_t_Q_mean': Q_t_Q_mean, 'X_t_Q_mean': X_t_Q_mean, 'V_t_Q_mean': V_t_Q_mean,
        'Q_t_best': Q_t_best, 'X_t_best': X_t_best, 'V_t_best': V_t_best,
        'Q_t_constant': Q_t_constant, 'X_t_constant': X_t_constant, 'V_t_constant': V_t_constant,
        'Q_t_random': Q_t_random, 'X_t_random': X_t_random, 'V_t_random': V_t_random,
        'data_q_mean': data_q_mean
    }


def example_qlearning_best_run():
    """
    Example: Plot a single run for the best Q-learning model.
    """
    print("\n" + "=" * 80)
    print("EXAMPLE 2: Q-Learning Best Run")
    print("=" * 80)
    
    # Load Q-learning model
    folder_name = "/home/xinzeng/cs238/code/mc_model/results/mc_model"
    args = mc_q.get_args_from_txt(folder_name)
    
    # Filter out incompatible parameters
    incompatible_params = ['reward_scale']
    args = {k: v for k, v in args.items() if k not in incompatible_params}
    
    # Load Q-tables
    n_runs = 4
    n_train = 3000
    file_names = mc_q.args_to_file_names(args, n_runs=n_runs, n=n_train)
    Q_mean, Q_tables = mc_q.calculate_mean_Q(file_names, folder_mode=True, folder_name=folder_name)
    
    # Find best model (evaluate all runs)
    print("Evaluating all Q-learning models to find the best one...")
    n_test = 1000
    mean_rewards_q = []
    for idx in range(n_runs):
        env = mc_q.MonteCarloEnv(**args, debug=False)
        Q_tab = Q_tables[idx]
        rewards = []
        for episode in range(int(n_test)):
            env.reset()
            disc_reward = 0
            while env.t < env.T:
                state = env.state()
                action = np.unravel_index(Q_tab[state].argmax(), Q_tab[state].shape)
                action = mc_q.tuple_action_to_dict(action)
                new_state, action_reward = env.step(action)
                disc_reward += action_reward
            rewards.append(disc_reward)
        mean_reward = np.mean(rewards)
        mean_rewards_q.append(mean_reward)
        print(f"  Model {idx+1}: mean reward = {mean_reward:.4f}")
    
    best_idx_q = np.argmax(mean_rewards_q)
    print(f"\nBest Q-learning model: index {best_idx_q} (model {best_idx_q+1}) with mean reward = {mean_rewards_q[best_idx_q]:.4f}")
    print("Generating plots for the best model...")
    
    # Simulate single run with best Q-table
    seed = 42
    data_q_best = simulate_single_run_qlearning(Q_tables[best_idx_q], args, seed=seed)
    
    # Plot the results
    plot_single_run(data_q_best, title="Q-Learning Best Run - Single Run")
    
    return data_q_best


def example_ddqn_single_run():
    """
    Example: Plot a single run for a DDQN model.
    """
    print("\n" + "=" * 80)
    print("EXAMPLE 3: DDQN Single Run")
    print("=" * 80)
    
    # Load DDQN model
    outdir = "/home/xinzeng/cs238/code/mc_model/results/mc_model_deep/"
    randomize_start = True
    gpu = -1
    
    # Fetch needed info
    args, info = mc_deep.load_arguments(outdir)
    args["randomize_reset"] = randomize_start
    args["phi"] = 0
    
    # Load agents
    n_runs = 4
    model_names = [f"{outdir}models/200000_finish_{i}" for i in range(1, n_runs + 1)]
    agents = []
    env_function = mc_deep.get_env_function()
    vec_env = mc_deep.setup_batch_env(args, env_function, num_envs=info["num_envs"])
    
    for model_name in model_names:
        agents.append(mc_deep.load_agent(mc_deep.setup_ddqn_agent(vec_env, info, gpu), model_name))
    
    # Find best model
    n_test = 100
    mean_values_ddqn = []
    for idx in range(len(agents)):
        Q_t, X_t, V_t = mc_deep.sample_strategies(agents[idx], env_function, args, info, n_test)
        mean_value = np.mean([episode[-1] for episode in V_t])
        mean_values_ddqn.append(mean_value)
    
    best_idx_ddqn = np.argmax(mean_values_ddqn)
    print(f"Best DDQN model: index {best_idx_ddqn} with mean final value = {mean_values_ddqn[best_idx_ddqn]:.4f}")
    
    # Simulate single run with best agent
    seed = 42
    data_ddqn_best = simulate_single_run_ddqn(agents[best_idx_ddqn], env_function, args, info, seed=seed)
    
    # Plot the results
    plot_single_run(data_ddqn_best, title="DDQN Best Run - Single Run")
    
    return data_ddqn_best


def example_ddqn_mean_strategy():
    """
    Example: Plot a single run for DDQN mean strategy.
    """
    print("\n" + "=" * 80)
    print("EXAMPLE 4: DDQN Mean Strategy")
    print("=" * 80)
    
    # Load DDQN models
    outdir = "/home/xinzeng/cs238/code/mc_model/results/mc_model_deep/"
    randomize_start = True
    gpu = -1
    
    args, info = mc_deep.load_arguments(outdir)
    args["randomize_reset"] = randomize_start
    args["phi"] = 0
    
    # Load agents
    n_runs = 4
    model_names = [f"{outdir}models/200000_finish_{i}" for i in range(1, n_runs + 1)]
    agents = []
    env_function = mc_deep.get_env_function()
    vec_env = mc_deep.setup_batch_env(args, env_function, num_envs=info["num_envs"])
    
    for model_name in model_names:
        agents.append(mc_deep.load_agent(mc_deep.setup_ddqn_agent(vec_env, info, gpu), model_name))
    
    # Simulate single run with mean strategy
    seed = 42
    data_ddqn_mean = simulate_single_run_ddqn_mean(agents, env_function, args, info, seed=seed)
    
    # Plot the results
    plot_single_run(data_ddqn_mean, title="DDQN Mean Strategy - Single Run")
    
    return data_ddqn_mean


def example_compare_models(q_table_file=None, ddqn_model_path=None, q_learning_folder=None, ddqn_folder=None, market_replay_dir=None, output_images_dir=None, seed=42):
    """
    Example: Compare Q-learning and DDQN models using the same seed.
    
    By default, uses the best models: Q-learning model 4 and DDQN model 200000_finish_4.
    
    Parameters
    ----------
    q_table_file : str, optional
        Direct path to Q-table .pkl file. If not provided, defaults to model 4 (best Q-learning model).
        Example: '/path/to/Q_file.pkl'
    ddqn_model_path : str, optional
        Direct path to DDQN model directory. If not provided, defaults to 200000_finish_4 (best DDQN model).
        Example: '/path/to/models/200000_finish_4'
    q_learning_folder : str, optional
        Path to Q-learning model folder containing parameters.txt
        (default: uses DEFAULT_Q_LEARNING_FOLDER)
    ddqn_folder : str, optional
        Path to DDQN/deep learning model folder containing arguments.pkl
        (default: uses DEFAULT_DDQN_FOLDER)
    market_replay_dir : str, optional
        Directory path for market replay recordings
        (default: uses DEFAULT_MARKET_REPLAY_DIR)
    output_images_dir : str, optional
        Directory path for output images
        (default: uses DEFAULT_OUTPUT_IMAGES_DIR)
    seed : int, optional
        Random seed for market conditions. Controls order arrivals, cancellations,
        market orders, and order book initialization. Different seeds create different
        market scenarios. (default: 42)
    """
    print("\n" + "=" * 80)
    print(f"EXAMPLE 5: Compare Models (Seed = {seed})")
    print("=" * 80)
    
    # Set defaults and infer paths
    # Default to model 4 (the best Q-learning model) if q_table_file not provided
    if q_table_file is None:
        if q_learning_folder is None:
            q_learning_folder = DEFAULT_Q_LEARNING_FOLDER
        # Find model 4 file in the folder
        q_table_file = os.path.join(q_learning_folder, "Q_dt1_T100_num_time_buckets100_kappa3_num_levels10_default_order_size5_max_quote_depth5_n30000_4.pkl")
        if not os.path.exists(q_table_file):
            # Try to find any file ending with _4.pkl
            import glob
            pattern = os.path.join(q_learning_folder, "*_4.pkl")
            matches = glob.glob(pattern)
            if matches:
                q_table_file = matches[0]
            else:
                raise ValueError(f"Could not find model 4 Q-table file in {q_learning_folder}. Please provide q_table_file explicitly.")
        print(f"Using default best Q-learning model (model 4): {os.path.basename(q_table_file)}")
    else:
        # Infer q_learning_folder from q_table_file if not provided
        if q_learning_folder is None:
            q_learning_folder = os.path.dirname(q_table_file)
    
    # Default to 200000_finish_4 (the best DDQN model) if ddqn_model_path not provided
    if ddqn_model_path is None:
        if ddqn_folder is None:
            ddqn_folder = DEFAULT_DDQN_FOLDER
        ddqn_model_path = os.path.join(ddqn_folder, "models", "200000_finish_4")
        print(f"Using default best DDQN model (200000_finish_4): {ddqn_model_path}")
    else:
        # Infer ddqn_folder from ddqn_model_path if not provided
        if ddqn_folder is None:
            ddqn_folder = os.path.dirname(os.path.dirname(ddqn_model_path))  # Go up from models/200000_finish_4
            if not os.path.exists(os.path.join(ddqn_folder, "arguments.pkl")):
                ddqn_folder = DEFAULT_DDQN_FOLDER
    
    if ddqn_folder is None:
        ddqn_folder = DEFAULT_DDQN_FOLDER
    
    if market_replay_dir is None:
        market_replay_dir = DEFAULT_MARKET_REPLAY_DIR
    if output_images_dir is None:
        output_images_dir = DEFAULT_OUTPUT_IMAGES_DIR
    
    try:
        print(f"Using seed = {seed} for market conditions")
        
        # Load Q-learning model
        print(f"Loading Q-learning model from: {q_table_file}")
        q_table_folder = os.path.dirname(q_table_file)
        q_table_filename = os.path.splitext(os.path.basename(q_table_file))[0]
        
        # Load parameters from folder
        args_q = mc_q.get_args_from_txt(q_learning_folder)
        incompatible_params = ['reward_scale']
        args_q = {k: v for k, v in args_q.items() if k not in incompatible_params}
        
        # Load single Q-table
        Q_table, _, _, _, _, _ = load_Q(q_table_filename, folder_mode=True, folder_name=q_table_folder)
        
        # Load DDQN model
        print(f"Loading DDQN model from: {ddqn_model_path}")
        args_ddqn, info = mc_deep.load_arguments(ddqn_folder)
        args_ddqn["randomize_reset"] = False
        args_ddqn["phi"] = 0
        
        env_function = mc_deep.get_env_function()
        vec_env = mc_deep.setup_batch_env(args_ddqn, env_function, num_envs=info["num_envs"])
        agent = mc_deep.load_agent(mc_deep.setup_ddqn_agent(vec_env, info, -1), ddqn_model_path)
        
        # Ensure both models use the exact same market instance
        args_q['randomize_reset'] = False

        # Prepare / load recorded market instance so both agents share identical events
        recordings_dir = market_replay_dir
        os.makedirs(recordings_dir, exist_ok=True)
        recording_path = os.path.join(recordings_dir, f"market_instance_seed{seed}.pkl")

        if os.path.exists(recording_path):
            print(f"Loading recorded market instance from {recording_path}")
            recording = load_market_instance(recording_path)
        else:
            print("Recording market instance (neutral policy)...")
            recording = record_market_instance(args_q, seed=seed, save_path=recording_path)
            print(f"Recorded market instance saved to {recording_path}")

        market_records = recording["records"]
        print(f"Market replay contains {len(market_records)} steps.")

        # Simulate runs with replayed events
        print("Simulating Q-learning run (shared market instance)...")
        data_q = simulate_single_run_qlearning(
            Q_table,
            args_q,
            seed=seed,
            ensure_deterministic=True,
            replay_data=market_records,
        )
        print("Simulating DDQN run (shared market instance)...")
        data_ddqn = simulate_single_run_ddqn(
            agent,
            env_function,
            args_ddqn,
            info,
            seed=seed,
            ensure_deterministic=True,
            replay_data=market_records,
        )
        
        # Verify that both models saw the same market mid prices (at least initially)
        # Note: Prices may diverge later due to different MM actions affecting the order book
        min_len = min(len(data_q['mid_prices']), len(data_ddqn['mid_prices']))
        if min_len > 0:
            mid_price_diff = np.abs(data_q['mid_prices'][:min_len] - data_ddqn['mid_prices'][:min_len])
            max_diff = np.max(mid_price_diff)
            print(f"Maximum mid price difference: {max_diff:.6f} (should be small if same market instance)")
            if max_diff > 1e-3:
                print("Warning: Mid prices differ significantly - models may not be using the same market instance")
        
        # Compare models
        print("Generating comparison plot...")
        models_data = [data_q, data_ddqn]
        labels = ["Q-Learning", "DDQN"]
        
        # Save plot to file with seed in filename
        output_dir = output_images_dir
        os.makedirs(output_dir, exist_ok=True)
        q_model_name = os.path.splitext(os.path.basename(q_table_file))[0]
        ddqn_model_name = os.path.basename(ddqn_model_path)
        save_path = os.path.join(output_dir, f"model_comparison_seed{seed}_{q_model_name}_vs_{ddqn_model_name}.png")
        
        compare_models_same_seed(models_data, labels, 
                                title="Q-Learning vs DDQN Comparison (Same Seed)",
                                save_path=save_path)
        print(f"Comparison complete! Figure saved to {save_path}")
        
    except Exception as e:
        print(f"ERROR in example_compare_models: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()


def example_compare_multiple_runs():
    """
    Example: Compare multiple runs of the same model type.
    """
    print("\n" + "=" * 80)
    print("EXAMPLE 6: Compare Multiple Q-Learning Runs")
    print("=" * 80)
    
    seed = 42
    
    # Load Q-learning models
    folder_name = "/home/xinzeng/cs238/code/mc_model/results/mc_model"
    args = mc_q.get_args_from_txt(folder_name)
    incompatible_params = ['reward_scale']
    args = {k: v for k, v in args.items() if k not in incompatible_params}
    
    n_runs = 4
    n_train = 3000
    file_names = mc_q.args_to_file_names(args, n_runs=n_runs, n=n_train)
    Q_mean, Q_tables = mc_q.calculate_mean_Q(file_names, folder_mode=True, folder_name=folder_name)
    
    # Simulate multiple runs with same seed
    data_runs = []
    labels_runs = []
    for idx in range(min(4, len(Q_tables))):
        data = simulate_single_run_qlearning(Q_tables[idx], args, seed=seed)
        data_runs.append(data)
        labels_runs.append(f"Q-Learning Run {idx+1}")
    
    # Compare runs
    compare_models_same_seed(data_runs, labels_runs, 
                            title="Q-Learning: Different Training Runs (Same Test Seed)")


if __name__ == "__main__":
    """
    Run examples. Uncomment the examples you want to run.
    
    By default, uses the best models: Q-learning model 4 and DDQN model 200000_finish_4.
    
    Command-line arguments:
        --q-table-file: Direct path to Q-table .pkl file (optional, defaults to model 4 - the best Q-learning model)
        --ddqn-model-path: Direct path to DDQN model directory (optional, defaults to 200000_finish_4 - the best DDQN model)
        --q-learning-folder: Path to Q-learning model folder containing parameters.txt (optional, defaults to DEFAULT_Q_LEARNING_FOLDER)
        --ddqn-folder: Path to DDQN/deep learning model folder containing arguments.pkl (optional, defaults to DEFAULT_DDQN_FOLDER)
        --market-replay-dir: Directory for market replay recordings (default: DEFAULT_MARKET_REPLAY_DIR)
        --output-images-dir: Directory for output images (default: DEFAULT_OUTPUT_IMAGES_DIR)
        --seed: Random seed for market conditions. Controls order arrivals, cancellations, market orders, and order book initialization. Different seeds create different market scenarios. (default: 42)
    
    Example usage:
        # Use defaults (best models: Q-learning model 4 and DDQN 200000_finish_4)
        python compare_models.py
        
        # Compare specific models
        python compare_models.py --q-table-file /path/to/Q_file.pkl --ddqn-model-path /path/to/models/200000_finish_4
        
        # Change seed
        python compare_models.py --seed 123
    """
    
    # Parse command-line arguments
    args = parse_arguments()
    
    # Example 1: Q-Learning single run
    # example_qlearning_single_run()
    
    # Example 2: Q-Learning best run
    # example_qlearning_best_run()
    
    # Example 3: DDQN single run
    # example_ddqn_single_run()
    
    # Example 4: DDQN mean strategy
    # example_ddqn_mean_strategy()
    
    # Example 5: Compare models (with configurable paths)
    example_compare_models(
        q_table_file=args.q_table_file,
        ddqn_model_path=args.ddqn_model_path,
        q_learning_folder=args.q_learning_folder,
        ddqn_folder=args.ddqn_folder,
        market_replay_dir=args.market_replay_dir,
        output_images_dir=args.output_images_dir,
        seed=args.seed
    )
    
    # Example 6: Compare multiple runs
    # example_compare_multiple_runs()
    
 

