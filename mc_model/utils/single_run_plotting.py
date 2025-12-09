"""
Functions for plotting single simulation runs for Q-learning and DDQN models.
Includes inventory levels, bid/ask prices, cash, and value processes.
"""

import numpy as np
import matplotlib.pyplot as plt
from mc_model.evaluation import mc_model_evaluation as mc_q
from mc_model.utils.market_replay import SimulationReplayer


def filter_args_for_monte_carlo_env(args):
    """
    Filter out parameters that MonteCarloEnv doesn't accept.
    
    Parameters
    ----------
    args : dict
        Dictionary of arguments
        
    Returns
    -------
    filtered_args : dict
        Dictionary with incompatible parameters removed
    """
    # MonteCarloEnv accepts: num_levels, include_spread_levels, max_quote_depth, 
    # num_inv_buckets, T, dt, mm_priority, num_time_buckets, kappa, phi, 
    # pre_run_on_start, pre_run_iterations, MO_action, debug, randomize_reset, 
    # default_order_size, t_0
    incompatible_params = ['reward_scale']  # Add other incompatible params if needed
    return {k: v for k, v in args.items() if k not in incompatible_params}


def record_market_prices(args, seed=None):
    """
    Record market mid prices from a reference environment run.
    This ensures both models can be compared on the exact same market instance.
    
    Parameters
    ----------
    args : dict
        Environment arguments
    seed : int, optional
        Random seed for reproducibility
        
    Returns
    -------
    market_prices : dict
        Dictionary containing recorded market prices and times
    """
    if seed is not None:
        np.random.seed(seed)
        import random
        random.seed(seed)
    
    filtered_args = filter_args_for_monte_carlo_env(args).copy()
    filtered_args['randomize_reset'] = False
    
    # Create environment and record market prices
    env = mc_q.MonteCarloEnv(**filtered_args, debug=False)
    env.reset(randomized=False)
    
    mid_prices = []
    times = [0]
    
    # Record market prices by taking neutral actions (middle depth)
    max_quote_depth = args.get("max_quote_depth", 5)
    neutral_bid_depth = max_quote_depth // 2 + 1
    neutral_ask_depth = max_quote_depth // 2 + 1
    
    while env.t < env.T:
        # Get market mid price before any action
        mid_price = (env.mc_model.ob.bid + env.mc_model.ob.ask) / 2
        mid_prices.append(mid_price)
        times.append(env.t)
        
        # Take neutral action to advance time
        action_dict = mc_q.tuple_action_to_dict((neutral_bid_depth, neutral_ask_depth, 0))
        env.step(action_dict)
    
    return {
        'mid_prices': np.array(mid_prices),
        'times': np.array(times)
    }


def simulate_single_run_qlearning(
    Q_tab,
    args,
    seed=None,
    return_data=False,
    ensure_deterministic=True,
    replay_data=None,
):
    """
    Simulates a single run using a Q-learning model and tracks all relevant data.
    
    Parameters
    ----------
    Q_tab : dict
        Q-table dictionary
    args : dict
        Environment arguments
    seed : int, optional
        Random seed for reproducibility
    return_data : bool
        If True, returns the data dictionary instead of just running
    ensure_deterministic : bool
        If True, ensures deterministic market events by setting randomize_reset=False
    replay_data : list, optional
        Recorded market events to replay so multiple agents share the exact
        same sequence of arrivals.
        
    Returns
    -------
    data : dict
        Dictionary containing:
        - Q_t: inventory process
        - X_t: cash process
        - V_t: value process (X_t + H_t)
        - bid_prices: absolute bid prices quoted
        - ask_prices: absolute ask prices quoted
        - bid_depths: bid depths (ticks from best bid)
        - ask_depths: ask depths (ticks from best ask)
        - mid_prices: mid prices at each step
        - times: time steps
    """
    if seed is not None:
        np.random.seed(seed)
        import random
        random.seed(seed)
    
    # Filter out incompatible parameters (e.g., reward_scale for DDQN)
    filtered_args = filter_args_for_monte_carlo_env(args).copy()
    # Ensure deterministic market by disabling random reset
    if ensure_deterministic:
        filtered_args['randomize_reset'] = False
    env = mc_q.MonteCarloEnv(**filtered_args, debug=False)
    env.reset(randomized=False)

    replayer = None
    if replay_data is not None:
        replayer = SimulationReplayer(replay_data)
        replayer.attach(env.mc_model)
    
    # Initialize tracking arrays
    q_t = [0]
    x_t = [0]
    v_t = [0]
    bid_prices = []
    ask_prices = []
    bid_depths = []
    ask_depths = []
    mid_prices = []
    times = [0]
    
    while env.t < env.T:
        state = env.state()
        action = np.unravel_index(Q_tab[state].argmax(), Q_tab[state].shape)
        action_dict = mc_q.tuple_action_to_dict(action)
        
        # Get market prices before step
        mid_price = (env.mc_model.ob.bid + env.mc_model.ob.ask) / 2
        
        # Take step
        env.step(action_dict)
        
        # Record data
        q_t.append(env.Q_t)
        x_t.append(env.X_t)
        v_t.append(env.X_t + env.H_t)
        times.append(env.t)
        
        # Record bid/ask prices (absolute levels)
        if hasattr(env, 'quotes_absolute_level') and env.quotes_absolute_level:
            bid_prices.append(env.quotes_absolute_level.get("bid", np.nan))
            ask_prices.append(env.quotes_absolute_level.get("ask", np.nan))
        else:
            bid_prices.append(np.nan)
            ask_prices.append(np.nan)
        
        # Record depths (from action)
        bid_depths.append(action_dict["depths"][0])
        ask_depths.append(action_dict["depths"][1])
        mid_prices.append(mid_price)
    
    data = {
        'Q_t': np.array(q_t),
        'X_t': np.array(x_t),
        'V_t': np.array(v_t),
        'bid_prices': np.array(bid_prices),
        'ask_prices': np.array(ask_prices),
        'bid_depths': np.array(bid_depths),
        'ask_depths': np.array(ask_depths),
        'mid_prices': np.array(mid_prices),
        'times': np.array(times)
    }
    
    if replayer:
        replayer.detach(env.mc_model)

    return data


def simulate_single_run_ddqn(
    agent,
    env_function,
    args,
    info,
    seed=None,
    return_data=False,
    ensure_deterministic=True,
    replay_data=None,
):
    """
    Simulates a single run using a DDQN agent and tracks all relevant data.
    
    Parameters
    ----------
    agent : object
        DDQN agent
    env_function : function
        Function to create environment
    args : dict
        Environment arguments
    info : dict
        Additional info dictionary
    seed : int, optional
        Random seed for reproducibility
    return_data : bool
        If True, returns the data dictionary instead of just running
    ensure_deterministic : bool
        If True, ensures deterministic market events by setting randomize_reset=False
    replay_data : list, optional
        Recorded market events shared with other agents.
        
    Returns
    -------
    data : dict
        Dictionary containing:
        - Q_t: inventory process
        - X_t: cash process
        - V_t: value process (X_t + H_t)
        - bid_prices: absolute bid prices quoted
        - ask_prices: absolute ask prices quoted
        - bid_depths: bid depths (ticks from best bid)
        - ask_depths: ask depths (ticks from best ask)
        - mid_prices: mid prices at each step
        - times: time steps
    """
    if seed is not None:
        np.random.seed(seed)
        import random
        random.seed(seed)
    
    # Ensure deterministic market by disabling random reset
    args_copy = args.copy()
    if ensure_deterministic:
        args_copy['randomize_reset'] = False
    
    env = env_function(args_copy)
    state = env.reset()

    replayer = None
    if replay_data is not None:
        replayer = SimulationReplayer(replay_data)
        replayer.attach(env.mc_model)
    
    # Initialize tracking arrays
    q_t = [0]
    x_t = [0]
    v_t = [0]
    bid_prices = []
    ask_prices = []
    bid_depths = []
    ask_depths = []
    mid_prices = []
    times = [0]
    
    max_quote_depth = args.get("max_quote_depth", 5)
    
    with agent.eval_mode():
        while env.t < env.T:
            # Get market prices before step
            mid_price = (env.mc_model.ob.bid + env.mc_model.ob.ask) / 2
            
            # Get action from agent
            action = agent.act(state)
            
            # Convert action to depths (DDQN uses integer encoding)
            mm_bid_depth = int(action / max_quote_depth) + 1
            mm_ask_depth = action % max_quote_depth + 1
            
            # Take step
            state, reward, done, _ = env.step(action)
            
            # Record data after step (environment has updated Q_t, X_t, H_t)
            q_t.append(env.Q_t)
            x_t.append(env.X_t)
            v_t.append(env.X_t + env.H_t)
            times.append(env.t)
            
            # Record bid/ask prices (absolute levels)
            if hasattr(env, 'quotes_absolute_level') and env.quotes_absolute_level:
                bid_prices.append(env.quotes_absolute_level.get("bid", np.nan))
                ask_prices.append(env.quotes_absolute_level.get("ask", np.nan))
            else:
                bid_prices.append(np.nan)
                ask_prices.append(np.nan)
            
            # Record depths
            bid_depths.append(mm_bid_depth)
            ask_depths.append(mm_ask_depth)
            mid_prices.append(mid_price)
            
            if done:
                break
    
    data = {
        'Q_t': np.array(q_t),
        'X_t': np.array(x_t),
        'V_t': np.array(v_t),
        'bid_prices': np.array(bid_prices),
        'ask_prices': np.array(ask_prices),
        'bid_depths': np.array(bid_depths),
        'ask_depths': np.array(ask_depths),
        'mid_prices': np.array(mid_prices),
        'times': np.array(times)
    }

    if replayer:
        replayer.detach(env.mc_model)
    
    return data


def simulate_single_run_ddqn_mean(agents, env_function, args, info, seed=None):
    """
    Simulates a single run using DDQN mean strategy (averaging actions across agents).
    
    Parameters
    ----------
    agents : list
        List of DDQN agents
    env_function : function
        Function to create environment
    args : dict
        Environment arguments
    info : dict
        Additional info dictionary
    seed : int, optional
        Random seed for reproducibility
        
    Returns
    -------
    data : dict
        Dictionary containing simulation data (same format as simulate_single_run_ddqn)
    """
    if seed is not None:
        np.random.seed(seed)
        import random
        random.seed(seed)
    
    env = env_function(args)
    state = env.reset()
    
    # Initialize tracking arrays
    q_t = [0]
    x_t = [0]
    v_t = [0]
    bid_prices = []
    ask_prices = []
    bid_depths = []
    ask_depths = []
    mid_prices = []
    times = [0]
    
    max_quote_depth = args.get("max_quote_depth", 5)
    
    # Import mean_opt_action
    from mc_model.training.deep_rl_batch import mean_opt_action
    
    while env.t < env.T:
        # Get market prices before step
        mid_price = (env.mc_model.ob.bid + env.mc_model.ob.ask) / 2
        
        # Get mean action across all agents
        action = mean_opt_action([[state]], agents, batch=False)
        
        # Convert action to depths
        mm_bid_depth = int(action / max_quote_depth) + 1
        mm_ask_depth = action % max_quote_depth + 1
        
        # Take step
        state, reward, done, _ = env.step(action)
        
        # Record data after step (environment has updated Q_t, X_t, H_t)
        q_t.append(env.Q_t)
        x_t.append(env.X_t)
        v_t.append(env.X_t + env.H_t)
        times.append(env.t)
        
        # Record bid/ask prices (absolute levels)
        if hasattr(env, 'quotes_absolute_level') and env.quotes_absolute_level:
            bid_prices.append(env.quotes_absolute_level.get("bid", np.nan))
            ask_prices.append(env.quotes_absolute_level.get("ask", np.nan))
        else:
            bid_prices.append(np.nan)
            ask_prices.append(np.nan)
        
        # Record depths
        bid_depths.append(mm_bid_depth)
        ask_depths.append(mm_ask_depth)
        mid_prices.append(mid_price)
        
        if done:
            break
    
    data = {
        'Q_t': np.array(q_t),
        'X_t': np.array(x_t),
        'V_t': np.array(v_t),
        'bid_prices': np.array(bid_prices),
        'ask_prices': np.array(ask_prices),
        'bid_depths': np.array(bid_depths),
        'ask_depths': np.array(ask_depths),
        'mid_prices': np.array(mid_prices),
        'times': np.array(times)
    }
    
    return data


def plot_single_run(data, title="Single Run Simulation", figsize=(20, 12), save_path=None):
    """
    Plots a comprehensive view of a single simulation run.
    
    Parameters
    ----------
    data : dict
        Data dictionary from simulate_single_run_qlearning or simulate_single_run_ddqn
    title : str
        Title for the figure
    figsize : tuple
        Figure size
    save_path : str, optional
        If provided, saves the figure to this path
    """
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
    
    # Inventory process
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(data['times'], data['Q_t'], 'b-', linewidth=1.5)
    ax1.set_xlabel('Time (t)')
    ax1.set_ylabel('Inventory ($Q_t$)')
    ax1.set_title('Inventory Process')
    ax1.grid(True, alpha=0.3)
    ax1.axhline(y=0, color='k', linestyle='--', alpha=0.3)
    
    # Cash process
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(data['times'], data['X_t'] / 100, 'g-', linewidth=1.5)
    ax2.set_xlabel('Time (t)')
    ax2.set_ylabel('Cash ($X_t$ / 100)')
    ax2.set_title('Cash Process')
    ax2.grid(True, alpha=0.3)
    
    # Value process
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(data['times'], data['V_t'] / 100, 'r-', linewidth=1.5)
    ax3.set_xlabel('Time (t)')
    ax3.set_ylabel('Value ($V_t$ / 100)')
    ax3.set_title('Value Process ($V_t = X_t + H_t$)')
    ax3.grid(True, alpha=0.3)
    
    # Bid and Ask Prices
    ax4 = fig.add_subplot(gs[1, 1])
    valid_mask = ~np.isnan(data['bid_prices']) & ~np.isnan(data['ask_prices'])
    if np.any(valid_mask):
        ax4.plot(data['times'][:-1][valid_mask], data['bid_prices'][valid_mask], 
                'b-', label='Bid Price', linewidth=1.5, alpha=0.7)
        ax4.plot(data['times'][:-1][valid_mask], data['ask_prices'][valid_mask], 
                'r-', label='Ask Price', linewidth=1.5, alpha=0.7)
        ax4.plot(data['times'][:-1][valid_mask], data['mid_prices'][valid_mask], 
                'k--', label='Mid Price', linewidth=1, alpha=0.5)
    ax4.set_xlabel('Time (t)')
    ax4.set_ylabel('Price Level')
    ax4.set_title('Bid/Ask Prices')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # Bid and Ask Depths
    ax5 = fig.add_subplot(gs[2, 0])
    ax5.plot(data['times'][:-1], data['bid_depths'], 'b-', label='Bid Depth', 
            linewidth=1.5, alpha=0.7, marker='o', markersize=2)
    ax5.plot(data['times'][:-1], data['ask_depths'], 'r-', label='Ask Depth', 
            linewidth=1.5, alpha=0.7, marker='s', markersize=2)
    ax5.set_xlabel('Time (t)')
    ax5.set_ylabel('Depth (ticks)')
    ax5.set_title('Bid/Ask Depths (Ticks from Best Bid/Ask)')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # Spread (ask - bid)
    ax6 = fig.add_subplot(gs[2, 1])
    if np.any(valid_mask):
        spread = data['ask_prices'][valid_mask] - data['bid_prices'][valid_mask]
        ax6.plot(data['times'][:-1][valid_mask], spread, 'purple', linewidth=1.5)
        ax6.set_xlabel('Time (t)')
        ax6.set_ylabel('Spread (ticks)')
        ax6.set_title('Market Spread')
        ax6.grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=16, y=0.995)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"Figure saved to {save_path}")
    else:
        plt.show()


def compare_models_same_seed(models_data, labels, title="Model Comparison (Same Seed)", 
                            figsize=(20, 12), save_path=None):
    """
    Compare multiple models using the same random seed.
    
    Parameters
    ----------
    models_data : list of dict
        List of data dictionaries from simulate_single_run functions
    labels : list of str
        Labels for each model
    title : str
        Title for the figure
    figsize : tuple
        Figure size
    save_path : str, optional
        If provided, saves the figure to this path
    """
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(models_data)))
    
    # Inventory comparison
    ax1 = fig.add_subplot(gs[0, 0])
    for data, label, color in zip(models_data, labels, colors):
        ax1.plot(data['times'], data['Q_t'], label=label, linewidth=1.5, color=color)
    ax1.set_xlabel('Time (t)')
    ax1.set_ylabel('Inventory ($Q_t$)')
    ax1.set_title('Inventory Process Comparison')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.axhline(y=0, color='k', linestyle='--', alpha=0.3)
    
    # Value comparison
    ax2 = fig.add_subplot(gs[0, 1])
    for data, label, color in zip(models_data, labels, colors):
        ax2.plot(data['times'], data['V_t'] / 100, label=label, linewidth=1.5, color=color)
    ax2.set_xlabel('Time (t)')
    ax2.set_ylabel('Value ($V_t$ / 100)')
    ax2.set_title('Value Process Comparison')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Bid/Ask prices comparison
    ax3 = fig.add_subplot(gs[1, 0])
    for data, label, color in zip(models_data, labels, colors):
        valid_mask = ~np.isnan(data['bid_prices']) & ~np.isnan(data['ask_prices'])
        if np.any(valid_mask):
            # Plot bid/ask prices in model's color
            ax3.plot(data['times'][:-1][valid_mask], data['bid_prices'][valid_mask], 
                    '--', label=f'{label} Bid', linewidth=1.5, color=color, alpha=0.8)
            ax3.plot(data['times'][:-1][valid_mask], data['ask_prices'][valid_mask], 
                    '-', label=f'{label} Ask', linewidth=1.5, color=color, alpha=0.8)
            # Plot mid price in orange
            # mid_prices has same length as bid_prices/ask_prices (one less than times)
            mid_valid_mask = ~np.isnan(data['mid_prices'])
            if np.any(mid_valid_mask):
                ax3.plot(data['times'][:-1][mid_valid_mask], data['mid_prices'][mid_valid_mask], 
                        '-', label=f'{label} Mid', linewidth=1.5, color='orange', alpha=0.7)
    ax3.set_xlabel('Time (t)')
    ax3.set_ylabel('Price Level')
    ax3.set_title('Bid/Ask Prices Comparison')
    ax3.legend(ncol=3, fontsize=8)
    ax3.grid(True, alpha=0.3)
    
    # Depths comparison
    ax4 = fig.add_subplot(gs[1, 1])
    for data, label, color in zip(models_data, labels, colors):
        # Use dots without connecting lines
        ax4.scatter(data['times'][:-1], data['bid_depths'], 
                   label=f'{label} Bid Depth', s=20, color=color, alpha=0.7, marker='o')
        ax4.scatter(data['times'][:-1], data['ask_depths'], 
                   label=f'{label} Ask Depth', s=20, color=color, alpha=0.7, marker='s')
    ax4.set_xlabel('Time (t)')
    ax4.set_ylabel('Depth (ticks)')
    ax4.set_title('Bid/Ask Depths Comparison')
    ax4.legend(ncol=2, fontsize=8)
    ax4.grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=16, y=0.995)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"Figure saved to {save_path}")
    else:
        plt.show()


def compute_performance_metrics(data):
    """
    Compute various performance metrics for a single run.
    
    Parameters
    ----------
    data : dict
        Data dictionary from simulate_single_run functions
        
    Returns
    -------
    metrics : dict
        Dictionary of performance metrics
    """
    metrics = {}
    
    # Final value
    metrics['final_value'] = data['V_t'][-1]
    metrics['final_cash'] = data['X_t'][-1]
    metrics['final_inventory'] = data['Q_t'][-1]
    
    # Average inventory (absolute)
    metrics['avg_abs_inventory'] = np.mean(np.abs(data['Q_t']))
    metrics['max_inventory'] = np.max(data['Q_t'])
    metrics['min_inventory'] = np.min(data['Q_t'])
    
    # Value statistics
    metrics['max_value'] = np.max(data['V_t'])
    metrics['min_value'] = np.min(data['V_t'])
    metrics['value_std'] = np.std(data['V_t'])
    
    # Inventory volatility
    if len(data['Q_t']) > 1:
        metrics['inventory_volatility'] = np.std(np.diff(data['Q_t']))
    
    # Average spread
    valid_mask = ~np.isnan(data['bid_prices']) & ~np.isnan(data['ask_prices'])
    if np.any(valid_mask):
        spreads = data['ask_prices'][valid_mask] - data['bid_prices'][valid_mask]
        metrics['avg_spread'] = np.mean(spreads)
        metrics['avg_bid_depth'] = np.mean(data['bid_depths'])
        metrics['avg_ask_depth'] = np.mean(data['ask_depths'])
    
    return metrics


def plot_strategy_comparison(Q_t_Q_mean, X_t_Q_mean, V_t_Q_mean,
                             Q_t_best, X_t_best, V_t_best,
                             Q_t_mean_DDQN, X_t_mean_DDQN, V_t_mean_DDQN,
                             Q_t_best_DDQN, X_t_best_DDQN, V_t_best_DDQN,
                             Q_t_constant, X_t_constant, V_t_constant,
                             Q_t_random, X_t_random, V_t_random,
                             figsize=(21, 7), save_path=None):
    """
    Plot the main strategy comparison showing Q_t, X_t, and V_t for all strategies.
    This matches the plots generated in the notebook (Cells 16 and 27).
    
    Parameters
    ----------
    Q_t_Q_mean, X_t_Q_mean, V_t_Q_mean : np.array
        Q-learning mean strategy trajectories
    Q_t_best, X_t_best, V_t_best : np.array
        Q-learning best run trajectories
    Q_t_mean_DDQN, X_t_mean_DDQN, V_t_mean_DDQN : np.array
        DDQN mean strategy trajectories
    Q_t_best_DDQN, X_t_best_DDQN, V_t_best_DDQN : np.array
        DDQN best run trajectories
    Q_t_constant, X_t_constant, V_t_constant : np.array
        Constant benchmark strategy trajectories
    Q_t_random, X_t_random, V_t_random : np.array
        Random benchmark strategy trajectories
    figsize : tuple
        Figure size
    save_path : str, optional
        If provided, saves the figure to this path
    """
    fig, (q_axis, x_axis, v_axis) = plt.subplots(1, 3, figsize=figsize)
    
    # Q-learning mean strategy
    q_axis.plot(Q_t_Q_mean, linestyle="-", color="k", label="Q-learning: mean strategy")
    x_axis.plot(X_t_Q_mean / 100, linestyle="-", color="k", label="Q-learning: mean strategy")
    v_axis.plot(V_t_Q_mean / 100, linestyle="-", color="k", label="Q-learning: mean strategy")
    
    # Q-learning best run
    q_axis.plot(Q_t_best, linestyle="--", color="k", label="Q-learning: best run")
    x_axis.plot(X_t_best / 100, linestyle="--", color="k", label="Q-learning: best run")
    v_axis.plot(V_t_best / 100, linestyle="--", color="k", label="Q-learning: best run")
    
    # DDQN mean strategy
    q_axis.plot(Q_t_mean_DDQN, linestyle="-", color="C1", label="DDQN: mean strategy")
    x_axis.plot(X_t_mean_DDQN / 100, linestyle="-", color="C1", label="DDQN: mean strategy")
    v_axis.plot(V_t_mean_DDQN / 100, linestyle="-", color="C1", label="DDQN: mean strategy")
    
    # DDQN best run
    q_axis.plot(Q_t_best_DDQN, linestyle="--", color="C1", label="DDQN: best run")
    x_axis.plot(X_t_best_DDQN / 100, linestyle="--", color="C1", label="DDQN: best run")
    v_axis.plot(V_t_best_DDQN / 100, linestyle="--", color="C1", label="DDQN: best run")
    
    # Constant benchmark
    q_axis.plot(Q_t_constant, linestyle="-", color="C4", label="Benchmark: constant")
    x_axis.plot(X_t_constant / 100, linestyle="-", color="C4", label="Benchmark: constant")
    v_axis.plot(V_t_constant / 100, linestyle="-", color="C4", label="Benchmark: constant")
    
    # Random benchmark
    q_axis.plot(Q_t_random, linestyle="--", color="C4", label="Benchmark: random")
    x_axis.plot(X_t_random / 100, linestyle="--", color="C4", label="Benchmark: random")
    v_axis.plot(V_t_random / 100, linestyle="--", color="C4", label="Benchmark: random")
    
    # Set titles and labels
    q_axis.set_title("The inventory process - $Q_t$")
    x_axis.set_title("The cash process - $X_t$")
    v_axis.set_title("The value process - $V_t$")
    
    q_axis.set_xlabel("t")
    q_axis.set_ylabel("$Q_t$")
    q_axis.get_yaxis().get_major_formatter().set_useOffset(False)
    
    x_axis.set_xlabel("t")
    x_axis.set_ylabel("$X_t$")
    x_axis.get_yaxis().get_major_formatter().set_useOffset(False)
    
    v_axis.set_xlabel("t")
    v_axis.set_ylabel("$V_t$")
    v_axis.get_yaxis().get_major_formatter().set_useOffset(False)
    
    q_axis.legend()
    x_axis.legend()
    v_axis.legend()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"Figure saved to {save_path}")
    else:
        plt.show()

