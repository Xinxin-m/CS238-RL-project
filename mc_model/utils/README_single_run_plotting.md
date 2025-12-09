# Single Run Plotting Functions

This module provides functions for visualizing and comparing single simulation runs for Q-learning and DDQN models.

## Functions

### `simulate_single_run_qlearning(Q_tab, args, seed=None)`
Simulates a single run using a Q-learning model and returns tracking data.

**Parameters:**
- `Q_tab`: Q-table dictionary (from `calculate_mean_Q` or individual Q-table)
- `args`: Environment arguments dictionary (will be automatically filtered to remove incompatible parameters like `reward_scale`)
- `seed`: Optional random seed for reproducibility

**Returns:**
- Dictionary containing:
  - `Q_t`: inventory process
  - `X_t`: cash process
  - `V_t`: value process (X_t + H_t)
  - `bid_prices`: absolute bid prices quoted
  - `ask_prices`: absolute ask prices quoted
  - `bid_depths`: bid depths (ticks from best bid)
  - `ask_depths`: ask depths (ticks from best ask)
  - `mid_prices`: mid prices at each step
  - `times`: time steps

### `simulate_single_run_ddqn(agent, env_function, args, info, seed=None)`
Simulates a single run using a DDQN agent.

**Parameters:**
- `agent`: DDQN agent object
- `env_function`: Function to create environment (from `mc_deep.get_env_function()`)
- `args`: Environment arguments dictionary
- `info`: Additional info dictionary (from `mc_deep.load_arguments()`)
- `seed`: Optional random seed for reproducibility

**Returns:**
- Same data dictionary format as `simulate_single_run_qlearning`

### `simulate_single_run_ddqn_mean(agents, env_function, args, info, seed=None)`
Simulates a single run using DDQN mean strategy (averaging actions across multiple agents).

**Parameters:**
- `agents`: List of DDQN agents
- `env_function`: Function to create environment
- `args`: Environment arguments dictionary
- `info`: Additional info dictionary
- `seed`: Optional random seed for reproducibility

**Returns:**
- Same data dictionary format as `simulate_single_run_qlearning`

### `plot_single_run(data, title="Single Run Simulation", figsize=(20, 12), save_path=None)`
Plots a comprehensive view of a single simulation run.

**Parameters:**
- `data`: Data dictionary from `simulate_single_run_*` functions
- `title`: Title for the figure
- `figsize`: Figure size tuple
- `save_path`: Optional path to save the figure

**Plots:**
- Inventory process (Q_t)
- Cash process (X_t)
- Value process (V_t)
- Bid/Ask prices
- Bid/Ask depths
- Market spread

### `compare_models_same_seed(models_data, labels, title="Model Comparison", figsize=(20, 12), save_path=None)`
Compare multiple models using the same random seed for fair comparison.

**Parameters:**
- `models_data`: List of data dictionaries from `simulate_single_run_*` functions
- `labels`: List of labels for each model
- `title`: Title for the figure
- `figsize`: Figure size tuple
- `save_path`: Optional path to save the figure

**Plots:**
- Inventory comparison
- Value process comparison
- Bid/Ask prices comparison
- Depths comparison

### `compute_performance_metrics(data)`
Compute various performance metrics for a single run.

**Parameters:**
- `data`: Data dictionary from `simulate_single_run_*` functions

**Returns:**
- Dictionary of performance metrics:
  - `final_value`: Final value (V_t[-1])
  - `final_cash`: Final cash (X_t[-1])
  - `final_inventory`: Final inventory (Q_t[-1])
  - `avg_abs_inventory`: Average absolute inventory
  - `max_inventory`: Maximum inventory
  - `min_inventory`: Minimum inventory
  - `max_value`: Maximum value
  - `min_value`: Minimum value
  - `value_std`: Value standard deviation
  - `inventory_volatility`: Inventory volatility
  - `avg_spread`: Average market spread
  - `avg_bid_depth`: Average bid depth
  - `avg_ask_depth`: Average ask depth

## Usage Examples

### Example 1: Q-Learning Single Run

```python
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), '..', '..')))

from mc_model.evaluation import mc_model_evaluation as mc_q
from mc_model.utils.single_run_plotting import (
    simulate_single_run_qlearning,
    plot_single_run,
    compute_performance_metrics
)

# Load Q-learning model
folder_name = "/path/to/results/mc_model"
args = mc_q.get_args_from_txt(folder_name)

# Filter out incompatible parameters (e.g., reward_scale)
incompatible_params = ['reward_scale']
args = {k: v for k, v in args.items() if k not in incompatible_params}

# Load Q-tables
n_runs = 4
n_train = 3000
file_names = mc_q.args_to_file_names(args, n_runs=n_runs, n=n_train)
Q_mean, Q_tables = mc_q.calculate_mean_Q(file_names, folder_mode=True, folder_name=folder_name)

# Simulate and plot
seed = 42
data = simulate_single_run_qlearning(Q_mean, args, seed=seed)
plot_single_run(data, title="Q-Learning Mean Strategy - Single Run")

# Compute metrics
metrics = compute_performance_metrics(data)
print("Performance Metrics:")
for key, value in metrics.items():
    print(f"  {key}: {value:.4f}")
```

### Example 2: DDQN Single Run

```python
from mc_model.training import deep_rl_batch as mc_deep
from mc_model.utils.single_run_plotting import (
    simulate_single_run_ddqn,
    plot_single_run
)

# Load DDQN model
outdir = "/path/to/results/mc_model_deep/"
args, info = mc_deep.load_arguments(outdir)
args["randomize_reset"] = True
args["phi"] = 0

# Load agent
env_function = mc_deep.get_env_function()
vec_env = mc_deep.setup_batch_env(args, env_function, num_envs=info["num_envs"])
agent = mc_deep.load_agent(
    mc_deep.setup_ddqn_agent(vec_env, info, gpu=-1), 
    f"{outdir}models/200000_finish_1"
)

# Simulate and plot
seed = 42
data = simulate_single_run_ddqn(agent, env_function, args, info, seed=seed)
plot_single_run(data, title="DDQN - Single Run")
```

### Example 3: Compare Models

```python
from mc_model.utils.single_run_plotting import compare_models_same_seed

# Simulate runs with same seed
seed = 42
data_q = simulate_single_run_qlearning(Q_tables[0], args_q, seed=seed)
data_ddqn = simulate_single_run_ddqn(agent, env_function, args_ddqn, info, seed=seed)

# Compare
models_data = [data_q, data_ddqn]
labels = ["Q-Learning", "DDQN"]
compare_models_same_seed(models_data, labels, title="Q-Learning vs DDQN")
```

### Example 4: DDQN Mean Strategy

```python
from mc_model.utils.single_run_plotting import simulate_single_run_ddqn_mean

# Load multiple agents
agents = [agent1, agent2, agent3, agent4]

# Simulate with mean strategy
data = simulate_single_run_ddqn_mean(agents, env_function, args, info, seed=42)
plot_single_run(data, title="DDQN Mean Strategy")
```

## Important Notes

1. **Parameter Filtering**: The `simulate_single_run_qlearning` function automatically filters out incompatible parameters (like `reward_scale`) that are used for DDQN but not accepted by `MonteCarloEnv`. However, it's good practice to filter `args` before passing it to avoid any issues.

2. **Seed Reproducibility**: Always use the same seed when comparing models to ensure fair comparison. The seed affects both the environment initialization and random number generation.

3. **Data Format**: All simulation functions return the same data dictionary format, making it easy to compare different model types.

4. **Performance Metrics**: Use `compute_performance_metrics()` to get quantitative comparisons between models.

## See Also

- `single_run_plotting_example.py`: Complete working examples
- `mc_model_evaluation.py`: Functions for loading Q-learning models
- `deep_rl_batch.py`: Functions for loading DDQN models


