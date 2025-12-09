# Folder Structure

This repo’s code lives in `code/`. The repo root also contains `README.md`, `EVALUATION_OPTIMIZATION.md`, and `QUICK_FIX.md` alongside the `code/` folder.

```
code/
├── README.md
├── GUIDE.md
├── EVALUATION_OPTIMIZATION.md
├── QUICK_FIX.md
├── requirements.txt
├── FOLDER_STRUCTURE.md   # this file
├── images/               # shared diagrams for docs
├── rl-venv/              # optional local virtualenv (ready-made)
├── mc_model/             # Markov chain limit order book model
└── simple_model/         # Simplified probabilistic model
```

## mc_model (Markov chain model)
- `environments/`: LOB simulators and wrappers (`mc_environment.py`, `mc_environment_deep.py`, `mc_lob_simulation_class.py`) plus utilities under `lob_utils/` and seeded starts under `starts_database/`.
- `training/`: Entrypoints `train_q_learning.py` (tabular) and `train_deep_rl.py` (DDQN). Shared logic lives in `q_learning.py` and `deep_rl_batch.py`.
- `evaluation/`: `mc_model_evaluation.py` with benchmarking/plotting helpers used by training scripts.
- `utils/`: Plotting helpers, model comparison, market replay, checkpoint cleanup.
- `notebooks/`: Interactive DDQN and Q-learning experiments.
- `results/`: Run outputs (see “What training saves”). Current examples include `mc_model_30000`, `mc_deep_2`, and DDQN runs under `mc_model_deep/` such as `LH_ddqn`.

## simple_model (simplified probabilistic model)
- `environments/`: Environment for the simplified market-making model.
- `training/`: `simple_model_mm_q_learning.py` for tabular Q-learning.
- `evaluation/`: `simple_model_evaluation.py` for benchmarking/plots.
- `utils/`: Plotting helpers for rates and policies.
- `notebooks/`: Example notebooks for learning and strategy simulation.
- `results/`: Outputs from simple-model runs (e.g., `simple_model/spm_example/`).

## What training saves (outputs)
- **MC tabular Q-learning** (`mc_model/training/train_q_learning.py`):
  - Pickled Q-tables per run (`Q_dt..._n<episodes>_<run>.pkl`) containing state-action values plus training stats.
  - Plots: training curve (`results_graph.png`), benchmarking and different-run box plots, optimal bid/ask/market-order strategies (line + heatmaps), stability metrics.
  - Metadata: `parameters.txt`, `table_benchmarking`, `table_different_runs`.
  - Location: `code/mc_model/results/<folder_name>/`.
- **MC DDQN / Deep RL** (`mc_model/training/train_deep_rl.py`):
  - Models per run under `results/mc_model_deep/<folder_name>/model_folder/` with finish/best checkpoints (`model.pt`, `target_model.pt`, `optimizer.pt`) and `checkpoint_info_<run>.pkl`; deterministic traces in `market_replay_checkpoints/`.
  - Estimates per run in `estimates/estimate_<run>` (training stats).
  - Plots in `images/`: training graph, mean/all-run visualizations, action heatmaps, benchmarking/different-run box plots, stability/diversity heatmaps.
  - Metadata: `parameters.txt`, `arguments.pkl`, `file_names.pkl`, `table_benchmarking`, `table_different_runs`.
- **Simple-model tabular Q-learning** (`simple_model/training/simple_model_mm_q_learning.py`):
  - Pickled Q-tables per run under `results/simple_model/<folder_name>/`.
  - Saved parameters and training statistics (rewards, Q-zero traces). Plotting helpers in `simple_model/utils/plotting*.py` can produce heatmaps/strategy visuals from those artifacts.

## Where code lives (at a glance)
- Environments: `mc_model/environments/`, `simple_model/environments/`.
- Training scripts: `mc_model/training/`, `simple_model/training/`.
- Evaluation helpers: `mc_model/evaluation/`, `simple_model/evaluation/`.
- Plotting/utilities: `mc_model/utils/`, `simple_model/utils/`.
- Notebooks: `mc_model/notebooks/`, `simple_model/notebooks/`.

## How to use this repo
1) Set up Python deps from `code/` (once): `python -m venv rl-venv && source rl-venv/bin/activate && pip install -r requirements.txt` (or reuse the provided `rl-venv/`).
2) Run training from `code/`:
   - MC tabular: `python mc_model/training/train_q_learning.py`
   - MC DDQN: `python mc_model/training/train_deep_rl.py`
   - Simple-model tabular: `python simple_model/training/simple_model_mm_q_learning.py`
   Each script prints the run folder under `results/` and writes the artifacts listed above.
3) Evaluate/plot: MC training scripts call `mc_model/evaluation/mc_model_evaluation.py` automatically; you can also import it for custom plots. For the simple model, use the helpers in `simple_model/evaluation/` and `simple_model/utils/`.
4) Explore interactively: open the notebooks in each model’s `notebooks/` folder to inspect strategies and reproduce plots.
