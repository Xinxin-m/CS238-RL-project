import functools
import dill as pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os, time
from datetime import timedelta
import pfrl
from pfrl.experiments.evaluator import save_agent
from pfrl.utils.contexts import evaluating
from pfrl import explorers, replay_buffers, agents
import torch as th
from mc_model.environments.mc_environment_deep import *
import logging
from tabulate import tabulate
from mc_model.utils.market_replay import (
    record_market_instance, 
    load_market_instance,
    SimulationReplayer
)
from mc_model.utils.single_run_plotting import filter_args_for_monte_carlo_env
import mc_model.evaluation.mc_model_evaluation as mc_q
logger = logging.getLogger(__name__)

CENT_TO_DOLLAR = 100
'''
deep_rl_batch.py: Implements Deep RL (Double DQN)
train_multiple_agents_batch() - Trains multiple DDQN agents
evaluate_DDQN_batch() - Evaluates trained agents and generates plots
setup_ddqn_agent() - Creates DDQN agent with neural network
Helper functions for loading/saving models, evaluation, visualization
'''

# ========================================
# ===== SETUP AND TRAINING THE AGENT =====
# ========================================


class DoubleDQNBatch(agents.DoubleDQN):
    """DoubleDQN variant for batch training (get_q differs)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def get_q(self, obs, max_only=True):
        """Computes Q-values for observation. Returns max Q if max_only=True, else all Q-values."""
        with self.eval_mode():
            with th.no_grad(), evaluating(self.model):
                action_value = self._evaluate_model_and_update_recurrent_states(obs)
                if max_only:
                    q = action_value.max.cpu().detach().numpy().astype(float)
                else:
                    q = action_value.q_values.cpu().detach().numpy().astype(float)

            return q


def setup_ddqn_agent(env, info, gpu=-1):
    """Creates and returns DoubleDQN agent configured from info dict. gpu=-1 for CPU."""
    obs_size = env.observation_space.low.size
    hidden_size = info["hidden_size"]

    # ADVANCED
    q_func = th.nn.Sequential(
        th.nn.Linear(obs_size, hidden_size).double(),
        th.nn.ReLU(),
        th.nn.Linear(hidden_size, hidden_size).double(),
        th.nn.BatchNorm1d(hidden_size).double(),
        th.nn.ReLU(),
        th.nn.Linear(hidden_size, hidden_size).double(),
        th.nn.ReLU(),
        th.nn.Linear(hidden_size, hidden_size).double(),
        th.nn.BatchNorm1d(hidden_size).double(),
        th.nn.ReLU(),
        th.nn.Linear(hidden_size, env.action_space.n).double(),
        pfrl.q_functions.DiscreteActionValueHead(),
    )

    # STANDARD
    # q_func = th.nn.Sequential(
    #     th.nn.Linear(obs_size, hidden_size).double(),
    #     th.nn.ReLU(),
    #     th.nn.Linear(hidden_size, hidden_size).double(),
    #     th.nn.ReLU(),
    #     th.nn.Linear(hidden_size, env.action_space.n).double(),
    #     pfrl.q_functions.DiscreteActionValueHead(),
    # )

    # Use epsilon-greedy for exploration
    explorer = explorers.LinearDecayEpsilonGreedy(
        info["exploration_initial_eps"],
        info["exploration_final_eps"],
        info["exploration_fraction"] * info["n_train"],
        env.action_space.sample,
    )

    opt = th.optim.Adam(
        q_func.parameters(), lr=info["learning_rate_dqn"], weight_decay=0.0
    )
    rbuf = replay_buffers.ReplayBuffer(info["buffer_size"])

    agent = DoubleDQNBatch(
        q_func,
        opt,
        rbuf,
        gpu=gpu,
        gamma=1,
        explorer=explorer,
        replay_start_size=info["replay_start_size"],
        target_update_interval=info["target_update_interval"],
        minibatch_size=info["minibatch_size"],
        update_interval=info["update_interval"],
    )

    return agent


def train_pfrl_agent_batch(
    agent,
    env,
    sample_env,
    info,
    outdir,
    args,
    checkpoint_freq=None,
    step_offset=0,
    step_hooks=(),
    suffix="",
    threshold=1e6,
    print_freq=5,
):
    """
    Trains PFRL agent using batch environment.

    Parameters
    ----------
    threshold : float
        Interrupt training if Q-values exceed this
    print_freq : int
        Print progress every print_freq fraction of steps

    Returns
    -------
    t_estimate, q_estimate, r_estimate, loss : arrays
        Training statistics over time
    """
    num_envs = env.num_envs

    log_interval = info["log_interval"]
    num_estimate = (
        info["num_estimate"] if sample_env.randomize_reset else 1
    )  # if it doesnt randomize it's useless
    steps = info["n_train"]

    assert (sample_env.T / sample_env.dt) * num_envs <= log_interval

    print_frequency = steps / print_freq

    t = step_offset
    if hasattr(agent, "t"):
        agent.t = step_offset

    q_estimate = [
        np.mean(agent.get_q([sample_env.reset() for _ in range(num_estimate)]))
        / info["reward_scale"]
    ]
    t_estimate = [t]
    r_estimate = [0]
    loss = [0]

    t_diff = 0

    # o_0, r_0
    obss = env.reset()

    # ------------------------------------------------------------------
    # Early stopping & best-checkpoint tracking
    # ------------------------------------------------------------------
    num_envs = env.num_envs
    steps_per_episode = int(sample_env.T / sample_env.dt)

    # Interpret checkpoint_freq as "episodes between validations/checkpoints"
    if checkpoint_freq is not None:
        # Convert episodes -> per-env steps counter t
        checkpoint_freq_steps = int(checkpoint_freq * steps_per_episode * num_envs)
    else:
        checkpoint_freq_steps = None

    # Number of episodes used for validation at each checkpoint
    n_eval_episodes = 100

    # Generate fixed random seeds for consistent checkpoint evaluation
    # This ensures all checkpoints are evaluated on the same random event sequences
    # for fair comparison. Using a fixed seed ensures reproducibility.
    eval_seed_base = 42  # Fixed base seed for evaluation
    np.random.seed(eval_seed_base)
    eval_seeds = [np.random.randint(0, 2**31) for _ in range(n_eval_episodes)]
    logger.info(f"Generated {len(eval_seeds)} fixed random seeds for checkpoint evaluation")
    
    # Record market instances for each eval seed to ensure deterministic market events
    # This is critical because different agent actions change the order book state,
    # which affects event rates and random number consumption. Market replay ensures
    # all checkpoints see the exact same sequence of market events regardless of actions.
    logger.info("Recording market instances for deterministic checkpoint evaluation...")
    market_replay_dir = os.path.join(outdir, "market_replay_checkpoints")
    os.makedirs(market_replay_dir, exist_ok=True)
    
    # Convert args to format compatible with MonteCarloEnv (for market recording)
    filtered_args = filter_args_for_monte_carlo_env(args).copy()
    filtered_args["randomize_reset"] = False
    
    market_replays = {}
    for eval_seed in eval_seeds:
        recording_path = os.path.join(market_replay_dir, f"market_instance_seed{eval_seed}.pkl")
        if os.path.exists(recording_path):
            logger.debug(f"Loading existing market replay for seed {eval_seed}")
            recording = load_market_instance(recording_path)
        else:
            logger.debug(f"Recording market instance for seed {eval_seed}")
            recording = record_market_instance(
                filtered_args, 
                seed=eval_seed, 
                save_path=recording_path
            )
        market_replays[eval_seed] = recording["records"]
    logger.info(f"Recorded/loaded {len(market_replays)} market instances for checkpoint evaluation")

    best_mean_reward = -np.inf
    best_checkpoint_path = None
    best_checkpoint_step = None
    no_improve_checkpoints = 0
    early_stop = False
    # We only keep the best checkpoint and final checkpoint, so no need to track all paths

    start_time_sub = time.time()

    episodal_rs_averages = []

    smooth_r = 0
    
    # Episode tracking for progress printing
    total_episodes = 0
    episodes_per_progress_print = 100

    try:
        while t < steps:
            # a_t
            actions = agent.batch_act(obss)
            # o_{t+1}, r_{t+1}
            obss, rs, dones, _ = env.step(actions)

            episodal_rs_averages.append(np.mean(rs))

            resets = np.zeros(num_envs, dtype=bool)
            agent.batch_observe(obss, rs, dones, resets)

            # Make mask. 0 if done/reset, 1 if pass
            end = np.logical_or(resets, dones)
            not_end = np.logical_not(end)
            
            # Count completed episodes (sum of True values in end mask)
            num_episodes_completed = int(np.sum(end))
            total_episodes += num_episodes_completed
            
            # Print progress every 100 episodes
            if total_episodes > 0 and total_episodes % episodes_per_progress_print == 0:
                current_step = t
                total_steps = steps
                progress_pct = (current_step / total_steps * 100) if total_steps > 0 else 0
                logger.info(
                    "Progress: %d episodes completed (step %d / %d, %.1f%% complete)",
                    total_episodes, current_step, total_steps, progress_pct
                )

            for _ in range(num_envs):
                if (t_diff >= log_interval) or (t == steps):
                    # Save estimates
                    q_estimate.append(
                        np.mean(
                            agent.get_q(
                                [sample_env.reset() for _ in range(num_estimate)]
                            )
                        )
                        / info["reward_scale"]
                    )

                    t_estimate.append(t)

                    # Save the reward estimates
                    n_extra_steps = len(episodal_rs_averages) % (
                        sample_env.T / sample_env.dt
                    )
                    avg_episodal_rew = (
                        (sample_env.T / sample_env.dt)
                        * np.mean(
                            episodal_rs_averages[
                                : int((len(episodal_rs_averages) - n_extra_steps))
                            ]
                        )
                        / info["reward_scale"]
                    )
                    r_estimate.append(avg_episodal_rew)  # Only average full episodes

                    if (
                        len(episodal_rs_averages) >= sample_env.T / sample_env.dt
                    ):  # Reset only when atleast a full episode reached
                        episodal_rs_averages = []

                    # Save the losses
                    loss.append(agent.get_statistics()[1][1])

                    smooth_r = 0.97 * smooth_r + 0.03 * avg_episodal_rew
                    logger.debug("- t: %d", t)
                    logger.debug("- q: %d", q_estimate[-1] / CENT_TO_DOLLAR)
                    logger.debug("- r: %d", r_estimate[-1] / CENT_TO_DOLLAR)
                    logger.debug(
                        "- l: %d",
                        loss[-1] / (info["reward_scale"] ** 2) / CENT_TO_DOLLAR,
                    )
                    logger.debug("- smooth r: %d", smooth_r / CENT_TO_DOLLAR)
                    logger.debug("-" * 24)

                    t_diff = 0
                    if q_estimate[-1] > threshold:
                        logger.warning("Q estimates too high, interrupting training.")
                        return t_estimate, q_estimate

                # ------------------------------------------------------------------
                # Checkpointing & early stopping based on validation performance
                # ------------------------------------------------------------------
                # Skip checkpoint at t=0 (before any training has occurred)
                if checkpoint_freq_steps and t > 0 and (t % checkpoint_freq_steps == 0):
                    # Evaluate current agent on a fixed set of episodes using market replay
                    # This ensures fair comparison across all checkpoints using the exact same
                    # sequence of market events, regardless of agent actions. Setting seeds alone
                    # is insufficient because different actions change the order book state, which
                    # affects event rates and random number consumption patterns.
                    with agent.eval_mode():
                        rewards = []
                        for eval_seed in eval_seeds:
                            # Set the seed for initial LOB state selection
                            np.random.seed(eval_seed)
                            import random
                            random.seed(eval_seed)
                            
                            # Reset environment (randomized=True for initial LOB state)
                            obs = sample_env.reset(randomized=True)
                            
                            # Attach market replayer to ensure deterministic market events
                            # This ensures all checkpoints see the same market events regardless of actions
                            replay_data = market_replays[eval_seed]
                            replayer = SimulationReplayer(replay_data)
                            replayer.attach(sample_env.mc_model)
                            
                            try:
                                done = False
                                total_reward = 0.0
                                while not done:
                                    action = agent.act(obs)
                                    obs, r, done, _ = sample_env.step(action)
                                    total_reward += r
                            finally:
                                # Always detach replayer, even if episode ends early
                                replayer.detach(sample_env.mc_model)
                            
                            # Use same scaling convention as training stats
                            rewards.append(total_reward / info["reward_scale"])

                    mean_reward = float(np.mean(rewards))
                    std_reward = float(np.std(rewards))
                    logger.info(
                        "Validation checkpoint at step %d: mean reward = %.4f (std = %.4f)",
                        t,
                        mean_reward,
                        std_reward,
                    )

                    # Current checkpoint path (temporary, will be deleted if not best)
                    current_checkpoint_path = os.path.join(
                        outdir, f"{t}_checkpoint{suffix}"
                    )

                    if mean_reward > best_mean_reward:
                        best_mean_reward = mean_reward
                        best_checkpoint_step = t
                        no_improve_checkpoints = 0

                        # Delete previous best checkpoint if it exists
                        if best_checkpoint_path is not None and os.path.exists(best_checkpoint_path):
                            try:
                                if os.path.isdir(best_checkpoint_path):
                                    import shutil
                                    shutil.rmtree(best_checkpoint_path)
                                else:
                                    os.remove(best_checkpoint_path)
                                logger.debug("Deleted previous best checkpoint: %s", best_checkpoint_path)
                            except OSError as e:
                                logger.warning("Failed to delete old best checkpoint: %s: %s", best_checkpoint_path, str(e))

                        # Save new best checkpoint
                        best_checkpoint_path = os.path.join(
                            outdir, f"{t}_best_checkpoint{suffix}"
                        )
                        agent.save(best_checkpoint_path)
                        logger.info(
                            "New best checkpoint saved at step %d: %s (mean reward %.4f)",
                            t,
                            best_checkpoint_path,
                            mean_reward,
                        )
                    else:
                        # This checkpoint is not the best, so we don't save it
                        # (we only keep the best checkpoint and final checkpoint)
                        no_improve_checkpoints += 1
                        logger.info(
                            "No improvement for %d consecutive checkpoints (current: %.4f, best: %.4f).",
                            no_improve_checkpoints,
                            mean_reward,
                            best_mean_reward,
                        )
                        if no_improve_checkpoints >= 5:
                            logger.info(
                                "Early stopping: no improvement for %d checkpoints.",
                                no_improve_checkpoints,
                            )
                            early_stop = True
                            break

                t += 1

                t_diff += 1
                # Note: We don't save step-based checkpoints anymore since we're using
                # episode-based validation checkpoints that track the best model.

                for hook in step_hooks:
                    hook(env, agent, t)

                if early_stop:
                    break

            if t % print_frequency == 0:
                end_time_sub = time.time()

                percentage = "{:.0%}".format(t / steps)

                time_remaining = timedelta(
                    seconds=round(
                        (end_time_sub - start_time_sub)
                        * (steps - t)
                        / print_frequency,
                        2,
                    )
                )

                logger.info(
                    "- Step %d (%s), %s remaining of the run.", t, percentage, time_remaining
                )

                start_time_sub = time.time()

            if t >= steps:
                break
            if early_stop:
                break
            # Start a new episode
            obss = env.reset(not_end)

    except (Exception, KeyboardInterrupt):
        # Save the current model before being killed
        save_agent(agent, t, outdir, logger, suffix=f"_except{suffix}")
        raise

    # Clean up checkpoints: keep only the best checkpoint and final checkpoint
    import shutil
    import glob
    
    # Find all checkpoint files/directories with this suffix
    checkpoint_pattern = os.path.join(outdir, f"*_best_checkpoint{suffix}*")
    checkpoint_pattern_legacy = os.path.join(outdir, f"*_checkpoint{suffix}*")
    
    all_checkpoints = glob.glob(checkpoint_pattern) + glob.glob(checkpoint_pattern_legacy)
    
    # Normalize paths for comparison
    best_checkpoint_normalized = None
    if best_checkpoint_path is not None and os.path.exists(best_checkpoint_path):
        best_checkpoint_normalized = os.path.normpath(best_checkpoint_path)
        logger.info(
            "Best checkpoint found at step %d (mean reward %.4f)",
            best_checkpoint_step,
            best_mean_reward,
        )
    else:
        # No checkpoint was saved, use final step
        best_checkpoint_step = t
        best_mean_reward = None  # No validation was performed
        logger.info("No validation checkpoints were saved, using final step %d", t)
    
    # Delete all checkpoints except the best one (final checkpoint will be saved separately)
    deleted_count = 0
    for checkpoint_path in all_checkpoints:
        checkpoint_normalized = os.path.normpath(checkpoint_path)
        # Skip the best checkpoint itself (exact match or best is a parent)
        if (best_checkpoint_normalized is not None and 
            (checkpoint_normalized == best_checkpoint_normalized or 
             best_checkpoint_normalized in checkpoint_normalized or
             checkpoint_normalized in best_checkpoint_normalized)):
            continue
        try:
            if os.path.isdir(checkpoint_path):
                shutil.rmtree(checkpoint_path)
                deleted_count += 1
                logger.debug("Deleted checkpoint directory: %s", checkpoint_path)
            elif os.path.isfile(checkpoint_path):
                os.remove(checkpoint_path)
                deleted_count += 1
                logger.debug("Deleted checkpoint file: %s", checkpoint_path)
        except OSError as e:
            logger.warning("Failed to delete checkpoint %s: %s", checkpoint_path, str(e))
    
    if deleted_count > 0:
        logger.info("Deleted %d intermediate checkpoint(s), keeping best at step %d", 
                   deleted_count, best_checkpoint_step if best_checkpoint_step is not None else t)

    # Print best checkpoint information
    print("=" * 60)
    print("CHECKPOINT SUMMARY")
    print("=" * 60)
    if best_checkpoint_step is not None and best_mean_reward is not None:
        print(f"Best checkpoint found at step: {best_checkpoint_step}")
        print(f"Best checkpoint mean reward: {best_mean_reward:.4f}")
        print(f"Total training steps: {t}")
        if best_checkpoint_step < t:
            print(f"Training continued for {t - best_checkpoint_step} steps after best checkpoint")
    else:
        print(f"Using final step: {t}")
        print("(No validation checkpoints were evaluated)")
    print("=" * 60)
    if best_mean_reward is not None:
        logger.info("Best checkpoint step: %d (mean reward: %.4f)", best_checkpoint_step, best_mean_reward)
    else:
        logger.info("No validation checkpoints evaluated, using final step: %d", t)

    # Save the final checkpoint (at end of training)
    # This is separate from the best checkpoint, so we keep both:
    # - Best checkpoint: from validation during training (best_mean_reward)
    # - Final checkpoint: at the end of training (may be different if training continued)
    save_agent(agent, t, outdir, logger, suffix=f"_finish{suffix}")
    logger.info("Final checkpoint saved at step %d", t)

    # Return checkpoint info along with training statistics
    checkpoint_info = {
        "best_step": best_checkpoint_step,
        "best_mean_reward": best_mean_reward,
        "final_step": t
    }

    return t_estimate, q_estimate, r_estimate, loss, checkpoint_info


def train_multiple_agents_batch(info, args, n, outdir, n_runs, gpu=-1):
    """
    Trains multiple DDQN agents independently.
    Saves agents to outdir/model_folder/ and estimates to outdir/estimate_folder/.

    Parameters
    ----------
    n : int
        Number of training steps per agent
    n_runs : int
        Number of independent training runs
    gpu : int
        GPU ID (-1 for CPU, 0+ for GPU)

    Returns
    -------
    model_names, estimate_names : lists
        Paths to saved models and estimate files
    """

    # The name of the folder the estimates will be saved in
    folder_name = outdir + "estimate_folder"

    # Create the folder if it doesn't exist
    try:
        os.makedirs(folder_name)
    except:
        logger.info("The folder %s already exists.", folder_name)

    save_parameters(args, info, outdir)

    model_names = []
    estimate_names = []

    num_envs = info["num_envs"]

    suffixes = np.arange(n_runs) + 1

    for suffix in suffixes:
        logger.info("Run %d in progress.", suffix)
        start_time_sub = time.time()

        suffix_ = f"_{suffix}"

        # Create environment
        env_function = get_env_function()
        sample_env = env_function(args)
        vec_env = setup_batch_env(args, env_function, num_envs=num_envs, seed=suffix)

        # Setup the agent
        agent = setup_ddqn_agent(vec_env, info, gpu)

        # Where the model will be stored
        model_name = f"{outdir}model_folder/{n}_finish{suffix_}"

        # Train the agent with checkpointing every 100,000 steps (100 episodes if T=1000)
        # and early stopping if no improvement has been seen in 5 checkpoints.
        # With T=1000, dt=1, num_envs=10: 100 episodes = 100 * 1000 * 10 = 1,000,000 steps
        # But we want 100,000 steps, so: checkpoint_freq = 100000 / (1000 * 10) = 10 episodes
        t_estimate, q_estimate, r_estimate, loss, checkpoint_info = train_pfrl_agent_batch(
            agent,
            vec_env,
            sample_env,
            info,
            f"{outdir}model_folder/",
            args,
            checkpoint_freq=10,  # episodes between validations/checkpoints (10 episodes = 100,000 steps with T=1000, num_envs=10)
            suffix=suffix_,
        )
        vec_env.close()

        # Save checkpoint info to file
        checkpoint_info_file = f"{outdir}model_folder/checkpoint_info{suffix_}.pkl"
        with open(checkpoint_info_file, "wb") as f:
            pickle.dump(checkpoint_info, f)
        logger.info(
            "Checkpoint info saved: best_step=%d, best_reward=%s, final_step=%d",
            checkpoint_info["best_step"] if checkpoint_info["best_step"] is not None else -1,
            f"{checkpoint_info['best_mean_reward']:.4f}" if checkpoint_info["best_mean_reward"] is not None else "N/A",
            checkpoint_info["final_step"]
        )

        # The name of the estimate file
        estimate_name = f"{folder_name}/estimate{suffix_}"

        file = open(estimate_name, "wb")

        pickle.dump([t_estimate, q_estimate, r_estimate, loss], file)
        file.close()

        # Save the folder and file names
        model_names.append(model_name)
        estimate_names.append(estimate_name)

        # Calculate run time for the single run
        run_time = timedelta(seconds=round(time.time() - start_time_sub, 2))
        logger.info("Finished in %s.", run_time)

        # Calculate the remaining time
        if suffix < len(suffixes):
            remaining_time = timedelta(
                seconds=round(
                    (len(suffixes) - suffix) * (time.time() - start_time_sub), 2
                )
            )
            logger.info("%s remaining of the training.", remaining_time)

    save_file_names(model_names, estimate_names, outdir)

    save_arguments(args, info, outdir)


# ==========================
# ===== HELP FUNCTIONs =====
# ==========================


def load_agent(agent, folder_name):
    """Loads saved agent from folder_name. Returns loaded agent."""
    if os.path.isabs(folder_name):
        agent.load(folder_name)
    else:
        agent.load(f"{os.getcwd()}/{folder_name}")

    return agent


def load_estimate(file_name):
    """Loads training estimates: (t_estimate, q_estimate, r_estimate, loss)."""
    file = open(file_name, "rb")
    return pickle.load(file)


def save_parameters(model_parameters, training_parameters, folder_name):
    """Saves model and training parameters to parameters.txt in folder_name."""
    file_path = f"{folder_name}/parameters.txt"

    with open(file_path, "w") as f:
        f.write("MODEL PARAMETERS\n")
        for key in list(model_parameters.keys()):
            f.write(f"{key} : {model_parameters[key]}\n")

        f.write("\nTRAINING PARAMETERS\n")
        for key in list(training_parameters.keys()):
            f.write(f"{key} : {training_parameters[key]}\n")


def save_file_names(model_names, estimate_names, outdir):
    """Saves model and estimate file paths to outdir/file_names.pkl."""
    # Create the file
    file_name = f"{outdir}file_names.pkl"

    file = open(file_name, "wb")

    # Save the values in the file
    pickle.dump([model_names, estimate_names], file)
    file.close()

    return file_name


def load_file_names(outdir):
    """Loads model and estimate file paths from outdir/file_names.pkl."""
    file_name = f"{outdir}file_names.pkl"

    file = open(file_name, "rb")

    model_names, estimate_names = pickle.load(file)

    return model_names, estimate_names


def save_arguments(args, info, outdir):
    """Saves args and info to outdir/arguments.pkl."""
    # Create the file
    file_name = f"{outdir}arguments.pkl"

    file = open(file_name, "wb")

    # Save the values in the file
    pickle.dump([args, info], file)
    file.close()

    return file_name


def load_arguments(outdir):
    """
    Loads the file names from a file.

    Parameters
    ----------
    file_name : str
        the dir of where the file is saved

    Returns
    -------
    args : dict
        a dict with arguments
    info : list
        a dict with arguments


    """
    file_name = f"{outdir}arguments.pkl"

    file = open(file_name, "rb")

    args, info = pickle.load(file)

    return args, info


# =============================
# ===== EVALUATING AGENTS =====
# =============================


def evaluate_DDQN_batch(outdir, n_test=10, c=1, Q=3, gpu=-1, randomize_start=False):
    """
    Evaluates trained agents and generates plots/tables.
    Saves to outdir/images/ if save_mode=True.

    Parameters
    ----------
    n_test : int
        Number of test episodes
    c : int
        Constant strategy depth for benchmarking
    Q : int
        Inventory level for strategy visualization
    gpu : int
        GPU ID (-1 for CPU)
    randomize_start : bool
        Whether to randomize initial states
    """

    # CREATE FOLDER WHERE IMAGES ARE SAVED
    image_folder_name = f"{outdir}image_folder"
    try:
        os.makedirs(image_folder_name)
    except:
        logger.info("The folder %s already exists.", image_folder_name)

    # FETCH NEEDED INFO
    model_names, estimate_names = load_file_names(outdir)
    args, info = load_arguments(outdir)
    args["randomize_reset"] = randomize_start
    args["phi"] = 0

    # LOAD THE AGENTS
    agents = []
    env_function = get_env_function()
    vec_env = setup_batch_env(args, env_function, num_envs=info["num_envs"])
    for model_name in model_names:
        agents.append(load_agent(setup_ddqn_agent(vec_env, info, gpu), model_name))

    # CREATE GRAPH WITH REWARD AND Q ESTIMATES
    logger.info("Plotting training.")
    plot_training_r_q_l(estimate_names, info, folder_name=image_folder_name)

    # # CREATE HEATMAPS OF STRATEGIES
    logger.info("Plotting strategies.")
    show_strategies_batch(
        agents,
        vec_env,
        args,
        info["n_states"],
        folder_name=image_folder_name,
        Q=Q,
    )

    # EVALUATE THE DIFFERENT RUNS
    if len(model_names) > 1:
        logger.info("Evaluating agents.")
        mean_r = evaluate_multiple_agents_batch(
            args, vec_env, agents, n_test, folder_name=image_folder_name
        )
        best_idx = np.argmax(mean_r)
    else:
        best_idx = 0

    # EVALUTE THE STABILITY OF THE RUNS
    if len(model_names) > 1:
        plot_stability(agents, vec_env, args, info, Q=Q, folder_name=image_folder_name)

    # EVALUATE AGAINST BENCHMARKS
    logger.info("Evaluating benchmarks...")
    evaluate_benchmark_strategies_batch(
        args,
        vec_env,
        agents,
        best_idx,
        n_test,
        folder_name=image_folder_name,
        c=c,
    )

    vec_env.close()

    # VISUALIZE THE STRATEGIES
    logger.info("Visualizing the strategies.")
    visualize_strategies(
        outdir, n_test=n_test, randomize_start=randomize_start, save_mode=True
    )


def sample_strategies(agent, env_function, args, info, n_test):
    """
    Samples an agent for a given amount of episodes.

    Parameters
    ----------
    agent : object
        an agent object
    env_function : function
        a function used to create an environment
    args : dict
        a dict with arguments
    info : list
        a dict with arguments
    n_test : int
        the number of episodes the environment will be simulated for

    Returns
    -------
    Q_t : np.array
        a numpy array with inventory values
    X_t : np.array
        a numpy array with cash values
    V_t : np.array
        a numpy array with value values
    """
    sample_envs = [env_function(args) for _ in range(info["num_envs"])]

    Q_t = []
    X_t = []
    V_t = []

    with agent.eval_mode():
        for n in range(int(n_test / info["num_envs"])):
            q_t = [[] for _ in sample_envs]
            x_t = [[] for _ in sample_envs]
            v_t = [[] for _ in sample_envs]

            # SAMPLE STATES
            statess = [sample_env.reset() for sample_env in sample_envs]

            for i, sample_env in enumerate(sample_envs):
                q_t[i].append(0)
                x_t[i].append(0)
                v_t[i].append(0)

            for t in range(int(args["T"] / args["dt"])):
                actions = agent.batch_act(statess)

                statess = [
                    sample_env.step(action)[0]
                    for action, sample_env in zip(actions, sample_envs)
                ]

                for i, sample_env in enumerate(sample_envs):
                    q = sample_env.Q_t
                    x = sample_env.X_t
                    v = sample_env.X_t + sample_env.H_t
                    q_t[i].append(q)
                    x_t[i].append(x)
                    v_t[i].append(v)

            for q, x, v in zip(q_t, x_t, v_t):
                Q_t.append(q), X_t.append(x), V_t.append(v)

    Q_t = np.array(Q_t)
    X_t = np.array(X_t)
    V_t = np.array(V_t)

    return Q_t, X_t, V_t


def sample_strategies_mean(agents, env_function, args, info, n_test):
    """
    Samples an the mean strategy for a given amount of episodes.

    Parameters
    ----------
    agents : list
        a list of agents
    env_function : function
        a function used to create an environment
    args : dict
        a dict with arguments
    info : list
        a dict with arguments
    n_test : int
        the number of episodes the environment will be simulated for

    Returns
    -------
    Q_t : np.array
        a numpy array with inventory values
    X_t : np.array
        a numpy array with cash values
    V_t : np.array
        a numpy array with value values
    """
    sample_envs = [env_function(args) for _ in range(info["num_envs"])]

    Q_t = []
    X_t = []
    V_t = []

    for n in range(int(n_test / info["num_envs"])):
        q_t = [[] for _ in sample_envs]
        x_t = [[] for _ in sample_envs]
        v_t = [[] for _ in sample_envs]

        # SAMPLE STATES
        statess = [sample_env.reset() for sample_env in sample_envs]

        for i, sample_env in enumerate(sample_envs):
            q_t[i].append(0)
            x_t[i].append(0)
            v_t[i].append(0)

        for t in range(int(args["T"] / args["dt"])):
            actions = mean_opt_action([statess], agents, batch=True)

            statess = [
                sample_env.step(action)[0]
                for action, sample_env in zip(actions, sample_envs)
            ]

            for i, sample_env in enumerate(sample_envs):
                q = sample_env.Q_t
                x = sample_env.X_t
                v = sample_env.X_t + sample_env.H_t
                q_t[i].append(q)
                x_t[i].append(x)
                v_t[i].append(v)

        for q, x, v in zip(q_t, x_t, v_t):
            Q_t.append(q), X_t.append(x), V_t.append(v)

    Q_t = np.array(Q_t)
    X_t = np.array(X_t)
    V_t = np.array(V_t)

    return Q_t, X_t, V_t


def scenario_analysis_plot(env, agents, args, Q=3, save_mode=True, folder_name=None):
    """
    Shows the bid and ask depth for two averages of random states.

    Parameters
    ----------
    agent : object
        an agent object
    env_function : function
        a function used to create an environment
    agents : list
        a list of agents
    args : dict
        a dict with arguments
    Q : int
        2*Q+1 levels will be shown (-Q,Q)
    save_mode : bool
        whether or not the figure should be saved
    folder_name : str
        where the images should be saved

    Returns
    -------
    None
    """
    # Get the states
    states_1 = [[env.reset()[0] for _ in range(env.num_envs)]]
    states_2 = [[env.reset()[0] for _ in range(env.num_envs)]]

    actions_bid_1, actions_ask_1, t_s, q_s = get_opt_action_matrix(
        states_1, Q, args, agents
    )
    actions_bid_2, actions_ask_2, _, _ = get_opt_action_matrix(
        states_2, Q, args, agents
    )

    show_action_grid(
        actions_bid_1,
        actions_ask_1,
        actions_bid_2,
        actions_ask_2,
        t_s,
        q_s,
        save_mode,
        folder_name,
    )


def show_action_grid(bid_1, ask_1, bid_2, ask_2, t, q, save_mode, folder_name):
    """
    Shows the bid and ask depth for two different state in 2x2 grid.

    Parameters
    ----------
    bid_1 : np.array
        the first array with bid depths
    ask_1 : np.array
        the first array with ask depths
    bid_2 : np.array
        the second array with bid depths
    ask_2 : np.array
        the second array with ask depths
    t : np.array
        an array with the time steps used for plotting
    q : np.array
        an array with the inventory levels used for plotting
    save_mode : bool
        whether or not the figure should be saved
    folder_name : str
        where the images should be saved

    Returns
    -------
    None
    """
    # First state
    df_bid_1 = pd.DataFrame(bid_1)
    df_bid_1 = df_bid_1.set_axis(t, axis=1)
    df_bid_1.index = q

    df_ask_1 = pd.DataFrame(ask_1)
    df_ask_1 = df_ask_1.set_axis(t, axis=1)
    df_ask_1.index = q

    # Second state
    df_bid_2 = pd.DataFrame(bid_2)
    df_bid_2 = df_bid_2.set_axis(t, axis=1)
    df_bid_2.index = q

    df_ask_2 = pd.DataFrame(ask_2)
    df_ask_2 = df_ask_2.set_axis(t, axis=1)
    df_ask_2.index = q

    # Subplots
    _, ((ax1, ax2, cb1), (ax3, ax4, cb2)) = plt.subplots(
        2, 3, figsize=(15, 14), gridspec_kw={"width_ratios": [1, 1, 0.08]}
    )

    g1 = sns.heatmap(df_bid_1, vmin=1, vmax=5, cbar=False, ax=ax1)
    g1.set_title("Optimal bid depth first state")
    g1.set_ylabel("inventory")
    g1.set_xlabel("time")

    g2 = sns.heatmap(df_ask_1, vmin=1, vmax=5, cbar_ax=cb1, ax=ax2)
    g2.set_title("Optimal ask depth first state")
    g2.set_ylabel("inventory")
    g2.set_xlabel("time")

    g3 = sns.heatmap(df_bid_2, vmin=1, vmax=5, cbar=False, ax=ax3)
    g3.set_title("Optimal bid depth second state")
    g3.set_ylabel("inventory")
    g3.set_xlabel("time")

    g4 = sns.heatmap(df_ask_2, vmin=1, vmax=5, cbar_ax=cb2, ax=ax4)
    g4.set_title("Optimal ask depth second state")
    g4.set_ylabel("inventory")
    g4.set_xlabel("time")

    if save_mode:
        plt.savefig(f"{folder_name}/scenario")
        plt.close()
    else:
        plt.show()


def show_action_diff(bid_diff, ask_diff, t, q, save_mode, folder_name):
    """
    Shows the difference in aboslute bid and ask depths for two different states.

    Parameters
    ----------
    bid_diff : np.array
        an array with the absolute difference in bid depths
    ask_diff : np.array
        an array with the absolute difference in ask depths
    t : np.array
        an array with the time steps used for plotting
    q : np.array
        an array with the inventory levels used for plotting
    save_mode : bool
        whether or not the figure should be saved
    folder_name : str
        where the images should be saved

    Returns
    -------
    None
    """
    # First state
    df_bid_1 = pd.DataFrame(bid_diff)
    df_bid_1 = df_bid_1.set_axis(t, axis=1)
    df_bid_1.index = q

    df_ask_1 = pd.DataFrame(ask_diff)
    df_ask_1 = df_ask_1.set_axis(t, axis=1)
    df_ask_1.index = q

    # Subplots
    _, ((ax1, ax2, cb1)) = plt.subplots(
        1, 3, figsize=(15, 7), gridspec_kw={"width_ratios": [1, 1, 0.08]}
    )

    g1 = sns.heatmap(df_bid_1, vmin=0, vmax=4, cbar=False, ax=ax1)
    g1.set_title("Optimal bid depth - absolute difference")
    g1.set_ylabel("inventory")
    g1.set_xlabel("time")

    g2 = sns.heatmap(df_ask_1, vmin=0, vmax=4, cbar_ax=cb1, ax=ax2)
    g2.set_title("Optimal ask depth - absolute difference")
    g2.set_ylabel("inventory")
    g2.set_xlabel("time")

    if save_mode:
        plt.savefig(f"{folder_name}/scenario")
        plt.close()
    else:
        plt.show()


def evaluate_benchmark_strategies_batch(
    args,
    env,
    agents,
    best_idx,
    n_test,
    folder_name=None,
    save_mode=True,
    c=1,
):
    """
    Evaluates the best of the previously trained agents and compares against a constant and random strategy.
    Produces plots and tables that are either shown or saved. If saved, they are stored in outdir/image_folder.

    Parameters
    ----------
    args : dict
        a dictionary with the parameters of the environment
    model_name : str
        a string of where the best agent is saved
    n_test : int
        the number of time steps the agents are tested for
    folder_name : str
        where the images should be saved
    save_mode : bool
        whether or not the images should be saved or shown
    c : int
        the depth of the constant strategy

    Returns
    -------
    None

    """
    # Evaluate the best agent
    logger.info("...best agent")
    r_DDQN = compute_reward_agent_batch(
        agents[best_idx], env, n_test, args["T"] / args["dt"]
    ).reshape(-1)

    # Evaluate the mean agent
    logger.info("...mean agent")
    r_DDQN_mean = compute_reward_mean_agent_batch(
        agents, env, num_episodes=n_test, num_steps=args["T"] / args["dt"]
    ).reshape(-1)

    # Evaluate constant strategy
    logger.info("...constant strategy")
    r_constant = compute_reward_benchmark_batch(
        env,
        num_episodes=n_test,
        num_steps=args["T"] / args["dt"],
        c=c,
        strategy="constant",
    ).reshape(-1)

    # Evalute random strategy
    logger.info("...random_strategy")
    r_random = compute_reward_benchmark_batch(
        env, num_episodes=n_test, num_steps=args["T"] / args["dt"], strategy="random"
    ).reshape(-1)

    # Setup for the table
    rewards = [
        r_constant / args["reward_scale"],
        r_random / args["reward_scale"],
        r_DDQN / args["reward_scale"],
        r_DDQN_mean / args["reward_scale"],
    ]

    labels = ["constant (d=" + str(c) + ")", "random", "DDQN (best run)", "DDQN (mean)"]

    headers = [
        "strategy",
        "mean reward",
        "std reward",
        "reward per action",
        "reward per second",
    ]
    rows = []
    for i, label in enumerate(labels):
        rows.append(
            [
                label,
                np.mean(rewards[i]),
                np.std(rewards[i]),
                np.mean(rewards[i]) / (args["T"] / args["dt"]),
                np.mean(rewards[i]) / args["T"],
            ]
        )

    # Save or show the table
    if save_mode:
        with open(f"{folder_name}/table_benchmarking", "w") as f:
            f.write(tabulate(rows, headers=headers))
    else:
        logger.info("Results:")
        print(tabulate(rows, headers=headers))

    # Save or show the boxplot
    plt.figure(figsize=(12, 5))
    plt.boxplot(rewards, labels=labels)
    plt.title("Comparison of different strategies")
    plt.ylabel("reward")

    if save_mode:
        plt.savefig(f"{folder_name}/box_plot_benchmarking")
        plt.close()
    else:
        plt.show()


def compute_reward_benchmark_batch(
    env, c=1, num_episodes=int(1e3), num_steps=1, strategy="random"
):
    """
    Compute rewards when following the policy given by predicting with the model

    Parameters
    ----------
    agent : object having the function batch_act
    env : environment to use to take next step
    num_episodes : integer of number of episodes to run

    Returns
    -------
    cost_end : numpy array of total cost for each episode
    reward_end : numpy array of total rewards for each episode
    """
    reward_end = np.empty((num_episodes, 1))

    num_envs = env.num_envs

    env.reset()

    for i in range(int(num_episodes / num_envs)):
        r_all = np.zeros(num_envs)

        for _ in range(int(num_steps)):
            if strategy == "random":
                actions = [env.action_space.sample() for _ in range(num_envs)]
            elif strategy == "constant":
                actions = [6 * (c - 1) for _ in range(num_envs)]  # HARD CODED
            _, r, _, _ = env.step(actions)
            r_all += r

        for j, r in enumerate(r_all):
            reward_end[num_envs * i + j] = r_all[j]

        env.reset()

    return reward_end / CENT_TO_DOLLAR


def evaluate_multiple_agents_batch(
    args, env, agents, n_test, n_states=10000, folder_name=None, save_mode=True
):
    """
    Evaluates the previously trained agents and compares the against eachother.
    Produces plots and tables that are either shown or saved. If saved, they are stored in outdir/image_folder.

    Parameters
    ----------
    args : dict
        a dictionary with the parameters of the environment
    info : dict
        a dictionary with values used for the DDQN agent
    n_test : int
        the number of time steps the agents are tested for
    folder_name : str
        where the images should be saved
    save_mode : bool
        whether or not the images should be saved or shown
    gpu : int
        the gpu id (negative = cpu, positive = gpu if exists)

    Returns
    -------
    rewards : array
        an array of the average rewards of the different agents
    """
    rewards = []
    q_values = []

    n_states = n_states if args["randomize_reset"] else 1

    statess = [env.reset() for _ in range(n_states)]

    # Get the rewards of all the agents
    for i, agent in enumerate(agents):
        with agent.eval_mode():
            rewards.append(
                compute_reward_agent_batch(
                    agent, env, n_test, args["T"] / args["dt"]
                ).reshape(-1)
                / args["reward_scale"]
            )

            q_value = 0
            for states in statess:
                q_value += np.mean(agent.get_q(states))

            q_values.append(
                q_value / (n_states * args["reward_scale"]) / CENT_TO_DOLLAR
            )

    # Setup the table
    labels = [f"run {i+1}" for i in range(len(agents))]

    headers = [
        "run",
        "mean reward",
        "std reward",
        "reward per action",
        "reward per second",
        "v*(0,0)",
    ]
    rows = []

    for i, label in enumerate(labels):
        rows.append(
            [
                label,
                np.mean(rewards[i]),
                np.std(rewards[i]),
                np.mean(rewards[i]) / (args["T"] / args["dt"]),
                np.mean(rewards[i]) / args["T"],
                q_values[i],
            ]
        )

    # Save or show the table
    if save_mode:
        with open(f"{folder_name}/table_different_runs", "w") as f:
            f.write(tabulate(rows, headers=headers))
    else:
        logger.info("Results:")
        print(tabulate(rows, headers=headers))

    # Save or show the boxplot
    plt.figure(figsize=(12, 5))
    plt.boxplot(rewards, labels=labels)
    plt.title("Comparison of different Q-learning runs")
    plt.ylabel("reward")

    if save_mode:
        plt.savefig(f"{folder_name}/box_plot_different_runs")
        plt.close()
    else:
        plt.show()

    return np.mean(rewards, axis=1)


def a_from_agent(agent, env):
    """
    Find the policy given by following predictions made by the model.

    Parameters
    ----------
    agent : object having the function act
    env : environment to use to take next step

    Returns
    -------
    a : numpy array of the actions
    """
    with agent.eval_mode():
        a = []
        obs = env.reset()
        for t in range(env.num_action_times):
            action = agent.act(obs)
            action_tuple = (
                int(action / env.max_quote_depth) + 1,
                action % env.max_quote_depth + 1,
            )
            a.append(action_tuple)
            obs, _, done, _ = env.step(action)
            if done:
                break
        return a


def compute_reward_agent_batch(agent, env, num_episodes=int(1e3), num_steps=1):
    """
    Compute rewards when following the policy given by predicting with the model

    Parameters
    ----------
    agent : object having the function batch_act
    env : environment to use to take next step
    num_episodes : integer of number of episodes to run

    Returns
    -------
    cost_end : numpy array of total cost for each episode
    reward_end : numpy array of total rewards for each episode
    """
    reward_end = np.empty((num_episodes, 1))

    num_envs = env.num_envs

    current_state = env.reset()

    with agent.eval_mode():
        for i in range(int(num_episodes / num_envs)):
            r_all = np.zeros(num_envs)

            for _ in range(int(num_steps)):
                actions = agent.batch_act(current_state)
                current_state, r, _, _ = env.step(actions)
                r_all += r

            for j, r in enumerate(r_all):
                reward_end[num_envs * i + j] = r_all[j]

            current_state = env.reset()

    return reward_end / CENT_TO_DOLLAR


def compute_reward_mean_agent_batch(agents, env, num_episodes=int(1e3), num_steps=1):
    """
    Compute rewards when following the policy given by predicting with the model

    Parameters
    ----------
    agent : object having the function batch_act
    env : environment to use to take next step
    num_episodes : integer of number of episodes to run

    Returns
    -------
    cost_end : numpy array of total cost for each episode
    reward_end : numpy array of total rewards for each episode
    """
    reward_end = np.empty((num_episodes, 1))

    num_envs = env.num_envs

    current_state = env.reset()

    for i in range(int(num_episodes / num_envs)):
        r_all = np.zeros(num_envs)

        for _ in range(int(num_steps)):
            actions = mean_opt_action([current_state], agents, batch=True)
            current_state, r, _, _ = env.step(actions)
            r_all += r

        for j, r in enumerate(r_all):
            reward_end[num_envs * i + j] = r_all[j]

        current_state = env.reset()

    return reward_end / CENT_TO_DOLLAR


def mean_opt_action(statess, agents, batch=False):
    """
    Either returns the average optimal action over a set of states or
    the optimal action for every state of a set of states.

    Parameters
    ----------
    statess : list
        a list of lists of states
    agents : list
        a list of agents
    batch : bool
        whether or not the average optimal action or all optimal actions should be returned

    Returns
    -------
    action : int OR list
        the average optimal action or a list of optimal actions
    """
    q_values = 0
    if not batch:
        for agent in agents:
            with agent.eval_mode():
                for states in statess:
                    q_valuess = agent.get_q(states, max_only=False)
                    q_values += np.sum(q_valuess, axis=0)

        action = np.argmax(q_values)

    else:
        for agent in agents:
            with agent.eval_mode():
                for states in statess:
                    q_values += agent.get_q(states, max_only=False)

        action = np.argmax(q_values, axis=1)

    return action


# ====================
# ===== PLOTTING =====
# ====================


def get_opt_action_matrix(statess, Q, args, agents):
    """
    Returns the mean strategy.

    Parameters
    ----------
    statess : list
        a list of lists of states
    Q : int
        the inventory levels the strategy will be shown for (-Q,Q)
    args : dict
        a dictionary of arguments used for the environment
    agents : list
        a list of agents

    Returns
    -------
    actions_bid : np.array
        an array with the optimal bid depths
    actions_ask : np.array
        an array with the optimal ask depths
    t_s : np.array
        an array with the time steps used for plotting
    q_s : np.array
        an array with the inventory levels used for plotting
    """
    actions_bid = np.zeros((2 * Q + 1, int(args["T"] / args["dt"] + 1)))
    actions_ask = np.zeros((2 * Q + 1, int(args["T"] / args["dt"] + 1)))

    q_s = np.arange(-Q, Q + 1)
    t_s = np.arange(int(args["T"] / args["dt"] + 1)) * args["dt"]

    # For every combination of inventory level and time, find the best
    # action based on the given states
    for i, q in enumerate(q_s):
        for j, t in enumerate(t_s):
            for states in statess:
                for state in states:
                    # Normalize
                    state[0] = q / 100
                    state[1] = t / args["T"]

            action = mean_opt_action(statess, agents)

            # Translate to depths
            actions_bid[i, j], actions_ask[i, j] = (
                int(action / 5 + 1),
                action % 5 + 1,
            )  # HARD CODED; FIX THIS

    return actions_bid, actions_ask, t_s, q_s


def show_opt_action(
    actions_bid, actions_ask, t_s, q_s, folder_name, suffix=None, save_mode=True
):
    """
    Plots heatmaps of optimal bid and ask depths.

    Parameters
    ----------
    actions_bid : np.array
        an array with the optimal bid depths
    actions_ask : np.array
        an array with the optimal ask depths
    t_s : np.array
        an array with the time steps used for plotting
    q_s : np.array
        an array with the inventory levels used for plotting
    folder_name : str
        where the figures will be saved
    suffix : str
        string put in the title
    save_mode : bool
        whether or not the figures should be saved or displayed

    Returns
    -------
    None
    """
    # Create the bid plot
    df_bid = pd.DataFrame(actions_bid)
    df_bid = df_bid.set_axis(t_s, axis=1)
    df_bid.index = q_s

    plt.figure()

    fig = sns.heatmap(df_bid, vmin=1, vmax=5)  # HARD CODED
    fig.set_title(f"Optimal bid depth ({suffix})")
    fig.set_xlabel("t")
    fig.set_ylabel("inventory")

    if save_mode:
        plt.savefig(f"{folder_name}/bid_heat_{suffix}")
        plt.close()
    else:
        plt.show()

    # Create the ask plot
    df_ask = pd.DataFrame(actions_ask)
    df_ask = df_ask.set_axis(t_s, axis=1)
    df_ask.index = q_s

    plt.figure()

    fig = sns.heatmap(df_ask, vmin=1, vmax=5)  # HARD CODED
    fig.set_title(f"Optimal ask depth ({suffix})")
    fig.set_xlabel("t")
    fig.set_ylabel("inventory")

    if save_mode:
        plt.savefig(f"{folder_name}/ask_heat_{suffix}")
        plt.close()
    else:
        plt.show()


def show_strategies_batch(
    agents, env, args, n_states=None, Q=3, folder_name=None, save_mode=True
):
    """
    Shows the optimal depths in heatmap form for different states

    Parameters
    ----------
    agents : list
        a list of agents
    env : object
        an instance of the environment class
    args : dict
        a dict containing parameters
    n_states : int or None
        how many random states that should be used (None for neutral state)
    Q : int
        -Q -> Q | for which inventory levels the depths should be shown
    folder_name : str
        where the images should be saved
    save_mode : bool
        whether or not the images should be saved or shown
    """
    n_states = max(10, n_states)

    # Get the states
    if not args["randomize_reset"]:
        statess = [env.reset()]
        suffix = "neutral"
    else:
        statess = [env.reset() for _ in range(n_states)]
        suffix = f"randomized_{n_states}"

    actions_bid, actions_ask, t_s, q_s = get_opt_action_matrix(statess, Q, args, agents)

    show_opt_action(
        actions_bid,
        actions_ask,
        t_s,
        q_s,
        folder_name,
        suffix=suffix,
        save_mode=save_mode,
    )


def plot_training_r_q_l(estimate_names, info, folder_name=None, save_mode=True):
    """
    Plots the rewards, losses and q-estimates calculated during training.
    A CI of one std is also shown for all the different runs.

    Parameters
    ----------
    estimate_names : list
        a list of strings of where the estimates are saved
    older_name : str
        a string of where the plot will be saved
    save_mode : bool
        whether or not the images should be saved or shown

    Returns
    -------
    None
    """
    q_estimates = []
    r_estimates = []
    l_estimates = []

    for estimate_name in estimate_names:
        t, q, r, l = load_estimate(estimate_name)

        q_estimates.append(q)
        r_estimates.append(r)
        l_estimates.append(l)

    r_matrix = np.array(r_estimates) / CENT_TO_DOLLAR
    q_matrix = np.array(q_estimates) / CENT_TO_DOLLAR
    l_matrix = np.array(l_estimates) / (info["reward_scale"] ** 2) / CENT_TO_DOLLAR

    if True:
        q_matrix[:, 0] = q_matrix[:, 1]  # DUE TO BUG IN CODE
        r_matrix[:, 0] = r_matrix[:, 1]  # DUE TO BUG IN CODE

    r_mean = np.mean(r_matrix, axis=0)
    r_std = np.std(r_matrix, axis=0)

    q_mean = np.mean(q_matrix, axis=0)
    q_std = np.std(q_matrix, axis=0)

    l_mean = np.mean(l_matrix, axis=0)
    l_std = np.std(l_matrix, axis=0)

    reward_area = np.array([r_std, -r_std]) + r_mean
    Q_zero_area = np.array([q_std, -q_std]) + q_mean
    loss_area = np.array([l_std, -l_std]) + l_mean

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(21, 7))

    # Plot the rewards
    ax1.fill_between(
        t,
        reward_area[0, :],
        reward_area[1, :],
        alpha=0.3,
        color="purple",
        label="±$\sigma$",
    )
    ax1.plot(t, r_mean, linewidth=0.4, color="purple", label="mean reward")
    ax1.set_xlabel("step")
    ax1.set_ylabel("reward")
    ax1.set_title("average reward during training")

    # Plot the Q-values
    ax2.fill_between(
        t,
        Q_zero_area[0, :],
        Q_zero_area[1, :],
        alpha=0.3,
        color="purple",
        label="±$\sigma$",
    )
    ax2.plot(t, q_mean, linewidth=0.4, color="purple", label="mean q-estimate")
    ax2.set_xlabel("step")
    ax2.set_ylabel("q-estimate")
    ax2.set_title("average q-estimate during training")

    # Plot the losses
    ax3.fill_between(
        t,
        loss_area[0, :],
        loss_area[1, :],
        alpha=0.3,
        color="purple",
        label="±$\sigma$",
    )
    ax3.plot(t, l_mean, linewidth=0.4, color="purple", label="mean loss")
    ax3.set_xlabel("step")
    ax3.set_ylabel("loss")
    ax3.set_title("average loss during training")

    ax1.legend()
    ax2.legend()
    ax3.legend()

    if save_mode:
        plt.savefig(f"{folder_name}/training_graph")
        plt.close()
    else:
        plt.show()


def visualize_strategies(
    outdir, n_test=10, gpu=-1, save_mode=True, randomize_start=False
):
    """
    Evaluates several previously trained agents. Produces plots and tables that are
    either shown or saved. If saved, they are stored in outdir/image_folder.

    Parameters
    ----------
    outdir : str
        the path of the main folder where data will be saved in
    n_test : int
        the number of time steps the agents are tested for
    """

    # CREATE FOLDER WHERE IMAGES ARE SAVED
    image_folder_name = f"{outdir}image_folder"
    try:
        os.makedirs(image_folder_name)
    except:
        logger.info("The folder %s already exists.", image_folder_name)

    # FETCH NEEDED INFO
    model_names, _ = load_file_names(outdir)
    args, info = load_arguments(outdir)

    args["randomize_reset"] = randomize_start
    args["phi"] = 0

    # LOAD THE AGENTS
    agents = []
    env_function = get_env_function()
    vec_env = setup_batch_env(args, env_function, num_envs=info["num_envs"])
    for model_name in model_names:
        agents.append(load_agent(setup_ddqn_agent(vec_env, info, gpu), model_name))

    # PLOT THE MEAN STRATEGY WITH CI
    Qs, Xs, Vs = sample_strategies_mean(agents, env_function, args, info, n_test)

    _, (q_axis, x_axis, v_axis) = plt.subplots(1, 3, figsize=(21, 7))

    q_axis.set_title("The inventory process - $Q_t$")
    x_axis.set_title("The cash process - $X_t$")
    v_axis.set_title("The value process - $V_t$")

    q_std = np.std(Qs, axis=0)
    q_mean = np.mean(Qs, axis=0)
    x_mean = np.mean(Xs, axis=0) / CENT_TO_DOLLAR
    x_std = np.std(Xs, axis=0) / CENT_TO_DOLLAR
    v_mean = np.mean(Vs, axis=0) / CENT_TO_DOLLAR
    v_std = np.std(Vs, axis=0) / CENT_TO_DOLLAR

    q_axis.plot(q_mean, color="purple", label="mean inventory")
    q_axis.fill_between(
        list(range(len(q_mean))),
        q_mean - q_std,
        q_mean + q_std,
        alpha=0.3,
        color="purple",
        label="±$\sigma$",
    )
    q_axis.set_xlabel("t")
    q_axis.set_ylabel("$Q_t$")
    q_axis.get_yaxis().get_major_formatter().set_useOffset(False)

    x_axis.plot(x_mean, color="purple", label="mean cash")
    x_axis.fill_between(
        list(range(len(x_mean))),
        x_mean - x_std,
        x_mean + x_std,
        alpha=0.3,
        color="purple",
        label="±$\sigma$",
    )
    x_axis.set_xlabel("t")
    x_axis.set_ylabel("$X_t$")
    x_axis.get_yaxis().get_major_formatter().set_useOffset(False)

    v_axis.plot(v_mean, color="purple", label="mean value")
    v_axis.fill_between(
        list(range(len(v_mean))),
        v_mean - v_std,
        v_mean + v_std,
        alpha=0.3,
        color="purple",
        label="±$\sigma$",
    )
    v_axis.set_xlabel("t")
    v_axis.set_ylabel("$V_t$")
    v_axis.get_yaxis().get_major_formatter().set_useOffset(False)

    if q_mean.shape[0] < 10:
        ticks = [i for i in range(0, q_mean.shape[0])]

        q_axis.set_xticks(ticks)
        x_axis.set_xticks(ticks)
        v_axis.set_xticks(ticks)

    q_axis.legend()
    x_axis.legend()
    v_axis.legend()

    if save_mode:
        plt.savefig(f"{image_folder_name}/visualization_mean")
        plt.close()
    else:
        plt.show()

    # PLOT ALL STRATEGIES
    plt.figure()
    _, (q_axis, x_axis, v_axis) = plt.subplots(1, 3, figsize=(21, 7))

    for i, agent in enumerate(agents):
        Qs, Xs, Vs = sample_strategies(agent, env_function, args, info, n_test)

        q_mean = np.mean(Qs, axis=0)
        x_mean = np.mean(Xs, axis=0) / CENT_TO_DOLLAR
        v_mean = np.mean(Vs, axis=0) / CENT_TO_DOLLAR

        q_axis.plot(q_mean, label=f"run {i + 1}")
        x_axis.plot(x_mean, label=f"run {i + 1}")
        v_axis.plot(v_mean, label=f"run {i + 1}")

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

    if q_mean.shape[0] < 10:
        ticks = [i for i in range(0, q_mean.shape[0])]

        q_axis.set_xticks(ticks)
        x_axis.set_xticks(ticks)
        v_axis.set_xticks(ticks)

    q_axis.legend()
    x_axis.legend()
    v_axis.legend()

    if save_mode:
        plt.savefig(f"{image_folder_name}/visualization_all")
        plt.close()
    else:
        plt.show()

    vec_env.close()


def plot_stability(
    agents, env, args, info, Q=2, save_mode=True, folder_name=None, n_resets=10
):
    """
    Plots three figures displaying the stability of DDQN runs.

    Parameters
    ----------
    agents : list
        a list of agents
    env : object
        a vec:_env
    args : dict
        a dict containing parameters
    info : dict
        a dict containing parameters
    Q : int
        the inventory levels the stabilty will be shown for (-Q,Q)
    save_mode : bool
        whether or not the figures should be saved or displayed
    folder_name : str
        where the figures will be saved
    n_resets : int
        how many resets that the values should be averaged over

    Returns
    -------
    None
    """
    mean_std_matrix = np.zeros((2 * Q + 1, int(args["T"] / args["dt"] + 1)))
    mean_unique_matrix = mean_std_matrix.copy()
    mean_error_matrix = mean_std_matrix.copy()

    suffix = f"_{int(n_resets * info['num_envs'])}"

    q_s = np.arange(-Q, Q + 1)
    t_s = np.arange(int(args["T"] / args["dt"] + 1)) * args["dt"]

    # For every combination of inventory level and time, find the best
    # action based on the given states

    statess = [env.reset() for _ in range(n_resets)]
    for n, states in enumerate(statess):
        std_matrix = np.zeros((2 * Q + 1, int(args["T"] / args["dt"] + 1)))
        unique_matrix = std_matrix.copy()
        error_matrix = std_matrix.copy()

        for i, q in enumerate(q_s):
            for j, t in enumerate(t_s):
                for state in states:
                    state[0] = q / 100
                    state[1] = t / args["T"]

                std_matrix[i, j] = get_standard_deviation(agents, states)
                unique_matrix[i, j] = get_n_unique_actions(agents, states)
                error_matrix[i, j] = get_n_errors(agents, states)

        mean_std_matrix += std_matrix
        mean_unique_matrix += unique_matrix
        mean_error_matrix += error_matrix

    mean_std_matrix = pd.DataFrame(mean_std_matrix / n_resets)
    mean_unique_matrix = pd.DataFrame(mean_unique_matrix / n_resets)
    mean_error_matrix = pd.DataFrame(mean_error_matrix / n_resets)

    mean_std_matrix = mean_std_matrix.set_axis(t_s, axis=1)
    mean_unique_matrix = mean_unique_matrix.set_axis(t_s, axis=1)
    mean_error_matrix = mean_error_matrix.set_axis(t_s, axis=1)

    mean_std_matrix.index = q_s
    mean_unique_matrix.index = q_s
    mean_error_matrix.index = q_s

    plt.figure()

    fig_std = sns.heatmap(mean_std_matrix)
    fig_std.set_title("Average standard deviation of optimal actions")
    fig_std.set_ylabel("inventory (q)")
    fig_std.set_xlabel("time (t)")

    if save_mode:
        plt.savefig(f"{folder_name}/heatmap_standard_deviation{suffix}")
        plt.close()
    else:
        plt.show()

    plt.figure()

    fig_unique = sns.heatmap(mean_unique_matrix, vmin=1, vmax=len(agents))
    fig_unique.set_title("Average number of unique optimal actions")
    fig_unique.set_ylabel("inventory (q)")
    fig_unique.set_xlabel("time (t)")

    if save_mode:
        plt.savefig(f"{folder_name}/heatmap_n_unique_actions{suffix}")
        plt.close()
    else:
        plt.show()

    plt.figure()

    fig_errors = sns.heatmap(mean_error_matrix, vmin=0, vmax=len(agents))
    fig_errors.set_title("Average number of actions not agreeing with mean strategy")
    fig_errors.set_ylabel("inventory (q)")
    fig_errors.set_xlabel("time (t)")

    if save_mode:
        plt.savefig(f"{folder_name}/heatmap_n_errors{suffix}")
        plt.close()
    else:
        plt.show()


def get_standard_deviation(agents, states):
    """
    Returns the standard deviation of optimal q-values for a given list of agents.

    Parameters
    ----------
    agents : list
        a list of agents
    states : list
        a list of states

    Returns
    -------
    q_std : np.array
        an array with average standard deviations
    """
    opt_actions = mean_opt_action([states], agents, batch=True)

    q_values = []

    for agent in agents:
        q_values.append(
            agent.get_q(states, False)[np.arange(len(opt_actions)), opt_actions]
        )

    q_std = np.mean(np.std(q_values, axis=0))

    return q_std


def get_n_errors(agents, states):
    """
    Returns the number of runs that doesnt agree with the mean strategy.

    Parameters
    ----------
    agents : list
        a list of agents
    states : list
        a list of states

    Returns
    -------
    n_errors_mean : np.array
        an array with the average number of errors
    """
    mean_opt_actions = mean_opt_action([states], agents, batch=True)

    n_errors = 0

    for agent in agents:
        opt_actions = np.argmax(agent.get_q(states, False), axis=1)

        n_errors += opt_actions != mean_opt_actions

    n_errors_mean = np.mean(n_errors)

    return n_errors_mean


def get_n_unique_actions(agents, states):
    """
    Returns the number of unqiue optimal actions.

    Parameters
    ----------
    agents : list
        a list of agents
    states : list
        a list of states

    Returns
    -------
    n_unique_mean : np.array
        an array with the average number of unique actions
    """
    opt_actions = []

    for agent in agents:
        opt_actions.append(np.argmax(agent.get_q(states, False), axis=1))

    opt_actions = np.array(opt_actions)

    n_unique = 0

    for col in range(opt_actions.shape[1]):
        n_unique += len(set(opt_actions[:, col]))

    n_unique_mean = n_unique / len(states)

    return n_unique_mean


# =================
# ===== BATCH =====
# =================


def setup_batch_env(args, env_function, num_envs=1, seed=0):
    """
    Setting up batch environment

    Parameters
    ----------
    info : dict containing info of environment
    env_function : function to create a single environment
    num_envs : number of environments to create
    seed : integer of seed

    Returns
    -------
    vec_env
    """
    # Set different random seeds for different subprocesses.
    # If seed=0 and processes=4, subprocess seeds are [0, 1, 2, 3].
    # If seed=1 and processes=4, subprocess seeds are [4, 5, 6, 7].
    process_seeds = np.arange(num_envs) + seed * num_envs
    assert process_seeds.max() < 2**32

    # start = time.time()

    def make_env(idx):
        # Use different random seeds for train and test envs
        process_seed = int(process_seeds[idx])
        env_seed = process_seed
        env = env_function(args)
        env.seed(env_seed)
        return env

    vec_env = pfrl.envs.MultiprocessVectorEnv(
        [functools.partial(make_env, idx) for idx in range(num_envs)]
    )

    return vec_env


def get_env_function():
    """
    Returns a function used for creating an instance of the environment

    Parameters
    ----------
    None

    Returns
    -------
    env_function : fnc
        function used for creating an instance of the environment
    """

    def deep_env_function(args):
        """
        Returns an instance of the environment

        Parameters
        ----------
        args : dictionary
            parameters used for creating the instance

        Returns
        -------
        env : object
            an instance of the environment
        """
        from mc_model.environments.mc_environment_deep import MonteCarloEnvDeep

        # Filter out parameters that are specific to MonteCarloEnv (Q-learning) 
        # but not accepted by MonteCarloEnvDeep (DDQN)
        incompatible_params = ['num_inv_buckets', 'num_time_buckets', 'kappa', 'MO_action', 't_0']
        filtered_args = {k: v for k, v in args.items() if k not in incompatible_params}
        
        EnvClass = MonteCarloEnvDeep
        env = EnvClass(**filtered_args)
        return env

    return deep_env_function


# ========================================
# ===== CHECKPOINT EVALUATION & CLEANUP =====
# ========================================


def _evaluate_checkpoint_worker(checkpoint_path, parent_dir, n_test, gpu):
    """
    Worker function for parallel checkpoint evaluation.
    Must be a top-level function (not a closure) to be picklable for multiprocessing.
    
    Parameters
    ----------
    checkpoint_path : str
        Path to checkpoint directory
    parent_dir : str
        Parent directory containing arguments.pkl
    n_test : int
        Number of test episodes
    gpu : int
        GPU ID (-1 for CPU)
    
    Returns
    -------
    tuple : (checkpoint_path, mean_reward, std_reward)
    """
    try:
        # Load args and info from parent directory
        if not parent_dir.endswith(os.sep):
            parent_dir = parent_dir + os.sep
        args, info = load_arguments(parent_dir)
        return evaluate_single_checkpoint(checkpoint_path, args, info, n_test, gpu)
    except Exception as e:
        logger.error("Worker failed for checkpoint %s: %s", checkpoint_path, str(e))
        import traceback
        logger.error(traceback.format_exc())
        return (checkpoint_path, -np.inf, 0.0)


def evaluate_single_checkpoint(checkpoint_path, args, info, n_test=100, gpu=-1, eval_num_envs=None):
    """
    Evaluate a single checkpoint and return its mean reward.
    
    Parameters
    ----------
    checkpoint_path : str
        Path to the checkpoint directory
    args : dict
        Environment arguments
    info : dict
        Training info (for agent setup)
    n_test : int
        Number of test episodes
    gpu : int
        GPU ID (-1 for CPU)
    eval_num_envs : int or None
        Number of parallel environments for evaluation. If None, uses info["num_envs"].
        Use 1 for sequential evaluation to avoid nested multiprocessing issues.
    
    Returns
    -------
    tuple : (checkpoint_path, mean_reward, std_reward)
    """
    try:
        # Create environment and agent
        env_function = get_env_function()
        sample_env = env_function(args)
        # Use a unique seed per checkpoint to avoid conflicts in parallel execution
        # Ensure seed is small enough that process_seeds.max() < 2**32
        # process_seeds = np.arange(num_envs) + seed * num_envs
        # max(process_seeds) = (num_envs - 1) + seed * num_envs < 2**32
        # So: seed < (2**32 - num_envs) / num_envs
        import hashlib
        num_envs = eval_num_envs if eval_num_envs is not None else info["num_envs"]
        max_seed = int((2**32 - num_envs) / num_envs) - 1
        seed = int(hashlib.md5(checkpoint_path.encode()).hexdigest()[:8], 16) % max_seed
        vec_env = setup_batch_env(args, env_function, num_envs=num_envs, seed=seed)
        
        # Setup agent and load checkpoint
        agent = setup_ddqn_agent(vec_env, info, gpu)
        agent.load(checkpoint_path)
        
        # Evaluate
        rewards = compute_reward_agent_batch(
            agent, vec_env, n_test, int(args["T"] / args["dt"])
        ).reshape(-1) / args["reward_scale"]
        
        mean_reward = float(np.mean(rewards))
        std_reward = float(np.std(rewards))
        
        vec_env.close()
        
        return (checkpoint_path, mean_reward, std_reward)
    except Exception as e:
        logger.error("Failed to evaluate checkpoint %s: %s", checkpoint_path, str(e))
        import traceback
        logger.error(traceback.format_exc())
        return (checkpoint_path, -np.inf, 0.0)


def _evaluate_checkpoint_worker(checkpoint_path, parent_dir, n_test, gpu, eval_num_envs):
    """
    Worker function for parallel checkpoint evaluation.
    Must be a top-level function (not a closure) to be picklable.
    """
    try:
        # Load args and info from parent directory
        if not parent_dir.endswith(os.sep):
            parent_dir = parent_dir + os.sep
        args, info = load_arguments(parent_dir)
        return evaluate_single_checkpoint(checkpoint_path, args, info, n_test, gpu, eval_num_envs)
    except Exception as e:
        logger.error("Worker failed for checkpoint %s: %s", checkpoint_path, str(e))
        return (checkpoint_path, -np.inf, 0.0)


def evaluate_all_checkpoints(
    model_folder_path, 
    n_test=100, 
    gpu=-1, 
    n_workers=None,
    checkpoint_pattern="*_checkpoint*",
    eval_num_envs=None,
    max_checkpoints=None
):
    """
    Evaluate all checkpoints in a folder and return results sorted by mean reward.
    Uses parallel evaluation if n_workers > 1.
    
    Parameters
    ----------
    model_folder_path : str
        Path to folder containing checkpoints
    n_test : int
        Number of test episodes per checkpoint
    gpu : int
        GPU ID (-1 for CPU)
    n_workers : int or None
        Number of parallel workers (None = use all CPUs, 1 = sequential)
        WARNING: Using >1 workers with MultiprocessVectorEnv can cause deadlocks
        due to nested multiprocessing. Use 1 for sequential evaluation.
    checkpoint_pattern : str
        Glob pattern to match checkpoint directories
    eval_num_envs : int or None
        Number of parallel environments per checkpoint evaluation. If None, uses
        the original num_envs from training. Use 1 to avoid nested multiprocessing.
    max_checkpoints : int or None
        Maximum number of checkpoints to evaluate. If None, evaluates all.
        If specified, evaluates the most recent checkpoints (by modification time).
    
    Returns
    -------
    results : list of tuples
        [(checkpoint_path, mean_reward, std_reward), ...] sorted by mean_reward descending
    """
    import glob
    from concurrent.futures import ProcessPoolExecutor, as_completed
    
    # Find all checkpoint directories
    checkpoint_pattern_full = os.path.join(model_folder_path, checkpoint_pattern)
    checkpoint_dirs = [d for d in glob.glob(checkpoint_pattern_full) if os.path.isdir(d)]
    
    if not checkpoint_dirs:
        logger.warning("No checkpoints found matching pattern: %s", checkpoint_pattern_full)
        return []
    
    # Sort by modification time (most recent first) and optionally limit
    checkpoint_dirs.sort(key=lambda x: os.path.getmtime(x), reverse=True)
    
    if max_checkpoints is not None and max_checkpoints > 0:
        checkpoint_dirs = checkpoint_dirs[:max_checkpoints]
        logger.info("Limiting evaluation to %d most recent checkpoints", max_checkpoints)
    
    logger.info("Found %d checkpoints to evaluate", len(checkpoint_dirs))
    
    # Get parent directory for loading arguments
    parent_dir = os.path.dirname(model_folder_path)
    
    # Verify arguments file exists
    if not parent_dir.endswith(os.sep):
        parent_dir_check = parent_dir + os.sep
    else:
        parent_dir_check = parent_dir
    args_file = f"{parent_dir_check}arguments.pkl"
    if not os.path.exists(args_file):
        logger.error("Arguments file not found: %s", args_file)
        return []
    
    # Evaluate checkpoints
    if n_workers is None or n_workers > 1:
        # Parallel evaluation
        if n_workers is None:
            import multiprocessing
            n_workers = multiprocessing.cpu_count()
        
        logger.info("Evaluating %d checkpoints in parallel with %d workers...", 
                   len(checkpoint_dirs), n_workers)
        
        results = []
        logger.warning("Parallel evaluation with nested multiprocessing (MultiprocessVectorEnv) "
                      "can cause deadlocks. Consider using n_workers=1 for sequential evaluation.")
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            future_to_checkpoint = {
                executor.submit(_evaluate_checkpoint_worker, cp, parent_dir, n_test, gpu, eval_num_envs): cp 
                for cp in checkpoint_dirs
            }
            
            for i, future in enumerate(as_completed(future_to_checkpoint), 1):
                checkpoint_path = future_to_checkpoint[future]
                try:
                    result = future.result()
                    results.append(result)
                    logger.info("[%d/%d] %s: mean_reward=%.4f, std=%.4f",
                               i, len(checkpoint_dirs), 
                               os.path.basename(checkpoint_path),
                               result[1], result[2])
                except Exception as e:
                    logger.error("Checkpoint %s evaluation failed: %s", checkpoint_path, str(e))
    else:
        # Sequential evaluation
        logger.info("Evaluating %d checkpoints sequentially...", len(checkpoint_dirs))
        
        # Load args and info once for sequential evaluation
        if not parent_dir.endswith(os.sep):
            parent_dir_seq = parent_dir + os.sep
        else:
            parent_dir_seq = parent_dir
        try:
            args, info = load_arguments(parent_dir_seq)
        except Exception as e:
            logger.error("Failed to load arguments from %s: %s", parent_dir_seq, str(e))
            return []
        
        results = []
        for i, checkpoint_path in enumerate(checkpoint_dirs, 1):
            result = evaluate_single_checkpoint(checkpoint_path, args, info, n_test, gpu, eval_num_envs)
            results.append(result)
            logger.info("[%d/%d] %s: mean_reward=%.4f, std=%.4f",
                       i, len(checkpoint_dirs),
                       os.path.basename(checkpoint_path),
                       result[1], result[2])
    
    # Sort by mean reward (descending)
    results.sort(key=lambda x: x[1], reverse=True)
    
    # Print summary
    print("=" * 80)
    print("CHECKPOINT EVALUATION RESULTS")
    print("=" * 80)
    print(f"{'Rank':<6} {'Checkpoint':<40} {'Mean Reward':<15} {'Std Reward':<15}")
    print("-" * 80)
    for rank, (checkpoint_path, mean_reward, std_reward) in enumerate(results, 1):
        checkpoint_name = os.path.basename(checkpoint_path)
        print(f"{rank:<6} {checkpoint_name:<40} {mean_reward:<15.4f} {std_reward:<15.4f}")
    print("=" * 80)
    
    return results


def cleanup_checkpoints(model_folder_path, best_checkpoint_path, checkpoint_pattern="*_checkpoint*"):
    """
    Delete all checkpoint directories except the best one.
    
    Parameters
    ----------
    model_folder_path : str
        Path to folder containing checkpoints
    best_checkpoint_path : str
        Path to the best checkpoint to keep (can be relative or absolute)
    checkpoint_pattern : str
        Glob pattern to match checkpoint directories
    
    Returns
    -------
    deleted_count : int
        Number of checkpoints deleted
    """
    import glob
    import shutil
    
    # Normalize paths
    if not os.path.isabs(best_checkpoint_path):
        best_checkpoint_path = os.path.join(model_folder_path, best_checkpoint_path)
    best_checkpoint_path = os.path.normpath(best_checkpoint_path)
    
    # Find all checkpoint directories
    checkpoint_pattern_full = os.path.join(model_folder_path, checkpoint_pattern)
    checkpoint_dirs = [d for d in glob.glob(checkpoint_pattern_full) if os.path.isdir(d)]
    
    if not checkpoint_dirs:
        logger.warning("No checkpoints found matching pattern: %s", checkpoint_pattern_full)
        return 0
    
    deleted_count = 0
    kept_count = 0
    
    for checkpoint_dir in checkpoint_dirs:
        checkpoint_normalized = os.path.normpath(checkpoint_dir)
        
        # Skip if this is the best checkpoint (exact match or best is parent/child)
        if (checkpoint_normalized == best_checkpoint_path or
            best_checkpoint_path in checkpoint_normalized or
            checkpoint_normalized in best_checkpoint_path):
            kept_count += 1
            logger.debug("Keeping checkpoint: %s", checkpoint_dir)
            continue
        
        # Delete the checkpoint
        try:
            shutil.rmtree(checkpoint_dir)
            deleted_count += 1
            logger.info("Deleted checkpoint: %s", os.path.basename(checkpoint_dir))
        except OSError as e:
            logger.warning("Failed to delete checkpoint %s: %s", checkpoint_dir, str(e))
    
    logger.info("Cleanup complete: kept %d checkpoint(s), deleted %d checkpoint(s)",
               kept_count, deleted_count)
    
    return deleted_count
