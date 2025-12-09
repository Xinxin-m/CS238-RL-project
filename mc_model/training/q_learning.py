from cProfile import label
import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from mc_model.utils.plotting import heatmap_Q, show_Q
from mc_model.environments.mc_environment import *
from collections import defaultdict, OrderedDict
import os
import random
import time as t
from datetime import timedelta

'''
q_learning.py: Implements tabular Q-learning
tabular_Q_learning() - Core Q-learning algorithm
Q_learning_multiple() - Runs multiple independent training runs
'''

def tabular_Q_learning(
    env,
    n=1e4,
    alpha_start=0.1,
    alpha_end=0.00005,
    epsilon_start=1,
    epsilon_end=0.05,
    epsilon_cutoff=0.25,
    gamma=1,
):
    """
    Performs tabular Q-learning.

    Parameters
    ----------
    epsilon_cutoff : float
        Proportion of episodes at which epsilon_end is reached
    gamma : float
        Discount factor

    Returns
    -------
    Q_tab : defaultdict
        Q-values for all state-action pairs
    rewards_average : list
        Episode rewards during training
    Q_zero_average : list
        Average state-values at (0,0)
    x_values : list
        Episode indices for plotting
    """

    Q_tab = defaultdict(lambda: np.zeros(env._get_action_space_shape()))

    state_action_count = defaultdict(lambda: np.zeros(env._get_action_space_shape()))

    rewards_average = []  # to save the rewards

    Q_zero_average = []

    x_values = []

    reward_grouped = []
    Q_zero_grouped = []

    decreasing_factor = (alpha_end / alpha_start) ** (1 / n)

    alpha = alpha_start

    # ----- SIMULATING -----
    start_time = t.time()

    for episode in range(int(n)):
        # epsilon greedy policy
        epsilon = linear_decreasing(
            episode, n, epsilon_start, epsilon_end, epsilon_cutoff
        )

        # update learning rate
        alpha = exponential_decreasing(alpha, factor=decreasing_factor)

        # Reset the environment
        env.reset()
        episode_reward = 0

        while env.t < env.T:  # As long as the episode isn't over
            state = env.state()

            explore = random.random() < epsilon

            if (
                state not in list(Q_tab.keys()) or explore
            ):  # Random if explore or unvisisted
                action = env.action_space.sample()
            else:  # Maximum otherwise
                action = tuple_action_to_dict(
                    np.unravel_index(Q_tab[state].argmax(), Q_tab[state].shape)
                )

            new_state, action_reward = env.step(
                action
            )  # Get the new state and the reward

            action = dict_action_to_tuple(action)

            episode_reward += action_reward

            state_action_count[state][action] += 1

            # Update the Q table
            Q_tab[state][action] = Q_tab[state][action] + alpha * (
                action_reward
                + gamma * (np.max(Q_tab[new_state]) - Q_tab[state][action])
            )

        # Save the reward
        reward_grouped.append(episode_reward)

        # Save the best Q-value
        Q_zero_grouped.append(np.max(Q_tab[(0, 1)]))

        # Printing every 20% of total episodes
        if (episode + 1) % (0.20 * n) == 0:
            percentage = "{:.0%}".format((episode + 1) / n)

            time_remaining = str(
                timedelta(
                    seconds=round(
                        (t.time() - start_time) / (episode + 1) * (n - episode - 1), 2
                    )
                )
            )

            print(
                "\tEpisode",
                episode + 1,
                "(" + percentage + "),",
                time_remaining,
                "remaining of this run",
            )

        if episode % (max(n / 1e4, 5)) == 0 or episode == n - 1:
            rewards_average.append(np.mean(reward_grouped))

            Q_zero_average.append(np.mean(Q_zero_grouped))

            x_values.append(episode)

            reward_grouped = []
            Q_zero_grouped = []

    return Q_tab, rewards_average, Q_zero_average, x_values


def dict_action_to_tuple(dict):
    """Converts action from dict to tuple form."""

    return tuple(
        np.append(dict["depths"] - 1, dict["market order"])
    )  # -1 to make it start from zero


def tuple_action_to_dict(tuple):
    """Converts action from tuple to dict form."""

    return OrderedDict(
        {"depths": np.array([tuple[0] + 1, tuple[1] + 1]), "market order": tuple[2]}
    )


def exponential_decreasing(value, factor=0.9999):
    """Returns value * factor (exponential decay)."""

    return value * factor


def linear_decreasing(episode, n, start, end, cutoff):
    """
    Linear decay: start -> end over cutoff*n episodes, then constant.

    Parameters
    ----------
    cutoff : float
        Proportion of episodes over which decay occurs
    """

    if episode < cutoff * n:
        value = start + (end - start) * episode / (cutoff * n)
    else:
        value = end

    return value


def save_Q(
    Q,
    args,
    n,
    rewards_average,
    Q_zero_average,
    x_values,
    suffix="",
    folder_mode=False,
    folder_name=None,
):
    """
    Saves Q-table and training statistics to pkl file.

    Returns
    -------
    file_name : str
        Path where file was saved
    """

    # Create the file
    if folder_mode:
        try:
            os.makedirs("results/mc_model/" + folder_name)
        except:
            print("THE FOLDER", folder_name, "ALREADY EXISTS")

        file_name = (
            "results/mc_model/"
            + folder_name
            + "/"
            + fetch_table_name(args, n, suffix)
            + ".pkl"
        )

    else:
        file_name = (
            "results/mc_model/q_tables/" + fetch_table_name(args, n, suffix) + ".pkl"
        )

    file = open(file_name, "wb")

    # Save the values in the file
    pickle.dump([dict(Q), args, n, rewards_average, Q_zero_average, x_values], file)
    file.close()

    return file_name


def load_Q(filename, default=True, folder_mode=False, folder_name=None):
    """
    Loads Q-table from pkl file.

    Parameters
    ----------
    default : bool
        If True, returns defaultdict; otherwise dict
    """

    # Try multiple possible locations for the Q-table file
    possible_paths = []
    cwd = os.getcwd()
    
    # Always check current working directory first
    possible_paths.append(os.path.join(cwd, filename + ".pkl"))
    
    if folder_mode:
        if folder_name == "" or folder_name is None:
            # Check common locations when folder_name is empty
            possible_paths.extend([
                os.path.join(cwd, "mc_model", "results", "mc_model", filename + ".pkl"),
                os.path.join(cwd, "mc_model", filename + ".pkl"),
                "mc_model/results/mc_model/" + filename + ".pkl",
                "mc_model/" + filename + ".pkl",
            ])
        else:
            # folder_name could be a full path, relative path, or just a folder name
            # If it's already a full path to the file
            if folder_name.endswith(".pkl"):
                possible_paths.append(folder_name)
            # If it's a full absolute path to a folder
            elif os.path.isabs(folder_name):
                possible_paths.append(os.path.join(folder_name, filename + ".pkl"))
            # If it's a relative path or folder name
            else:
                # Try as relative path from current directory
                possible_paths.append(os.path.join(cwd, folder_name, filename + ".pkl"))
                # Try as relative path
                possible_paths.append(os.path.join(folder_name, filename + ".pkl"))
                # Try in results/mc_model/ structure
                possible_paths.extend([
                    f"results/mc_model/{folder_name}/{filename}.pkl",
                    f"mc_model/results/mc_model/{folder_name}/{filename}.pkl",
                ])
    else:
        # When folder_mode is False, check default q_tables location
        possible_paths.extend([
            os.path.join(cwd, "results", "mc_model", "q_tables", filename + ".pkl"),
            os.path.join(cwd, "mc_model", "results", "mc_model", "q_tables", filename + ".pkl"),
            "results/mc_model/q_tables/" + filename + ".pkl",
            "mc_model/results/mc_model/q_tables/" + filename + ".pkl",
        ])
    
    # Try to find the file in one of the possible locations
    file_path = None
    for path in possible_paths:
        if os.path.exists(path):
            file_path = path
            break
    
    # Load the file
    if file_path is not None:
        try:
            file = open(file_path, "rb")
        except Exception as e:
            # Fallback to trying filename directly
            try:
                file = open(filename, "rb")
            except:
                raise FileNotFoundError(
                    f"Could not find Q-table file {filename}.pkl. Tried the following paths:\n" +
                    "\n".join(f"  - {p}" for p in possible_paths) +
                    f"\nCurrent working directory: {cwd}"
                )
    else:
        # If none of the paths exist, try filename directly as last resort
        try:
            file = open(filename, "rb")
        except:
            raise FileNotFoundError(
                f"Could not find Q-table file {filename}.pkl. Tried the following paths:\n" +
                "\n".join(f"  - {p}" for p in possible_paths) +
                f"\nCurrent working directory: {cwd}"
            )

    Q_raw, args, n, rewards_average, Q_zero_average, x_values = pickle.load(file)

    # If we don't want a defaultdict, just return a dict
    if not default:
        return Q_raw

    # Find d
    dim = Q_raw[(0, 1)].shape[0]

    # Transform to a default_dict
    Q_loaded = defaultdict(lambda: np.zeros((dim, dim)))
    Q_loaded.update(Q_raw)

    return Q_loaded, args, n, rewards_average, Q_zero_average, x_values


def fetch_table_name(args, n, suffix=""):
    """Creates filename from parameters: Q_{param1}{val1}_..._n{episodes}_{suffix}"""

    # Creates the table names based on the chosen parameters
    return (
        "Q_"
        + "_".join(
            [
                list(args.keys())[i] + str(list(args.values())[i])
                for i in range(len(args.values()))
            ]
        )
        + "_n"
        + str(int(n))
        + "_"
        + str(suffix)
    )


def plot_rewards(average_rewards, x_values):
    """Plots reward over episodes."""

    plt.figure()
    plt.plot(x_values, average_rewards, label="reward")
    plt.ylabel("Reward")
    plt.xlabel("episode")
    plt.title("Rewards during training")
    plt.legend()
    plt.show()


def plot_Q_zero(Q_zero, x_values):
    """Plots Q[(0,0)] over episodes."""

    plt.figure()
    plt.plot(x_values, Q_zero, label="Q[(0,0)]")
    plt.ylabel("reward of best action")
    plt.xlabel("episode")
    plt.title("Best Q-value from the start for every epsiode")
    plt.legend()
    plt.show()


def save_parameters(model_parameters, Q_learning_parameters, folder_name):
    """Saves model and Q-learning parameters to parameters.txt"""

    file_path = "results/mc_model/" + folder_name + "/parameters.txt"

    with open(file_path, "w") as f:
        f.write("MODEL PARAMETERS\n")
        for key in list(model_parameters.keys()):
            f.write(str(key) + " : " + str(model_parameters[key]) + "\n")

        f.write("\nQ-LEARNING PARAMETERS\n")
        for key in list(Q_learning_parameters.keys()):
            f.write(str(key) + " : " + str(Q_learning_parameters[key]) + "\n")


def Q_learning_multiple(
    args, Q_learning_args, n=1e5, n_runs=5, folder_mode=True, folder_name=None
):
    """
    Runs multiple independent Q-learning training runs.

    Returns
    -------
    file_names : list
        List of saved Q-table file paths
    """

    suffixes = np.arange(n_runs) + 1

    Q_learning_args["n"] = n

    file_names = []

    start_time = t.time()

    for i, suffix in enumerate(suffixes):
        print("RUN", suffix, "IN PROGRESS...")
        start_time_sub = t.time()

        env = MonteCarloEnv(**args)

        Q_tab, rewards_average, Q_zero_average, x_values = tabular_Q_learning(
            env, **Q_learning_args
        )

        file_names.append(
            save_Q(
                Q_tab,
                args,
                n,
                rewards_average,
                Q_zero_average,
                x_values,
                suffix,
                folder_mode=folder_mode,
                folder_name=folder_name,
            )
        )

        # Calculate run time for the single run
        run_time = str(timedelta(seconds=round(t.time() - start_time_sub, 2)))
        print("...FINISHED IN", run_time)

        # Calculate the remaining time
        if suffix < len(suffixes):
            remaining_time = str(
                timedelta(
                    seconds=round(
                        (len(suffixes) - suffix) * (t.time() - start_time_sub), 2
                    )
                )
            )
            print(remaining_time, "REMAINING OF THE TRAINING")

        print("=" * 40)

    # Print the total training time for all runs
    total_time = str(timedelta(seconds=round(t.time() - start_time, 2)))
    print("FULL TRAINING COMPLETED IN", total_time)

    if folder_mode:
        save_parameters(args, Q_learning_args, folder_name)

    return file_names
