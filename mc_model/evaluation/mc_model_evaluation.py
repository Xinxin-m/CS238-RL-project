from mc_model.training. q_learning import (
    load_Q,
    show_Q,
    Q_learning_multiple,
    tuple_action_to_dict,
    heatmap_Q,
    fetch_table_name,
)
from mc_model.environments.mc_environment import MonteCarloEnv
from mc_model.utils.plotting import heatmap_Q_std, heatmap_Q_n_errors
import numpy as np
import matplotlib.pyplot as plt
from tabulate import tabulate
from collections import defaultdict

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def _simulate_rewards(env, n_episodes, action_selector):
    """
    Run n_episodes under the provided action selector and return the reward list.
    action_selector(env) must return a valid action for the current environment.
    """

    rewards = []
    for _ in range(int(n_episodes)):
        env.reset()
        disc_reward = 0

        while env.t < env.T:
            action = action_selector(env)
            _, step_reward = env.step(action)
            disc_reward += step_reward

        rewards.append(disc_reward)

    return rewards


def evaluate_Q_matrix(
    matrix_path,
    n,
    folder_mode=False,
    folder_name=None,
    Q_tab=None,
    args=None,
    return_X_Q_V=False,
):
    """
    returns the rewards for n runs based on a given Q-table

    Parameters
    ----------
    matrix_path : str
        the file path for the Q-table to be evaluated
    n : int
        how many episodes that will be simulated
    folder_mode : bool
        whether or not things should be loaded/saved to files
    folder_name : str
        where files are saved
    Q_tab : object
        a Q-table, if not given, one will be loaded
    args : dict
        a dictionary with arguments used for the environment
    return_X_Q_V : bool
        whether or not cash, inventory and value process should be returned

    Returns
    -------
    rewards : list
        a list of all the simulated rewards
    opt_action : tuple
        the best action at (0,0)
    Q_star : float
        the state-value at (0,0)
    Qs : np.array
        an array with inventory values
    Xs : np.array
        an array with cash values
    Vs : np.array
        an array with current value of position
    """

    if Q_tab is None:
        Q_tab, args, _, _, _, _ = load_Q(
            matrix_path, folder_mode=folder_mode, folder_name=folder_name
        )

    env = MonteCarloEnv(**args, debug=False)

    Qs = np.zeros((int(n), int(env.T / env.dt)))
    Xs = np.zeros((int(n), int(env.T / env.dt)))
    Vs = np.zeros((int(n), int(env.T / env.dt)))

    rewards = list()

    for episode in range(int(n)):
        env.reset()
        disc_reward = 0

        while env.t < env.T:
            state = env.state()

            action = np.unravel_index(Q_tab[state].argmax(), Q_tab[state].shape)

            action = tuple_action_to_dict(action)

            new_state, action_reward = env.step(
                action
            )  # Get the new state and the reward

            disc_reward += action_reward  # * (gamma ** env.t)  # Discounting with gamma

            Qs[episode, int(env.t / env.dt - 1)] = env.Q_t
            Xs[episode, int(env.t / env.dt - 1)] = env.X_t
            Vs[episode, int(env.t / env.dt - 1)] = env.H_t + env.X_t

        rewards.append(disc_reward)

    start_state = (0, 1)

    opt_action = np.unravel_index(Q_tab[start_state].argmax(), Q_tab[start_state].shape)
    Q_star = Q_tab[start_state][opt_action]

    if not return_X_Q_V:
        return rewards, opt_action, Q_star

    return rewards, opt_action, Q_star, Qs, Xs, Vs


def evaluate_constant_strategy(args_environment, n=1000, c=1):
    """
    returns the rewards for n runs based on the constant strategy - c ticks from the mid price

    Parameters
    ----------
    args_environment : dict
        the parameters used for the environment
    n : int
        how many episodes that will be simulated
    c : int
        the number of ticks away from the mid price

    Returns
    -------
    rewards : list
        a list of all the simulated rewards
    """

    env = MonteCarloEnv(**args_environment, debug=False)

    constant_action = tuple_action_to_dict((c, c, 0))

    return _simulate_rewards(
        env,
        n,
        action_selector=lambda _: constant_action,
    )


def evaluate_random_strategy(args_environment, n=1000):
    """
    returns the rewards for n runs based on a random strategy

    Parameters
    ----------
    args_environment : dict
        the parameters used for the environment
    n : int
        how many episodes that will be simulated

    Returns
    -------
    rewards : list
        a list of all the simulated rewards
    """

    env = MonteCarloEnv(**args_environment, debug=False)

    return _simulate_rewards(
        env,
        n,
        action_selector=lambda environment: environment.action_space.sample(),
    )


def evaluate_strategies_multiple_Q(
    file_names,
    args,
    mean_rewards,
    Q_mean,
    n_test=1e2,
    c=1,
    folder_mode=False,
    folder_name=None,
    save_mode=False,
):
    """
    compares different strategies with boxplots and a table with mean and rewards

    Parameters
    ----------
    file_names : list
        a list with the paths for the Q-tables
    args : dict
        the parameters used for the environment
    mean_rewards : list
        the mean rewards of the Q-tables tested
    n_test : int
        the number of episodes the strategies are evaluated for
    c : int
        the number of ticks the constant strategies uses
    folder_mode : bool
        whether or not things should be loaded/saved to files
    folder_name : str
        where files are saved
    save_mode : bool
        whether or not table and figures should be saved or displayed

    Returns
    -------
    None
    """

    args_environment = args

    # Get the constant rewards
    rewards_constant = evaluate_constant_strategy(args_environment, n=n_test, c=c)
    print(".", end="")

    # Get the random rewards
    rewards_random = evaluate_random_strategy(args_environment, n=n_test)
    print(".", end="")

    # Get the best Q-learning rewards
    best_idx = np.argmax(mean_rewards)
    rewards_Q_learning_best, _, _ = evaluate_Q_matrix(
        file_names[best_idx], n=n_test, folder_mode=folder_mode, folder_name=folder_name
    )
    print(".", end="")

    # Get the average Q-learning  rewards
    rewards_Q_learning_average, _, _ = evaluate_Q_matrix(
        None,
        n=n_test,
        folder_mode=folder_mode,
        folder_name=folder_name,
        Q_tab=Q_mean,
        args=args,
    )
    print(".", end="")

    data = [
        rewards_constant,
        rewards_random,
        rewards_Q_learning_best,
        rewards_Q_learning_average,
    ]

    labels = [
        "constant (d=" + str(c) + ")",
        "random",
        "Q_learning (best run)",
        "Q_learning (average)",
    ]

    headers = ["strategy", "mean reward", "std reward"]
    rows = []
    for i, label in enumerate(labels):
        rows.append([label, np.mean(data[i]), np.std(data[i])])

    if save_mode:
        with open(
            "results/mc_model/" + folder_name + "/" "table_benchmarking", "w"
        ) as f:
            f.write(tabulate(rows, headers=headers))
    else:
        print("Results:\n")
        print(tabulate(rows, headers=headers))

    plt.figure(figsize=(12, 5))
    plt.boxplot(data, labels=labels)
    plt.title("Comparison of different strategies")
    plt.ylabel("reward")

    if save_mode:
        plt.savefig("results/mc_model/" + folder_name + "/" "box_plot_benchmarking")
        plt.close()
    else:
        plt.show()


def evaluate_strategies_single_Q(file_name, args, n_test=100, c=1):
    """
    compares different strategies with boxplots and a table with mean and rewards

    Parameters
    ----------
    file_names : list
        a list with the paths for the Q-tables
    args : dict
        the parameters used for the environment
    n_test : int
        the number of episodes the strategies are evaluated for
    c : int
        the number of ticks the constant strategies uses
    """

    args_environment = args

    if args is not None:
        # Get the constant rewards
        rewards_constant = evaluate_constant_strategy(args_environment, n=n_test, c=c)

        # Get the random rewards
        rewards_random = evaluate_random_strategy(args_environment, n=n_test)

    # Get the best Q-learning rewards
    rewards_Q_learning_best, _, _ = evaluate_Q_matrix(file_name, n=n_test)

    if args is not None:
        data = [rewards_constant, rewards_random, rewards_Q_learning_best]

        labels = ["constant (d=" + str(c) + ")", "random", "Q_learning (best run)"]

    else:
        data = [rewards_Q_learning_best]

        labels = ["Q_learning (best run)"]

    headers = ["strategy", "mean reward", "std reward"]
    rows = []
    for i, label in enumerate(labels):
        rows.append([label, np.mean(data[i]), np.std(data[i])])

    print("Results:\n")
    print(tabulate(rows, headers=headers))

    plt.figure(figsize=(12, 5))
    plt.boxplot(data, labels=labels)
    plt.title("Comparison of different strategies")
    plt.ylabel("reward")
    plt.show()


def compare_Q_learning_runs(
    file_names,
    n_test=1e2,
    folder_mode=False,
    folder_name=None,
    save_mode=False,
    dt=1,
    time_per_episode=1,
    args=None,
    c=1,
):
    """
    compares different Q-learning runs with boxplots and a table with mean and rewards.
    Also includes constant and random strategies for comparison.

    Parameters
    ----------
    file_names : list
        a list with the paths for the Q-tables
    n_test : int
        the number of episodes the strategies are evaluated for
    folder_mode : bool
        whether or not things should be loaded/saved to files
    folder_name : str
        where files are saved
    save_mode : bool
        whether or not table and figures should be saved or displayed
    dt : int
        the size of the time step
    time_per_episode : int
        T, the length of the episode
    args : dict, optional
        the parameters used for the environment. If None, will be loaded from first file
    c : int
        the number of ticks the constant strategy uses (default: 1)

    Returns
    -------
    np.array
        Mean rewards for each Q-learning run (excluding constant and random strategies)
    """

    data = []
    actions = []
    q_values = []

    # Load args from first file if not provided
    if args is None:
        _, args, _, _, _, _ = load_Q(
            file_names[0], folder_mode=folder_mode, folder_name=folder_name
        )

    for file_name in file_names:
        print(".", end="")

        reward, action, q_value = evaluate_Q_matrix(
            file_name, n=n_test, folder_mode=folder_mode, folder_name=folder_name
        )
        data.append(reward)
        actions.append(action)
        q_values.append(q_value)

    # Evaluate constant and random strategies with the same n_test episodes
    print(".", end="")
    rewards_constant = evaluate_constant_strategy(args, n=n_test, c=c)
    data.append(rewards_constant)
    actions.append(None)  # No optimal action for constant strategy
    q_values.append(None)  # No Q-value for constant strategy

    print(".", end="")
    rewards_random = evaluate_random_strategy(args, n=n_test)
    data.append(rewards_random)
    actions.append(None)  # No optimal action for random strategy
    q_values.append(None)  # No Q-value for random strategy

    labels = [f"run {i + 1}" for i in range(len(file_names))]
    labels.append(f"constant (d={c})")
    labels.append("random")

    headers = [
        "run",
        "mean reward",
        "std reward",
        "reward per action",
        "reward per second",
        "Q(0,0)",
        "opt action",
    ]
    rows = []

    for i, label in enumerate(labels):
        q_val_display = q_values[i] if q_values[i] is not None else "N/A"
        action_display = actions[i] if actions[i] is not None else "N/A"
        rows.append(
            [
                label,
                np.mean(data[i]),
                np.std(data[i]),
                np.mean(data[i]) / (time_per_episode / dt),
                np.mean(data[i]) / time_per_episode,
                q_val_display,
                action_display,
            ]
        )

    if save_mode:
        output_path = os.path.join(
            "results", "mc_model", folder_name, "table_different_runs"
        )
        with open(output_path, "w") as f:
            f.write(tabulate(rows, headers=headers))
    else:
        print("Results:\n")
        print(tabulate(rows, headers=headers))
        print()

    plt.figure(figsize=(12, 5))
    plt.boxplot(data, labels=labels)
    plt.title("Comparison of different Q-learning runs")
    plt.ylabel("reward")

    if save_mode:
        plt.savefig("results/mc_model/" + folder_name + "/" "box_plot_different_runs")
        plt.close()
    else:
        plt.show()

    # Return only the mean rewards for Q-learning runs (exclude constant and random)
    return np.mean(data[:len(file_names)], axis=1)


def plot_rewards_multiple(file_names, folder_mode=False, folder_name=None, save_mode=False):
    """
    plots the reward and average q-value during training

    Parameters
    ----------
    matrix_path : str
        the file path for the Q-table to be evaluated
    n : int
        how many episodes that will be simulated
    folder_mode : bool
        whether or not things should be loaded/saved to files
    folder_name : str
        where files are saved
    save_mode : bool
        whether or not table and figures should be saved or displayed

    Returns
    -------
    None
    """

    reward_matrix = []
    Q_zero_matrix = []

    for file_name in file_names:
        _, _, _, rewards_average, Q_zero_average, x_values = load_Q(
            file_name, folder_mode=folder_mode, folder_name=folder_name
        )

        reward_matrix.append(rewards_average)
        Q_zero_matrix.append(Q_zero_average)

    reward_matrix = np.array(reward_matrix)
    Q_zero_matrix = np.array(Q_zero_matrix)

    reward_mean = np.mean(reward_matrix, axis=0)
    reward_std = np.std(reward_matrix, axis=0)

    Q_zero_mean = np.mean(Q_zero_matrix, axis=0)
    Q_zero_std = np.std(Q_zero_matrix, axis=0)

    reward_area = np.array([reward_std, -reward_std]) + reward_mean
    Q_zero_area = np.array([Q_zero_std, -Q_zero_std]) + Q_zero_mean

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7))

    # Plot the rewards
    ax1.fill_between(
        x_values,
        reward_area[0, :],
        reward_area[1, :],
        alpha=0.3,
        color="purple",
        label="±$\sigma$",
    )
    ax1.plot(x_values, reward_mean, linewidth=0.2, color="purple", label="mean reward")
    ax1.set_xlabel("episode")
    ax1.set_ylabel("reward")
    ax1.set_title("average reward during training")

    # Plot the Q-values
    ax2.fill_between(
        x_values,
        Q_zero_area[0, :],
        Q_zero_area[1, :],
        alpha=0.3,
        color="purple",
        label="±$\sigma$",
    )
    ax2.plot(
        x_values,
        Q_zero_mean,
        linewidth=0.2,
        color="purple",
        label="mean Q[(0,0)]-value",
    )
    ax2.set_xlabel("episode")
    ax2.set_ylabel("Q[(0,0)]")
    ax2.set_title("average Q[(0,0)] during training")

    ax1.legend()
    ax2.legend()

    if save_mode:
        output_path = os.path.join(
            "results", "mc_model", folder_name, "results_graph"
        )
        plt.savefig(output_path)
        plt.close()
    else:
        plt.show()


def calculate_mean_Q(file_names, folder_mode=False, folder_name=None):
    """
    loads and returns Q-tables and their mean Q-table

    Parameters
    ----------
    file_names : list
        a list with strings of the save locations of Q-tables
    folder_mode : bool
        whether or not things should be loaded/saved to files
    folder_name : str
        where files are saved

    Returns
    -------
    Q_mean : dict
        the average Q-tables of all runs
    Q_tables : list
        a list with the loaded Q-tables
    """

    _, args, _, _, _, _ = load_Q(
        file_names[0], folder_mode=folder_mode, folder_name=folder_name
    )

    env = MonteCarloEnv(**args, debug=False)

    Q_mean = defaultdict(lambda: np.zeros(env._get_action_space_shape()))

    Q_tables = []

    for file_name in file_names:
        Q_tables.append(
            load_Q(file_name, folder_mode=folder_mode, folder_name=folder_name)[0]
        )

    for state in list(Q_tables[0].keys()):
        Q_mean[state] = np.mean(
            [
                Q_tables[i][state]
                if len(Q_tables[i][state].shape) == 3
                else np.reshape(Q_tables[i][state], Q_tables[i][state].shape + (1,))
                for i in range(len(Q_tables))
            ],
            axis=0,
        )

    return Q_mean, Q_tables


def calculate_std_Q(Q_mean, Q_tables):
    """
    calculates the standard deviation of every state-value for every possible state
    based on the given Q-tables. The mean Q-table is used to choose the optimal action.

    Parameters
    ----------
    Q_mean : dict
        the average Q-tables of all runs
    Q_tables : list
        a list with the loaded Q-tables

    Returns
    -------
    Q_std : dict
        the std of the Q-tables
    """

    Q_std = {}

    for state in list(Q_mean.keys()):
        # Find the optimal action based on mean
        optimal_action = np.array(
            np.unravel_index(Q_mean[state].argmax(), Q_mean[state].shape)
        )

        # Calculate the standard deviation of the q-value of that action
        state_values = [
            Q_table[state][(optimal_action[0], optimal_action[1])]
            for Q_table in Q_tables
        ]
        std_value = np.std(state_values)

        if isinstance(std_value, np.ndarray):
            std_value = std_value.item()

        Q_std[state] = std_value

    return Q_std


def args_to_file_names(args, n_runs, n):
    """
    returns a list of file_names based on model parameters

    Parameters
    ----------
    args : dict
        a dict with model parameters
    n_runs : int
        the number of different runs performed
    n : int
        the number of episodes each runs is trained for

    Returns
    -------
    file_names : list
        a list with strings of file_names
    """

    suffixes = np.arange(n_runs) + 1
    return [fetch_table_name(args, n, suffix) for suffix in suffixes]


def Q_learning_comparison(
    n_train=1e4,
    n_test=3e2,
    n_runs=3,
    file_names=None,
    args=None,
    Q_learning_args=None,
    folder_mode=False,
    folder_name=None,
    save_mode=False,
    skip_T=False,
    c=1,
):
    """
    runs tabular Q-learning several times (if not given file_names to load)
    and compares them against eachother and other strategies

    Parameters
    ----------
    n_train : int
        the number of episodes the Q-learning is run for
    n_test : int
        the number of episodes the strategies are evaluated for
    n_runs : int
        how many times the Q-learning is performed
    file_names : list
        a list with strings of the save locations of Q-tables
    args : dict
        the parameters used for the environment
    Q_learning_args : dict
        the parameters used for the Q-learning
    folder_mode : bool
        whether or not things should be loaded/saved to files
    folder_name : str
        where files are saved
    save_mode : bool
        whether or not table and figures should be saved or displayed
    skip_T : bool
        whether or not the final time step should be skipped in the heatmaps
    c : int
        the number of ticks the constant strategy uses (default: 1)

    Returns
    -------
    None
    """

    if file_names is None:
        file_names = Q_learning_multiple(
            args,
            Q_learning_args,
            n_train,
            n_runs,
            folder_mode=folder_mode,
            folder_name=folder_name,
        )

    env = MonteCarloEnv(**args)

    Q_mean, Q_tables = calculate_mean_Q(
        file_names, folder_mode=folder_mode, folder_name=folder_name
    )

    print()
    print("PLOTTING REWARDS...", end="")
    plot_rewards_multiple(
        file_names,
        folder_mode=folder_mode,
        folder_name=folder_name,
        save_mode=save_mode,
    )
    print(" DONE")

    print()
    print("EVALUATING DIFFERENT Q-STRATEGIES", end="")
    mean_rewards = compare_Q_learning_runs(
        file_names,
        n_test,
        folder_mode=folder_mode,
        folder_name=folder_name,
        save_mode=save_mode,
        dt=env.dt,
        time_per_episode=env.T,
        args=args,
        c=c,
    )
    print(" DONE")

    print()
    print("SHOWING STRATEGIES...", end="")

    file_path = (
        os.path.join("results", "mc_model", folder_name) if save_mode else None
    )

    show_Q(Q_mean, file_path=file_path)
    heatmap_Q(Q_mean, file_path=file_path, skip_T=skip_T)
    print(" DONE")

    print()
    print("SHOWING STD FOR Q MATRIX")
    Q_std = calculate_std_Q(Q_mean, Q_tables)
    heatmap_Q_std(Q_std, file_path=file_path)

    print()
    print("HEATMAP FOR ERRORS")
    heatmap_Q_n_errors(
        Q_mean.copy(), Q_tables.copy(), n_unique=True, file_path=file_path
    )
    heatmap_Q_n_errors(
        Q_mean.copy(), Q_tables.copy(), n_unique=False, file_path=file_path
    )


def get_args_from_txt(folder_path_or_name):
    """
    fetches arguments from a parameters.txt file
    
    This function checks multiple possible locations for parameters.txt:
    1. Current working directory
    2. The provided folder_path_or_name (can be a full path or relative path)
    3. Common default locations

    Parameters
    ----------
    folder_path_or_name : str
        Can be:
        - A full path to the folder containing parameters.txt
        - A relative path to the folder
        - A folder name (will check in results/mc_model/)
        - Empty string or None (will check current directory and common locations)

    Returns
    -------
    args : dict
        the parameters used for the environment
    """

    # Try multiple possible locations for parameters.txt
    cwd = os.getcwd()
    possible_paths = [os.path.join(cwd, "parameters.txt")]

    if not folder_path_or_name:
        # Common locations when folder_path_or_name is empty
        possible_paths.extend(
            [
                os.path.join(cwd, "mc_model", "parameters.txt"),
                os.path.join(cwd, "mc_model", "results", "mc_model", "parameters.txt"),
                os.path.join("mc_model", "parameters.txt"),
                os.path.join("mc_model", "results", "mc_model", "parameters.txt"),
            ]
        )
    else:
        # folder_path_or_name could be:
        # 1. A full absolute path
        # 2. A relative path
        # 3. Just a folder name
        if folder_path_or_name.endswith("parameters.txt"):
            possible_paths.append(folder_path_or_name)
        elif os.path.isabs(folder_path_or_name):
            possible_paths.append(os.path.join(folder_path_or_name, "parameters.txt"))
        else:
            # Treat as relative path or folder name
            possible_paths.append(
                os.path.join(cwd, folder_path_or_name, "parameters.txt")
            )
            possible_paths.append(os.path.join(folder_path_or_name, "parameters.txt"))
            possible_paths.extend(
                [
                    os.path.join("results", "mc_model", folder_path_or_name, "parameters.txt"),
                    os.path.join(
                        "mc_model", "results", "mc_model", folder_path_or_name, "parameters.txt"
                    ),
                ]
            )

    # Try to find the file in one of the possible locations
    file_path = next((path for path in possible_paths if os.path.exists(path)), None)

    # If still not found, raise an error with helpful message
    if file_path is None:
        tried_paths = "\n".join(f"  - {p}" for p in possible_paths)
        raise FileNotFoundError(
            f"Could not find parameters.txt. Tried the following paths:\n"
            f"{tried_paths}\nCurrent working directory: {cwd}"
        )

    with open(file_path) as f:
        lines = f.readlines()

    args = {}

    for line in lines:
        if line == "\n":
            return args

        if line != "MODEL PARAMETERS\n":
            key, value = line.split(":")
            key = key.strip()
            value = value.strip()

            if value in ["True", "False"]:
                value = value == "True"
            else:
                value = float(value)
                if value == int(value):
                    value = int(value)

            args[key] = value

    return args


def evaluate_strategy_properties(Qs, Xs, Vs):
    """
    plots the inventory, cash and value process of a single run

    Parameters
    ----------
    Qs : np.array
        an array with inventory values
    Xs : np.array
        an array with cash values
    Vs : np.array
        an array with current value of position

    Returns
    -------
    None
    """

    Xs = Xs / 100
    Vs = Vs / 100

    fig, (q_axis, x_axis, v_axis) = plt.subplots(1, 3, figsize=(21, 7))

    q_axis.set_title("inventory process")
    x_axis.set_title("cash process")
    v_axis.set_title("value process")

    q_std = np.std(Qs, axis=0)
    q_mean = np.mean(Qs, axis=0)
    x_mean = np.mean(Xs, axis=0)
    x_std = np.std(Xs, axis=0)
    v_mean = np.mean(Vs, axis=0)
    v_std = np.std(Vs, axis=0)

    q_axis.plot(q_mean, color="purple")
    q_axis.fill_between(
        list(range(len(q_mean))),
        q_mean - q_std,
        q_mean + q_std,
        alpha=0.3,
        color="purple",
    )
    q_axis.set_xlabel("t")
    q_axis.set_ylabel("Quantity")
    q_axis.get_yaxis().get_major_formatter().set_useOffset(False)

    x_axis.plot(x_mean, color="purple")
    x_axis.fill_between(
        list(range(len(x_mean))),
        x_mean - x_std,
        x_mean + x_std,
        alpha=0.3,
        color="purple",
    )
    x_axis.set_xlabel("t")
    x_axis.set_ylabel("")
    x_axis.get_yaxis().get_major_formatter().set_useOffset(False)

    v_axis.plot(v_mean, color="purple")
    v_axis.fill_between(
        list(range(len(v_mean))),
        v_mean - v_std,
        v_mean + v_std,
        alpha=0.3,
        color="purple",
    )
    v_axis.set_xlabel("t")
    v_axis.set_ylabel("")
    v_axis.get_yaxis().get_major_formatter().set_useOffset(False)


def evaluate_strategy_properties_multiple(all_Q, all_X, all_V):
    """
    plots the inventory, cash and value process for all runs simultaneously

    Parameters
    ----------
    Qs : np.array
        an array with inventory values for all runs
    Xs : np.array
        an array with cash values for all runs
    Vs : np.array
        an array with current value of position for all runs

    Returns
    -------
    None
    """

    fig, (q_axis, x_axis, v_axis) = plt.subplots(1, 3, figsize=(21, 7))

    q_axis.set_title("inventory process")
    x_axis.set_title("cash process")
    v_axis.set_title("value process")

    for i in range(len(all_X)):
        q_mean = np.mean(all_Q[i], axis=0)
        x_mean = np.mean(all_X[i], axis=0)
        v_mean = np.mean(all_V[i], axis=0)

        q_axis.plot(q_mean)
        x_axis.plot(x_mean)
        v_axis.plot(v_mean)

    q_axis.set_xlabel("t")
    q_axis.set_ylabel("Quantity")
    q_axis.get_yaxis().get_major_formatter().set_useOffset(False)
    q_axis.autoscale(enable=True, axis="y", tight=False)

    x_axis.set_xlabel("t")
    x_axis.set_ylabel("")
    x_axis.get_yaxis().get_major_formatter().set_useOffset(False)

    v_axis.set_xlabel("t")
    v_axis.set_ylabel("")
    v_axis.get_yaxis().get_major_formatter().set_useOffset(False)

    # legend
    fig.legend([f"run {i}" for i in range(1, len(all_Q) + 1)], loc="lower right")
