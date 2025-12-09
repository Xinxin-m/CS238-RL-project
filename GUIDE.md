# Setup and Usage Guide

## 1. Installation

### Prerequisites

- Python 3.8 or higher (Python 3.11 recommended)
- pip package manager

### Step 1: Install PyTorch

The `requirements.txt` includes `torch==1.11.0+cu113` which is a CUDA version. **For most users (especially Mac), you should install CPU-only PyTorch first:**

```bash
# For CPU-only PyTorch (recommended for Mac and systems without CUDA)
pip install torch==1.11.0 --index-url https://download.pytorch.org/whl/cpu

# For CUDA-enabled PyTorch (if you have NVIDIA GPU with CUDA 11.3)
# pip install torch==1.11.0+cu113 --index-url https://download.pytorch.org/whl/cu113
```

### Step 2: Install Other Dependencies

```bash
# Navigate to the code directory
cd code

# Install all requirements
pip install -r requirements.txt
```

**Note:** If you're using a virtual environment (recommended):

```bash
# Create virtual environment
python3 -m venv venv

# Activate virtual environment
# On macOS/Linux:
source venv/bin/activate
# On Windows:
# venv\Scripts\activate

# Install PyTorch (CPU version)
pip install torch==1.11.0 --index-url https://download.pytorch.org/whl/cpu

# Install other requirements
pip install -r requirements.txt
```

### Step 3: Verify Installation

```bash
python -c "import torch; import gym; import pfrl; print('All packages installed successfully!')"
```

## 2. Models and Environment

### Models Trained

This codebase trains **reinforcement learning models** for market making in **two different environments**:

1. **Simple Probabilistic Model (SPM)** - Uses **Tabular Q-Learning** only
   - Simpler environment for comparing RL strategies with analytical solutions
   - Good starting point for understanding market making

2. **Markov Chain Model (MC)** - Uses both:
   - **Tabular Q-Learning** - A value-based RL method that learns Q-values (expected cumulative rewards) for discrete state-action pairs
   - **Double Deep Q-Network (DDQN)** - A deep RL method that uses neural networks to approximate Q-values for continuous/discrete state spaces

### The Simple Probabilistic Model

The **Simple Probabilistic Model (SPM)** is an adaptation of the model presented in Chapter 10.2 of Cartea et al.'s book *Algorithmic and High-Frequency Trading*. It does **not** explicitly model the LOB, but captures important market characteristics and allows for derivation of analytically optimal strategies.

**Key Characteristics:**
- **Time Horizon:** Episodes run from `t=0` to `t=T` (typically `T=20` time steps)
- **State Space:** Discrete states `(t, Q_t)` where `Q_t` is the current inventory
- **Action Space:** Discrete bid/ask quote depths from `0` to `d-1` ticks away from mid-price
- **Reward:** Spread earned minus inventory penalty `phi`
- **Analytical Solution:** Optimal strategies can be derived analytically for comparison

**Environment Files:**
- `simple_model/environments/simple_model/simple_model_mm.py` - `SimpleEnv` class

### The Markov Chain Environment

The **Markov Chain (MC) model** is a sophisticated limit order book (LOB) simulator based on the work by Hult and Kiessling. It explicitly models the LOB with six event types:

1. Buy limit orders
2. Sell limit orders  
3. Cancel buy orders
4. Cancel sell orders
5. Buy market orders
6. Sell market orders

#### How Events Are Modeled

All six event types are modeled as **independent Poisson processes** using exponential inter-arrival times. The simulation uses a **competing exponentials** approach:

1. **Event Generation Process:**
   - Each possible event type has an associated **rate** (intensity parameter) that depends on the current LOB state
   - At each simulation step, the time until the next occurrence of each event type is sampled from an exponential distribution: `t_i ~ Exponential(λ_i)` where `λ_i` is the rate for event type `i`
   - The event with the **minimum inter-arrival time** is selected as the next event to occur
   - This process is repeated continuously during the simulation

2. **Buy Limit Orders (LO Buy):**
   - **Rate:** Fixed rate per price level (typically `[0.1330, 0.1811, 0.2085, 0.1477, 0.0541]` for levels 0-4)
   - **Price Level:** Sampled from a geometric distribution with parameter `α = 0.5667`
   - **Size:** Sampled from geometric distribution: `size ~ Geometric(p=1-exp(-0.5667))`
   - **Placement:** Placed at `ask - level - 1` ticks (below the best ask)

3. **Sell Limit Orders (LO Sell):**
   - **Rate:** Fixed rate per price level (typically `[0.1442, 0.1734, 0.2404, 0.1391, 0.0584]` for levels 0-4)
   - **Price Level:** Sampled from a geometric distribution with parameter `α = 0.5667`
   - **Size:** Sampled from geometric distribution: `size ~ Geometric(p=1-exp(-0.5667))`
   - **Placement:** Placed at `bid + level + 1` ticks (above the best bid)

4. **Cancel Buy Orders:**
   - **Rate:** **Proportional to volume** at each price level: `rate = volume × base_rate[i]`
   - Base rates typically: `[0.1287, 0.1057, 0.0541, 0.0493, 0.0408]` per unit volume per level
   - Only occurs if there is volume at the target level
   - **Size:** Always 1 unit (cancels one unit at a time)

5. **Cancel Sell Orders:**
   - **Rate:** **Proportional to volume** at each price level: `rate = volume × base_rate[i]`
   - Base rates typically: `[0.1308, 0.1154, 0.0531, 0.0492, 0.0437]` per unit volume per level
   - Only occurs if there is volume at the target level
   - **Size:** Always 1 unit (cancels one unit at a time)

6. **Buy Market Orders (MO Buy / MO Ask):**
   - **Rate:** Fixed rate `λ = 0.0467` (only active if `ask_volume > 0`)
   - **Execution:** Executes immediately against best ask
   - **Size:** Sampled from truncated geometric distribution: `size ~ Geometric(p=1-exp(-0.4955))` truncated by available volume at best ask

7. **Sell Market Orders (MO Sell / MO Bid):**
   - **Rate:** Fixed rate `λ = 0.0467` (only active if `bid_volume > 0`)
   - **Execution:** Executes immediately against best bid
   - **Size:** Sampled from truncated geometric distribution: `size ~ Geometric(p=1-exp(-0.4955))` truncated by available volume at best bid

**Implementation Details:**
- The rates are defined in `MarkovChainLobModel.all_rates()` method in `mc_model/environments/mc_lob_simulation_class.py`
- Event sampling occurs in `MarkovChainLobModel.sample_next_event()` using `np.random.exponential(1/rate)` for each possible event
- The event with minimum inter-arrival time is selected: `next_event = argmin(times)`
- Rates are updated dynamically based on LOB state in `update_current_rates()` method

**Key Environment Characteristics:**
- **Time Horizon:** Episodes run from `t=0` to `t=T` (typically `T=100` time steps)
- **State Space:** 
  - For Q-Learning: Discrete states `(inventory_bucket, time_bucket)` where inventory is binned by parameter `kappa`
  - For DDQN: Continuous observation vector containing `[inventory, time, spread, full_LOB]` (flattened LOB data)
  - **Why the difference?** Q-learning requires a discrete state space because it uses a lookup table (Q-table) to store Q-values for each state-action pair. Including `full_LOB` would make the state space exponentially large (e.g., with 10 levels and even modest volume discretization, this could create millions of states). Therefore, Q-learning only uses discretized inventory and time buckets to keep the Q-table manageable (~700 states). DDQN, on the other hand, uses a neural network that can handle continuous inputs, so it can include the full LOB information as a continuous vector without the same scalability issues.
- **Action Space:** Discrete actions representing bid/ask quote depths (and optionally market orders)
  - Actions specify how many ticks away from best bid/ask to place limit orders
  - Example: `(bid_depth=3, ask_depth=2, market_order=0)` means place bid 3 ticks below best ask, ask 2 ticks above best bid
  - **Order Management:**
    - The market maker can only have **one bid order and one ask order** at a time (not multiple orders at different levels)
    - **Automatic cancellation:** At the end of each time step, the market maker automatically cancels all outstanding orders before placing new ones. There is no explicit "cancel" action in the action space—cancellation happens automatically as part of the step function
    - **Order placement:** When the agent selects a new action (e.g., `bid_depth=3`), the previous bid order is automatically cancelled and replaced with a new order at the specified depth
    - **Order execution:** The market maker's limit orders can **rest in the book** and do not need to be matched immediately. They wait in the LOB until market orders from other participants hit them, at which point trades execute and the market maker receives the spread
- **Reward:** The market maker receives rewards based on:
  - Spread earned from executed trades
  - Inventory penalty (parameter `phi`) to discourage holding large positions
  - Final liquidation value at `t=T`

**Environment Files:**
- `mc_model/environments/mc_model/mc_environment.py` - `MonteCarloEnv` class for tabular Q-learning
- `mc_model/environments/mc_model/mc_environment_deep.py` - `MonteCarloEnvDeep` class for DDQN
- `mc_model/environments/mc_model/mc_lob_simulation_class.py` - Core LOB simulation logic
- `mc_model/environments/mc_model/lob_utils/` - LOB utility functions

#### Where Environment Parameters Are Defined

Environment parameters can be set in multiple ways:

1. **Default Values (in code):**
   - Defined in the `__init__` methods of `MonteCarloEnv` and `MonteCarloEnvDeep` classes
   - Location: `mc_model/environments/mc_environment.py` (lines 63-82) and `mc_model/environments/mc_environment_deep.py` (lines 54-69)
   - Default values include:
     - `T=5000` (Q-learning) or `T=100` (DDQN) - Time horizon
     - `dt=1` - Time step size (in abstract time units)
     - `num_levels=10` - Number of LOB price levels (above best bid and below best ask). This controls how many price levels are considered in the limit order book representation. **Not related to inventory discretization.**
     - `max_quote_depth=5` - Maximum quote depth for market maker (number of ticks away from best bid/ask the MM can place orders). This controls where orders can be placed, **not related to inventory size or discretization.**
     - `num_inv_buckets=3` (Q-learning only) - Number of inventory buckets on each side of zero. Total number of inventory buckets = `2*num_inv_buckets + 1` = 7. This controls **only** the inventory state discretization and has nothing to do with quote depth.
     - `kappa=3` (Q-learning only) - Size of inventory buckets (how many units per bucket). Together with `num_inv_buckets`, determines inventory discretization: with `kappa=3`, inventories of 1-3 units map to bucket 1, 4-6 to bucket 2, etc. **Relationship:** `num_inv_buckets` and `kappa` work together to discretize inventory (they control different aspects of inventory state space), while `num_levels` is unrelated (it's about LOB price levels).
     - `num_time_buckets=5` (Q-learning) - Time discretization
     - `default_order_size=5` - Size of MM's limit orders (fixed; cannot be changed by the agent)
     - `phi=0` - Inventory penalty parameter

2. **Training Scripts:**
   - Parameters are passed as dictionaries when creating environments
   - Q-Learning: See `mc_model/notebooks/Q-learning_in_the_Markov_chain_model.ipynb` or `mc_model/training/q_learning.py`
   - DDQN: See `mc_model/notebooks/DDQN_in_the_Markov_chain_model.ipynb` or `mc_model/training/deep_rl_batch.py`

3. **Saved Parameters:**
   - Trained models save their parameters in `parameters.txt` files in the results directories
   - Location: `mc_model/results/mc_model/mc_example/parameters.txt` (Q-Learning)
   - Location: `mc_model/results/mc_model_deep/mc_deep_example/parameters.txt` (DDQN)

#### Remark: Market Maker Constraints

The market maker operates under several important constraints:

1. **Fixed Order Size:** The market maker must place orders of the same size (`default_order_size`) every time. The agent cannot choose the order size—only the quote depths (where to place orders). Both bid and ask orders always use the same `default_order_size` (default 5).

2. **Single Bid and Single Ask:** At each time step, the market maker can place **exactly one bid order and one ask order** (not multiple orders at different levels). The action space only specifies the quote depths for these two orders.

3. **Order Renewal:** Orders are automatically cancelled and replaced at each time step. When the agent selects a new action (e.g., new quote depths), the previous bid and ask orders are automatically cancelled before placing new ones. This means:
   - Orders do not persist across time steps
   - The agent must re-submit orders every time step
   - There is no explicit "cancel" action—cancellation happens automatically as part of the step function

4. **Action Space Limitation:** The action space consists only of bid and ask quote depths `(d_{bid}, d_{ask})` where each depth is in `{1, 2, ..., max_quote_depth}`. The agent cannot:
   - Change order sizes
   - Place multiple orders at different levels
   - Choose not to place orders (orders are always placed)

These constraints simplify the problem and make it tractable for reinforcement learning, while still capturing the core decision-making challenge of market making: choosing optimal quote depths based on inventory and market conditions.

### What the Models Predict

Both models learn **Q-values** (expected cumulative future rewards) for state-action pairs:

- **Q-Learning:** Directly stores Q(s,a) in a lookup table for each discrete (state, action) pair
- **DDQN:** Uses a neural network `Q(s; θ)` parameterized by weights `θ` to approximate Q-values

**This is a Sequential Decision Problem:**
- The agent makes decisions at **each time step** `t` from `t=0` to `t=T`
- At each step, the agent:
  1. Observes the current state (inventory, time, LOB state)
  2. Selects an action (bid/ask quote depths)
  3. Receives a reward and transitions to the next state
- The goal is to maximize the **cumulative reward over the entire episode** (from `t=0` to `t=T`)
- The model does **not** predict just the next move—it learns a policy that considers long-term consequences through the Q-value function, which represents the expected total reward from a state-action pair to the end of the episode

### Model Loss Computation

**Q-Learning (Tabular):**
- Uses the standard Q-learning update rule (no explicit loss function):
  ```
  Q(s,a) ← Q(s,a) + α[r + γ·max Q(s',a') - Q(s,a)]
  ```
  where `α` is the learning rate, `γ=1` is the discount factor, `r` is the immediate reward

**DDQN (Deep RL):**
- Uses **Mean Squared Error (MSE) loss** between predicted Q-values and target Q-values
- The loss is computed by the PFRL (ChainerRL) library internally
- Target Q-values use a separate target network (Double DQN technique):
  ```
  Loss = MSE(Q(s,a; θ) - [r + γ·Q(s', argmax Q(s',a'; θ); θ_target)])
  ```
- The loss is tracked during training and can be accessed via `agent.get_statistics()[1][1]`
- Training uses experience replay: samples are drawn from a replay buffer of past transitions

## 2.5. Mathematical Foundations: Q-Learning and DDQN

This section provides a detailed mathematical explanation of how Q-learning and DDQN work in this market making framework, including the state spaces, action spaces, reward functions, and update equations.

### Q-Learning (Tabular Method)

#### State Space

The state space for Q-learning is **discrete** and consists of two components:

$$s = (i, t)$$

where:
- $i \in \{-n_{inv}, -n_{inv}+1, \ldots, 0, \ldots, n_{inv}-1, n_{inv}\}$ is the **inventory bucket**, where $n_{inv}$ is `num_inv_buckets` (typically 3)
- $t \in \{1, 2, \ldots, n_{time}\}$ is the **time bucket**, where $n_{time}$ is `num_time_buckets` (typically 100)

The inventory bucket is computed from the actual inventory $Q_t$ using:

$$i = \begin{cases}
\min\left(\lceil Q_t / \kappa \rceil, n_{inv}\right) & \text{if } Q_t > 0 \\
\max\left(\lfloor Q_t / \kappa \rfloor, -n_{inv}\right) & \text{if } Q_t < 0 \\
0 & \text{if } Q_t = 0
\end{cases}$$

where $\kappa$ is the inventory binning parameter (typically 3).

**What is $\kappa$?** $\kappa$ (kappa) is the **inventory binning parameter** that determines how many units of inventory are grouped into each discrete bucket. For example, with $\kappa = 3$, inventories of 1, 2, or 3 units all map to bucket 1; inventories of 4, 5, or 6 map to bucket 2, etc. This discretization is necessary for tabular Q-learning, which requires discrete states. A smaller $\kappa$ creates finer-grained inventory buckets (more states) but increases the Q-table size, while a larger $\kappa$ creates coarser buckets (fewer states) but may lose important inventory information.

**Relationship between parameters:**
- `num_inv_buckets` and `kappa` work together to discretize inventory: `num_inv_buckets` determines how many buckets exist on each side of zero (total = $2 \cdot n_{inv} + 1$), while `kappa` determines the size of each bucket (how many inventory units per bucket).
- `num_levels` is **completely independent**—it controls how many LOB price levels are considered and has nothing to do with inventory discretization or quote depth.
- `max_quote_depth` controls where orders can be placed (quote depths) and is also independent of inventory discretization.

The time bucket is computed as:

$$t = \lceil \frac{t_{current}}{T} \cdot n_{time} \rceil$$

**Total number of states:** $(2 \cdot n_{inv} + 1) \times n_{time}$

For typical parameters ($n_{inv} = 3$, $n_{time} = 100$): **700 states**

#### Action Space

The action space consists of **bid and ask quote depths**:

$$a = (d_{bid}, d_{ask})$$

where:
- $d_{bid} \in \{1, 2, \ldots, d_{max}\}$ is the bid depth (ticks below best ask)
- $d_{ask} \in \{1, 2, \ldots, d_{max}\}$ is the ask depth (ticks above best bid)
- $d_{max}$ is `max_quote_depth` (typically 5)

**Total number of actions:** $d_{max} \times d_{max} = 25$ (for $d_{max} = 5$)

#### Reward Function

The reward at time step $t$ is:

$$r_t = (X_t + H_t) - (X_{t-1} + H_{t-1}) - \phi \cdot Q_t^2$$

where:
- $X_t$ is the **cash position** (cumulative profit from executed trades)
- $H_t$ is the **inventory value** at current market prices: $H_t = Q_t \cdot P_t$ where $P_t$ is the liquidation price
- $\phi$ is the **inventory penalty parameter** (typically 0 or small positive value)
- $Q_t$ is the current **net inventory** (net number of shares held). $Q_t$ represents the difference between long and short positions: positive values indicate a long position (shares held), negative values indicate a short position (shares owed), and zero indicates a flat position. It is updated when trades occur: $Q_t$ increases when the market maker buys (market sell orders hit the MM's bid) and decreases when the market maker sells (market buy orders hit the MM's ask).

The reward captures:
1. **Spread earnings**: $(X_t + H_t) - (X_{t-1} + H_{t-1})$ represents the change in total wealth (cash + inventory value)
2. **Inventory risk penalty**: $-\phi \cdot Q_t^2$ discourages holding large positions

At the final time step $t = T$, the inventory is liquidated, and $H_T$ reflects the final liquidation value.

#### Q-Learning Update Equation

Q-learning uses **temporal difference (TD) learning** to update Q-values. The update rule is:

$$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \left[ r_{t+1} + \gamma \max_{a'} Q(s_{t+1}, a') - Q(s_t, a_t) \right]$$

where:
- $\alpha$ is the **learning rate** (starts at `alpha_start`, decays to `alpha_end`)
- $\gamma$ is the **discount factor** (set to 1 in this implementation, meaning no discounting)
- $r_{t+1}$ is the immediate reward received after taking action $a_t$ in state $s_t$
- $s_{t+1}$ is the next state
- $\max_{a'} Q(s_{t+1}, a')$ is the maximum Q-value over all actions in the next state

The term in brackets is the **TD error**:

$$\delta_t = r_{t+1} + \gamma \max_{a'} Q(s_{t+1}, a') - Q(s_t, a_t)$$

This represents the difference between the **target Q-value** (reward plus best future value) and the **current Q-value estimate**.

#### Policy

The agent uses an **$\epsilon$-greedy policy** for action selection:

$$\pi(a|s) = \begin{cases}
1 - \epsilon + \frac{\epsilon}{|\mathcal{A}|} & \text{if } a = \arg\max_{a'} Q(s, a') \\
\frac{\epsilon}{|\mathcal{A}|} & \text{otherwise}
\end{cases}$$

where $\epsilon$ decays from `epsilon_start` (typically 1.0) to `epsilon_end` (typically 0.05) during training.

#### Bellman Equation

The Q-function satisfies the **Bellman optimality equation**:

$$Q^*(s, a) = \mathbb{E}\left[r_{t+1} + \gamma \max_{a'} Q^*(s_{t+1}, a') \mid s_t = s, a_t = a\right]$$

Q-learning converges to the optimal Q-function $Q^*$ under certain conditions (sufficient exploration, appropriate learning rate decay, etc.).

---

### Double Deep Q-Network (DDQN)

#### State Space

The state space for DDQN is **continuous** and consists of a feature vector:

$$s = [s_{inv}, s_t, s_{spread}, s_{LOB}]$$

where:
- $s_{inv} = Q_t / 100$ is the **normalized inventory**
- $s_t = t / T$ is the **normalized time** (ranges from 0 to 1)
- $s_{spread} = \text{spread} / 10$ is the **normalized spread**
- $s_{LOB} \in \mathbb{R}^{2 \cdot n_{levels}}$ is the **flattened limit order book** (normalized by dividing by 40)

The LOB vector contains volume information for $n_{levels}$ price levels above best bid and $n_{levels}$ price levels below best ask (typically $n_{levels} = 10$).

**What is `full_LOB`?** `full_LOB` is a **flattened vector representation** of the limit order book. The LOB is stored internally as a 2D array `data` of shape $(2, n_{levels}+1)$:
- Row 0 (`data[0, :]`) contains **ask-side volumes** (volumes wanting to sell) at each price level
- Row 1 (`data[1, :]`) contains **bid-side volumes** (volumes wanting to buy) at each price level, stored as **negative values**
- Column 0 contains price/spread information (ask price and relative bid position)
- Columns 1 to $n_{levels}$ contain volume data for each level

The `full_LOB` vector is created by:
1. Taking `data[:, 1:]` (excluding the first column with price info)
2. Flattening the 2D array into a 1D vector: `flatten()`
3. Normalizing by dividing by 40: `/ 40`

This results in a vector of length $2 \cdot n_{levels}$ containing normalized volume information for all price levels on both sides of the book.

**State dimension:** $3 + 2 \cdot n_{levels} = 23$ (for $n_{levels} = 10$)

#### Action Space

Actions are encoded as a **single discrete integer**:

$$a \in \{0, 1, 2, \ldots, d_{max}^2 - 1\}$$

where $a$ encodes the pair $(d_{bid}, d_{ask})$ as:

$$d_{bid} = \lfloor a / d_{max} \rfloor + 1$$
$$d_{ask} = (a \bmod d_{max}) + 1$$

**Total number of actions:** $d_{max}^2 = 25$ (for $d_{max} = 5$)

#### Reward Function

The reward function is identical to Q-learning, with an optional scaling factor:

$$r_t = \beta \cdot \left[(X_t + H_t) - (X_{t-1} + H_{t-1}) - \phi \cdot Q_t^2\right]$$

where $\beta$ is the `reward_scale` parameter (typically 1).

#### Neural Network Architecture

DDQN uses a **feedforward neural network** $Q(s; \theta)$ parameterized by weights $\theta$ to approximate Q-values:

$$Q(s, a; \theta) = \text{NN}(s; \theta)[a]$$

The network architecture (from the code):
- **Input layer**: $d_{obs}$ neurons (where $d_{obs} = 3 + 2 \cdot n_{levels}$)
- **Hidden layers**: 4 fully connected layers with ReLU activations
  - Layer 1: $d_{obs} \rightarrow h$ (with BatchNorm)
  - Layer 2: $h \rightarrow h$
  - Layer 3: $h \rightarrow h$ (with BatchNorm)
  - Layer 4: $h \rightarrow h$
- **Output layer**: $h \rightarrow |\mathcal{A}|$ (where $|\mathcal{A}| = d_{max}^2$)

where $h$ is the `hidden_size` (typically 128 or 256).

#### Double DQN Update Equation

DDQN uses **two networks**:
1. **Main network** $Q(s, a; \theta)$ with parameters $\theta$
2. **Target network** $Q(s, a; \theta^-)$ with parameters $\theta^-$

The target network is updated periodically by copying weights from the main network: $\theta^- \leftarrow \theta$ every `target_update_interval` steps.

The **loss function** is:

$$\mathcal{L}(\theta) = \mathbb{E}_{(s, a, r, s') \sim \mathcal{D}} \left[ \left( y - Q(s, a; \theta) \right)^2 \right]$$

where the **target value** $y$ is computed using the Double DQN formula:

$$y = r + \gamma \cdot Q\left(s', \arg\max_{a'} Q(s', a'; \theta); \theta^-\right)$$

This differs from standard DQN, which would use:

$$y_{DQN} = r + \gamma \cdot \max_{a'} Q(s', a'; \theta^-)$$

The Double DQN approach reduces overestimation bias by using the main network to select the action and the target network to evaluate it.

#### Experience Replay

DDQN uses **experience replay**: transitions $(s_t, a_t, r_{t+1}, s_{t+1})$ are stored in a replay buffer $\mathcal{D}$ and sampled in mini-batches for training. This breaks the correlation between consecutive samples and improves sample efficiency.

#### Training Process

1. **Collect experience**: Agent interacts with environment using $\epsilon$-greedy policy
2. **Store transitions**: Add $(s_t, a_t, r_{t+1}, s_{t+1})$ to replay buffer
3. **Sample mini-batch**: Randomly sample $B$ transitions from buffer (where $B$ is `minibatch_size`)
4. **Compute loss**: Calculate MSE loss between predicted and target Q-values
5. **Backpropagate**: Update main network parameters $\theta$ using gradient descent
6. **Update target network**: Periodically copy $\theta$ to $\theta^-$

#### Policy Iteration vs Value Iteration

Both Q-learning and DDQN are **value-based methods** that learn the optimal Q-function $Q^*$ and derive the optimal policy as:

$$\pi^*(s) = \arg\max_{a} Q^*(s, a)$$

This is a form of **value iteration** (iteratively improving value estimates) rather than **policy iteration** (alternating between policy evaluation and policy improvement). However, Q-learning can be viewed as performing **asynchronous value iteration** where updates happen online as the agent explores.

---

### Summary Comparison

| Aspect | Q-Learning | DDQN |
|--------|-----------|------|
| **State Space** | Discrete $(i, t)$ | Continuous vector $[s_{inv}, s_t, s_{spread}, s_{LOB}]$ |
| **State Dimension** | 2D tuple | 23D vector (for $n_{levels}=10$) |
| **Number of States** | ~700 (discrete) | Continuous (infinite) |
| **Action Space** | Discrete $(d_{bid}, d_{ask})$ | Discrete integer $a \in \{0, \ldots, 24\}$ |
| **Number of Actions** | 25 | 25 |
| **Q-function** | Lookup table $Q(s, a)$ | Neural network $Q(s; \theta)[a]$ |
| **Parameters** | One per state-action pair | Network weights $\theta$ |
| **Update Rule** | Direct table update | Gradient descent on loss |
| **Generalization** | None (tabular) | Yes (function approximation) |
| **Scalability** | Limited by state space size | Handles large/continuous spaces |

Both methods aim to learn the optimal Q-function that maximizes expected cumulative reward:

$$Q^*(s, a) = \max_{\pi} \mathbb{E}_\pi\left[\sum_{k=0}^{T-t} r_{t+k+1} \mid s_t = s, a_t = a\right]$$

## 3. Model Files Location

### Q-Learning Models

**Location:** `mc_model/results/mc_model/mc_example/`

**Files:**
- `Q_dt1_T100_num_time_buckets100_kappa3_num_levels10_default_order_size5_max_quote_depth5_n3000_1.pkl`
- `Q_dt1_T100_num_time_buckets100_kappa3_num_levels10_default_order_size5_max_quote_depth5_n3000_2.pkl`
- `Q_dt1_T100_num_time_buckets100_kappa3_num_levels10_default_order_size5_max_quote_depth5_n3000_3.pkl`
- `Q_dt1_T100_num_time_buckets100_kappa3_num_levels10_default_order_size5_max_quote_depth5_n3000_4.pkl`
- `parameters.txt` - Training parameters

Each `.pkl` file contains:
- The Q-table (dictionary mapping states to action-value arrays)
- Environment arguments used for training
- Training statistics (rewards, Q-values over time)

**Training Code Location:**
- **Main training script:** `mc_model/training/q_learning.py`
  - Function `tabular_Q_learning()` - Core Q-learning algorithm
  - Function `Q_learning_multiple()` - Runs multiple training runs
  - Functions `save_Q()` / `load_Q()` - Save/load Q-tables
- **Jupyter notebook:** `mc_model/notebooks/Q-learning_in_the_Markov_chain_model.ipynb`
  - Complete example with training and evaluation

### DDQN Models

**Location:** `mc_model/results/mc_model_deep/mc_deep_example/`

**Files:**
- `model_folder/200000_finish_1/` - Contains:
  - `model.pt` - Main neural network weights
  - `target_model.pt` - Target network weights (for Double DQN)
  - `optimizer.pt` - Optimizer state
- `model_folder/200000_finish_2/`, `200000_finish_3/`, `200000_finish_4/` - Additional runs
- `arguments.pkl` - Environment and training parameters
- `file_names.pkl` - Model file names
- `estimate_folder/` - Training estimates (Q-values, rewards, losses over time)
- `parameters.txt` - Human-readable parameter summary

**Training Code Location:**
- **Main training script:** `mc_model/training/deep_rl_batch.py`
  - Function `setup_ddqn_agent()` - Creates DDQN agent with neural network
  - Function `train_pfrl_agent_batch()` - Trains a single agent
  - Function `train_multiple_agents_batch()` - Runs multiple training runs
  - Functions `load_agent()`, `load_arguments()`, `load_file_names()` - Load saved models
- **Jupyter notebook:** `mc_model/notebooks/DDQN_in_the_Markov_chain_model.ipynb`
  - Complete example with training and evaluation

## 4. Running the Models

### Running Q-Learning Models

#### Simple Probabilistic Model (SPM) Q-Learning

**Option 1: Using Python Script**

```python
import sys
sys.path.append('.')

from simple_model.evaluation.simple_model_evaluation import Q_learning_comparison

# Define model parameters
model_params = {
    "d": 4,         # Number of different quotation depths
    "T": 20,       # Episode length
    "dp": 0.01,    # Tick size
    "min_dp": 0,   # Minimum ticks from mid price
    "phi": 1e-4    # Running inventory penalty
}

# Define Q-learning hyperparameters
Q_learning_params = {
    "epsilon_start": 1,
    "epsilon_end": 0.05,
    "epsilon_cutoff": 0.5,
    "alpha_start": 0.5,
    "alpha_end": 0.001,
    "alpha_cutoff": None,
    "beta_start": 1,
    "beta_end": 0.05,
    "beta_cutoff": 0.5,
    "exploring_starts": True
}

# Training parameters
hyperparams = {
    "n_train": 1e5,  # Number of training episodes
    "n_test": 1e4,   # Number of test episodes
    "n_runs": 4      # Number of independent runs
}

# Run training
Q_learning_comparison(
    **hyperparams,
    args=model_params,
    Q_learning_args=Q_learning_params,
    folder_mode=True,
    folder_name="spm_example",
    save_mode=True
)
```

**Option 2: Using Jupyter Notebook**

Open and run: `simple_model/notebooks/Q-learning_in_the_simple_probabilistic_model.ipynb`

#### Markov Chain Model Q-Learning

```python
import sys
sys.path.append('.')

from mc_model.evaluation.mc_model_evaluation import Q_learning_comparison

# Define model parameters
model_params = {
    "dt": 1,
    "T": 100,
    "num_time_buckets": 100,
    "kappa": 3,
    "num_levels": 10,
    "default_order_size": 5,
    "max_quote_depth": 5
}

# Define Q-learning hyperparameters
Q_learning_params = {
    "epsilon_start": 1,
    "epsilon_end": 0.05,
    "epsilon_cutoff": 0.5,
    "alpha_start": 0.5,
    "alpha_end": 0.001
}

# Training parameters
hyperparams = {
    "n_train": 3e3,
    "n_test": 3e2,
    "n_runs": 4
}

# Run training
Q_learning_comparison(
    **hyperparams,
    args=model_params,
    Q_learning_args=Q_learning_params,
    folder_mode=True,
    folder_name="mc_example",
    save_mode=True
)
```

**Notebook:** `mc_model/notebooks/Q-learning_in_the_Markov_chain_model.ipynb`

### Running DDQN (Deep Reinforcement Learning)

```python
import sys
sys.path.append('.')

import logging
from mc_model.training.deep_rl_batch import train_multiple_agents_batch

logging.basicConfig(level=logging.INFO)

# Define model parameters
model_params = {
    "dt": 1,
    "T": 100,
    "num_levels": 10,
    "default_order_size": 5,
    "max_quote_depth": 5,
    "reward_scale": 0.1,
    "randomize_reset": True
}

# Define training info
info = {
    "hidden_size": 128,
    "num_envs": 4,
    "replay_buffer_capacity": 100000,
    "batch_size": 32,
    "gamma": 0.99,
    "explorer_epsilon": 1.0,
    "explorer_epsilon_decay": 0.995,
    "explorer_epsilon_min": 0.1,
    "target_update_interval": 1000,
    "update_interval": 1,
    "gpu": -1  # -1 for CPU, 0+ for GPU
}

# Training parameters
n = 200000  # Number of training steps
n_runs = 4  # Number of independent runs
outdir = "mc_model/results/mc_model_deep/mc_deep_example/"

# Run training
train_multiple_agents_batch(
    info=info,
    args=model_params,
    n=n,
    outdir=outdir,
    n_runs=n_runs,
    gpu=-1
)
```

**Notebook:** `mc_model/notebooks/DDQN_in_the_Markov_chain_model.ipynb`

## 5. Evaluating and Visualizing Models

This section explains how to **check model performance** and **apply models to new simulations** with visualization.

### 1. Evaluating Model Performance

When evaluating the performance of trained reinforcement learning models, it is essential to compare them against **baseline strategies** to understand whether the learned policies provide meaningful improvements. This codebase uses two baseline models for comparison:

#### Baseline Models

**1. Constant Strategy:**
- The constant strategy is a simple, non-adaptive baseline that always places limit orders at a **fixed depth** `c` ticks away from the mid price (or best bid/ask).
- At every time step, regardless of the current state (inventory level, time remaining, or market conditions), the strategy places both bid and ask orders at the same fixed depth `c`.
- For example, with `c=2`, the strategy always places orders 2 ticks away from the mid price throughout the entire episode.
- This strategy serves as a naive baseline because it does not adapt to changing market conditions or inventory levels, but it may still capture some spread earnings from consistent market making.
- The constant strategy is implemented in `evaluate_constant_strategy()` functions (for both simple and MC models) and `compute_reward_benchmark_batch()` with `strategy="constant"`.

**2. Random Strategy:**
- The random strategy is a completely unguided baseline that selects actions **randomly** from the action space at each time step.
- At every time step, the strategy samples a random action (bid/ask quote depths) uniformly from all possible actions, without any consideration of the current state or expected rewards.
- This strategy represents the worst-case performance and helps establish a lower bound for comparison.
- If a trained RL model performs worse than the random strategy, it indicates that the learning process has failed or the model is not learning effectively.
- The random strategy is implemented in `evaluate_random_strategy()` functions (for both simple and MC models) and `compute_reward_benchmark_batch()` with `strategy="random"`.

**Why Use Baseline Models?**
- **Performance Context**: Baseline models provide context for interpreting RL model performance. A model that outperforms both constant and random strategies demonstrates that it has learned meaningful patterns.
- **Validation**: If an RL model performs worse than a simple constant strategy, it suggests issues with training, hyperparameters, or the learning algorithm itself.
- **Relative Improvement**: The difference between RL model performance and baseline performance quantifies the value added by the learning approach.

Both baseline strategies are automatically evaluated alongside trained models when using the evaluation functions (`evaluate_Q_matrix()`, `evaluate_DDQN_batch()`, etc.), and their results are included in performance comparison tables and box plots.

#### Q-Learning Model Evaluation

**Option A: Using Python Script**

```python
import sys
sys.path.append('.')

from mc_model.evaluation.mc_model_evaluation import evaluate_Q_matrix

# Evaluate the trained strategy
rewards, opt_action, Q_star, Qs, Xs, Vs = evaluate_Q_matrix(
    matrix_path="Q_dt1_T100_num_time_buckets100_kappa3_num_levels10_default_order_size5_max_quote_depth5_n3000_1.pkl",
    n=1000,  # Number of test episodes
    folder_mode=True,
    folder_name="mc_example",
    return_X_Q_V=True  # Returns inventory, cash, value processes
)

# This function automatically:
# - Runs n test episodes using the trained Q-table
# - Compares performance against benchmark strategies (constant, random)
# - Generates performance metrics and visualizations
# - Returns statistics: rewards, optimal actions, Q-values, inventory/cash/value trajectories
```

**Option B: Using Jupyter Notebook**

Open and run: `mc_model/notebooks/simulate_strategies_mc_LH.ipynb` or `simulate_strategies_mc_SH.ipynb`

**Evaluation Functions:**
- `evaluate_Q_matrix()` - Main evaluation function (in `mc_model/evaluation/mc_model_evaluation.py`)
- `evaluate_constant_strategy()` - Benchmark against constant depth strategies
- `evaluate_random_strategy()` - Benchmark against random strategies
- `evaluate_strategies_multiple_Q()` - Compare multiple trained models

#### DDQN Model Evaluation

**Option A: Using Python Script**

```python
from mc_model.training.deep_rl_batch import evaluate_DDQN_batch

# Comprehensive evaluation (generates all plots and metrics)
evaluate_DDQN_batch(
    outdir="mc_model/results/mc_model_deep/mc_deep_example/",
    n_test=100,        # Number of test episodes
    c=1,              # Constant strategy depth for benchmarking
    Q=3,              # Inventory level for strategy visualization
    gpu=-1,           # -1 for CPU, 0+ for GPU
    randomize_start=False
)

# This function automatically:
# - Loads all trained models in the directory
# - Runs n_test episodes for each model
# - Compares against benchmark strategies
# - Generates all visualizations and performance tables
```

**Option B: Using Jupyter Notebook**

Open and run: `mc_model/notebooks/DDQN_in_the_Markov_chain_model.ipynb`

**Evaluation Functions:**
- `evaluate_DDQN_batch()` - Main evaluation function (in `mc_model/training/deep_rl_batch.py`)
- `evaluate_benchmark_strategies_batch()` - Compare against benchmarks
- `evaluate_multiple_agents_batch()` - Evaluate multiple trained agents

### 2. Applying Models to New Simulations and Visualizing Output

#### Q-Learning: Apply Model and Visualize

**Step 1: Load the Trained Model**

```python
import sys
sys.path.append('.')

from mc_model.evaluation.mc_model_evaluation import load_Q
from mc_model.training.q_learning import heatmap_Q, show_Q

# Load a trained Q-table
Q_tab, args, n, rewards, Q_zero, x_values = load_Q(
    "Q_dt1_T100_num_time_buckets100_kappa3_num_levels10_default_order_size5_max_quote_depth5_n3000_1",
    folder_mode=True,
    folder_name="mc_example"
)
```

**Step 2: Visualize Strategy (Heatmaps)**

```python
# Visualize Q-values as heatmap
heatmap_Q(Q_tab, args)  # Shows optimal Q-values across (inventory, time) states

# Visualize optimal actions as heatmap
show_Q(Q_tab, args)  # Shows optimal bid/ask depths across states
```

**Step 3: Run New Simulation and Get Trajectories**

```python
from mc_model.evaluation.mc_model_evaluation import evaluate_Q_matrix

# Run simulation and get detailed trajectories
rewards, opt_action, Q_star, Qs, Xs, Vs = evaluate_Q_matrix(
    matrix_path="Q_dt1_T100_..._1.pkl",
    n=1000,  # Number of test episodes
    folder_mode=True,
    folder_name="mc_example",
    return_X_Q_V=True  # Returns inventory (Qs), cash (Xs), value (Vs) processes
)

# Qs, Xs, Vs are lists of trajectories (one per episode)
# Each trajectory is a numpy array of values over time
```

**Step 4: Custom Visualization**

```python
import matplotlib.pyplot as plt
import numpy as np

# Plot mean inventory trajectory with confidence intervals
mean_Q = np.mean(Qs, axis=0)
std_Q = np.std(Qs, axis=0)
time_steps = np.arange(len(mean_Q))

plt.figure(figsize=(10, 6))
plt.plot(time_steps, mean_Q, label='Mean Inventory')
plt.fill_between(time_steps, mean_Q - std_Q, mean_Q + std_Q, alpha=0.3)
plt.xlabel('Time Step')
plt.ylabel('Inventory')
plt.title('Inventory Process Over Time')
plt.legend()
plt.grid(True)
plt.show()
```

**Generated Files (in `mc_model/results/mc_model/mc_example/`):**
- `opt_bid_heat.png` - Optimal bid depths heatmap
- `opt_ask_heat.png` - Optimal ask depths heatmap
- `opt_bid_strategy.png` - Optimal bid strategy visualization
- `opt_ask_strategy.png` - Optimal ask strategy visualization
- `box_plot_benchmarking.png` - Performance comparison
- `results_graph.png` - Training curves
- `table_benchmarking` - Performance metrics table

#### DDQN: Apply Model and Visualize

**Step 1: Load the Trained Model**

```python
from mc_model.training.deep_rl_batch import (
    load_agent, load_arguments, load_file_names,
    get_env_function, setup_batch_env, setup_ddqn_agent
)

outdir = "mc_model/results/mc_model_deep/mc_deep_example/"

# Load model information
model_names, _ = load_file_names(outdir)
args, info = load_arguments(outdir)

# Create environment
env_function = get_env_function()
vec_env = setup_batch_env(args, env_function, num_envs=1)

# Load trained agent
agent = load_agent(
    setup_ddqn_agent(vec_env, info, gpu=-1),
    f"{outdir}model_folder/{model_names[0]}/"
)
```

**Step 2: Run New Simulation**

```python
# Run a single episode
obs = vec_env.reset()
done = False
total_reward = 0
inventory_trajectory = []
cash_trajectory = []
value_trajectory = []

while not done:
    action = agent.act(obs[0])  # Agent selects action
    obs, reward, done, info = vec_env.step([action])
    total_reward += reward[0]
    
    # Collect trajectories
    inventory_trajectory.append(info[0]['inventory'])
    cash_trajectory.append(info[0].get('cash', 0))
    value_trajectory.append(info[0].get('value', 0))
    
    print(f"Time: {info[0]['time']}, Inventory: {info[0]['inventory']}, "
          f"Action: {action}, Reward: {reward[0]:.4f}")

print(f"Total episode reward: {total_reward:.4f}")
```

**Step 3: Comprehensive Evaluation (Generates All Plots)**

```python
from mc_model.training.deep_rl_batch import evaluate_DDQN_batch

# This function generates all visualizations automatically
evaluate_DDQN_batch(
    outdir="mc_model/results/mc_model_deep/mc_deep_example/",
    n_test=100,        # Number of test episodes
    c=1,              # Constant strategy depth for benchmarking
    Q=3,              # Inventory level for strategy visualization
    gpu=-1,           # -1 for CPU, 0+ for GPU
    randomize_start=False
)
```

**Generated Files (in `mc_model/results/mc_model_deep/mc_deep_example/images/`):**
- `training_graph.png` - Training curves (Q-values, rewards, loss)
- `visualization_mean.png` - Mean strategy performance with confidence intervals:
  - Inventory process `Q_t` over time
  - Cash process `X_t` over time
  - Value process `V_t = X_t + H_t` over time
- `visualization_all.png` - All individual runs overlaid
- `ask_heat_randomized_10.png` - Optimal ask depths heatmap
- `bid_heat_randomized_10.png` - Optimal bid depths heatmap
- `box_plot_benchmarking.png` - Performance vs benchmarks
- `box_plot_different_runs.png` - Performance across runs
- `heatmap_standard_deviation_100.png` - Strategy stability
- `heatmap_n_unique_actions_100.png` - Action diversity
- `table_benchmarking` - Performance metrics

### Summary: Quick Reference

**To evaluate Q-Learning model:**
- Use: `mc_model/evaluation/mc_model_evaluation.py` → `evaluate_Q_matrix()`
- Or: Jupyter notebook `mc_model/notebooks/simulate_strategies_mc_*.ipynb`

**To evaluate DDQN model:**
- Use: `mc_model/training/deep_rl_batch.py` → `evaluate_DDQN_batch()`
- Or: Jupyter notebook `mc_model/notebooks/DDQN_in_the_Markov_chain_model.ipynb`

**To visualize Q-Learning strategy:**
- Use: `mc_model/training/q_learning.py` → `heatmap_Q()`, `show_Q()`

**To visualize DDQN strategy:**
- Use: `evaluate_DDQN_batch()` which calls `visualize_strategies()` internally

### Understanding What the Model Does

#### 1. View Training Progress

The training process shows:
- **Episode rewards** - How well the agent is performing over time
- **Q-value estimates** - The learned value function
- **Loss values** (for DDQN) - How well the neural network is learning

#### 2. Interpret Strategy Heatmaps

**Q-Learning Heatmaps:**
- X-axis: Time (from 0 to T)
- Y-axis: Inventory level (binned by `kappa`)
- Color: Optimal action (bid/ask depth) or Q-value

**Example Interpretation:**
- Darker colors = deeper quotes (further from best bid/ask)
- Lighter colors = shallower quotes (closer to best bid/ask)
- Patterns show how the agent adjusts strategy based on inventory and time

#### 3. Analyze Performance Metrics

```python
# Read performance table
with open("mc_model/results/mc_model/mc_example/table_benchmarking", "r") as f:
    print(f.read())
```

The table shows:
- **Mean reward** - Average cumulative reward per episode
- **Standard deviation** - Variability in performance
- **Comparison** - How RL strategies compare to:
  - Constant strategies (always quote at fixed depth)
  - Random strategies (random quote depths)
  - Analytical strategies (for simple model only)

#### 4. Visualize Trading Dynamics

The `visualization_mean.png` shows three key processes:

1. **Inventory Process (Q_t)**
   - Shows how the agent's position changes over time
   - Positive = long position, Negative = short position
   - Confidence intervals show variability

2. **Cash Process (X_t)**
   - Shows accumulated cash from executed trades
   - Increases when trades execute at favorable prices

3. **Value Process (V_t = X_t + H_t)**
   - Total portfolio value (cash + inventory value at mid-price)
   - This is what the agent optimizes

#### 5. Interactive Agent Usage

```python
from mc_model.training.deep_rl_batch import (
    load_agent, load_arguments, load_file_names,
    get_env_function, setup_batch_env, setup_ddqn_agent
)

outdir = "mc_model/results/mc_model_deep/mc_deep_example/"

# Load model
model_names, _ = load_file_names(outdir)
args, info = load_arguments(outdir)

# Create environment
env_function = get_env_function()
vec_env = setup_batch_env(args, env_function, num_envs=1)

# Load trained agent
agent = load_agent(
    setup_ddqn_agent(vec_env, info, gpu=-1),
    f"{outdir}model_folder/{model_names[0]}/"
)

# Run a single episode
obs = vec_env.reset()
done = False
total_reward = 0

while not done:
    action = agent.act(obs[0])  # Agent selects action
    obs, reward, done, info = vec_env.step([action])
    total_reward += reward[0]
    print(f"Time: {info[0]['time']}, Inventory: {info[0]['inventory']}, "
          f"Action: {action}, Reward: {reward[0]:.4f}")

print(f"Total episode reward: {total_reward:.4f}")
```

## 6. Visualization and Simulation

### How to Visualize Trained Models

#### Q-Learning Visualization

**Load and evaluate:**
```python
from mc_model.evaluation.mc_model_evaluation import evaluate_Q_matrix, load_Q
from mc_model.training.q_learning import heatmap_Q, show_Q

# Load a Q-table
Q_tab, args, n, rewards, Q_zero, x_values = load_Q(
    "Q_dt1_T100_num_time_buckets100_kappa3_num_levels10_default_order_size5_max_quote_depth5_n3000_1",
    folder_mode=True,
    folder_name="mc_example"
)

# Evaluate the strategy (runs n episodes and collects statistics)
rewards, opt_action, Q_star, Qs, Xs, Vs = evaluate_Q_matrix(
    matrix_path="Q_dt1_T100_..._1.pkl",
    n=1000,  # number of test episodes
    folder_mode=True,
    folder_name="mc_example",
    return_X_Q_V=True  # Returns inventory, cash, value processes
)

# Visualize Q-values as heatmaps
heatmap_Q(Q_tab, args)  # Shows optimal Q-values across states
show_Q(Q_tab, args)      # Shows optimal actions across states
```

**Generated visualizations:**
- Heatmaps of Q-values across (inventory, time) states
- Heatmaps of optimal actions (bid/ask depths) across states
- Inventory, cash, and value process trajectories
- Performance comparisons with benchmark strategies

#### DDQN Visualization

**Comprehensive evaluation (generates all plots automatically):**
```python
from mc_model.training.deep_rl_batch import evaluate_DDQN_batch

evaluate_DDQN_batch(
    outdir="mc_model/results/mc_model_deep/mc_deep_example/",
    n_test=10,           # Number of test episodes
    c=1,                 # Constant strategy depth for benchmarking
    Q=3,                 # Inventory level for strategy visualization
    gpu=-1,              # -1 for CPU, 0+ for GPU
    randomize_start=False
)
```

**Generated visualizations (saved in `image_folder/`):**
- `training_graph.png` - Training curves showing:
  - Q-value estimates over training steps
  - Average episode rewards over training
  - Loss values over training
- `visualization_mean.png` - Mean strategy performance:
  - Inventory process `Q_t` over time (with confidence intervals)
  - Cash process `X_t` over time
  - Value process `V_t = X_t + H_t` over time
- `visualization_all.png` - All individual runs overlaid
- `ask_heat_randomized_10.png` / `bid_heat_randomized_10.png` - Strategy heatmaps showing optimal ask/bid depths across different states
- `box_plot_benchmarking.png` - Performance comparison with constant and random strategies
- `box_plot_different_runs.png` - Performance comparison across different training runs
- `heatmap_standard_deviation_100.png` - Strategy stability heatmaps
- `heatmap_n_unique_actions_100.png` - Action diversity heatmaps
- Tables with performance metrics (average rewards, standard deviations)

**Manual agent usage:**
```python
from mc_model.training.deep_rl_batch import (
    load_agent, load_arguments, load_file_names,
    get_env_function, setup_batch_env, setup_ddqn_agent
)

outdir = "mc_model/results/mc_model_deep/mc_deep_example/"
model_names, _ = load_file_names(outdir)
args, info = load_arguments(outdir)

# Create environment
env_function = get_env_function()
vec_env = setup_batch_env(args, env_function, num_envs=info["num_envs"])

# Load a specific agent
agent = load_agent(
    setup_ddqn_agent(vec_env, info, gpu=-1),
    f"{outdir}model_folder/{model_names[0]}/"
)

# Use agent to act in environment
obs = vec_env.reset()
action = agent.act(obs[0])  # Select action based on current observation
```

### How Simulation Works

**Episode Structure:**
1. **Initialization:** Environment resets to `t=0` with initial inventory `Q_0=0`, cash `X_0=0`, and LOB state
2. **Trading Loop (t=0 to t=T-dt):**
   - Agent observes state (inventory, time, LOB)
   - Agent selects action (bid/ask quote depths)
   - Agent places limit orders in the LOB
   - LOB simulates market events (limit orders, cancellations, market orders)
   - If market orders hit agent's quotes, trades execute:
     - Agent's cash and inventory update
     - Agent receives immediate reward (spread earned minus inventory penalty)
   - Time advances: `t ← t + dt`
3. **Termination (t=T):**
   - Agent is forced to liquidate all inventory at market prices
   - Final reward includes liquidation value
   - Episode ends, total cumulative reward is recorded

**Simulation Visualization:**
The visualization functions run multiple episodes and track:
- **Inventory process `Q_t`:** How the agent's position changes over time
- **Cash process `X_t`:** How the agent's cash accumulates from trades
- **Value process `V_t = X_t + H_t`:** Total portfolio value (cash + inventory value at mid-price)

These processes are plotted as time series with confidence intervals showing variability across episodes.

## 7. Key Files for Implementation

### For Q-Learning:
- **`mc_model/training/q_learning.py`** - Main training file
  - `tabular_Q_learning()` - Core Q-learning function
  - `Q_learning_multiple()` - Run multiple Q-learning runs
  - `save_Q()` / `load_Q()` - Save/load Q-tables

- **`mc_model/environments/mc_model/mc_environment.py`** - Environment class
  - `MonteCarloEnv` - The gym environment for tabular Q-learning

- **`mc_model/evaluation/mc_model_evaluation.py`** - Evaluation functions
  - `evaluate_Q_matrix()` - Evaluate trained Q-tables
  - `evaluate_constant_strategy()` - Benchmark strategies

### For DDQN:
- **`mc_model/training/deep_rl_batch.py`** - Main training file
  - `setup_ddqn_agent()` - Create DDQN agent
  - `train_pfrl_agent_batch()` - Train the agent
  - `train_multiple_agents_batch()` - Train multiple runs
  - `evaluate_DDQN_batch()` - Evaluate trained models (generates all visualizations)
  - `load_agent()` - Load saved models
  - `visualize_strategies()` - Generate strategy visualizations
  - `sample_strategies()` - Sample episodes from trained agent

- **`mc_model/environments/mc_model/mc_environment_deep.py`** - Environment class
  - `MonteCarloEnvDeep` - The gym environment for deep RL

### Reference Notebooks:
- **`mc_model/notebooks/Q-learning_in_the_Markov_chain_model.ipynb`** - Complete Q-learning example
- **`mc_model/notebooks/DDQN_in_the_Markov_chain_model.ipynb`** - Complete DDQN example

## 8. Project Structure

The codebase is organized into two main model directories:

```
code/
├── mc_model/                          # Markov Chain model files
│   ├── training/                      # Training scripts
│   │   ├── q_learning.py      # Q-learning training
│   │   └── deep_rl_batch.py   # DDQN training
│   ├── evaluation/                    # Evaluation scripts
│   │   └── mc_model_evaluation.py         # Q-learning evaluation
│   ├── notebooks/                     # Jupyter notebooks
│   │   ├── Q-learning_in_the_Markov_chain_model.ipynb
│   │   ├── DDQN_in_the_Markov_chain_model.ipynb
│   │   └── simulate_strategies_mc_*.ipynb
│   ├── environments/                  # Environment implementations
│   │   └── mc_model/
│   │       ├── mc_environment.py           # Q-learning environment
│   │       ├── mc_environment_deep.py      # DDQN environment
│   │       ├── mc_lob_simulation_class.py  # LOB simulation
│   │       └── lob_utils/                  # LOB utilities
│   ├── utils/                         # Utility functions
│   │   └── mc_model/
│   │       ├── plotting.py                 # Plotting utilities
│   │       └── plot_lob.py                 # LOB plotting
│   └── results/                       # Trained models and outputs
│       ├── mc_model/                  # Q-learning results
│       │   └── mc_example/            # Example Q-tables and plots
│       └── mc_model_deep/            # DDQN results
│           └── mc_deep_example/       # Example models and plots
│
├── simple_model/                      # Simple Probabilistic model files
│   ├── training/                      # Training scripts
│   │   └── simple_model_mm_q_learning.py  # Q-learning training
│   ├── evaluation/                    # Evaluation scripts
│   │   └── simple_model_evaluation.py      # Q-learning evaluation
│   ├── notebooks/                     # Jupyter notebooks
│   │   ├── Q-learning_in_the_simple_probabilistic_model.ipynb
│   │   └── simulating_strategies_simple.ipynb
│   ├── environments/                  # Environment implementations
│   │   └── simple_model/
│   │       └── simple_model_mm.py          # Simple model environment
│   ├── utils/                         # Utility functions
│   │   └── simple_model/
│   │       ├── plotting.py                 # Plotting utilities
│   │       └── plotting_rates.py          # Hyperparameter plotting
│   └── results/                       # Trained models and outputs
│       └── simple_model/
│           └── spm_example/           # Example Q-tables and plots
│
├── images/                            # Shared image files
│   ├── LOBDynamics.png               # LOB illustration
│   ├── LOBIllustration.png           # LOB structure
│   ├── MDP.png                       # MDP diagram
│   └── *.png                         # Other documentation images
│
├── requirements.txt                   # Python dependencies
├── README.md                         # Project overview
└── SETUP_GUIDE.md                    # This file
```

### Quick Start Examples

**Train a Q-Learning model (Simple Model):**
```bash
cd code
python -c "
from simple_model.evaluation.simple_model_evaluation import Q_learning_comparison
Q_learning_comparison(
    n_train=1000, n_test=100, n_runs=1,
    args={'d':4, 'T':20, 'dp':0.01, 'min_dp':0, 'phi':1e-4},
    Q_learning_args={'epsilon_start':1, 'epsilon_end':0.05, 'epsilon_cutoff':0.5,
                     'alpha_start':0.5, 'alpha_end':0.001, 'beta_start':1, 
                     'beta_end':0.05, 'beta_cutoff':0.5, 'exploring_starts':True},
    folder_mode=True, folder_name='spm_quick_test', save_mode=True
)
"
```

**Visualize existing results:**
```python
# View Q-learning results
from mc_model.evaluation.mc_model_evaluation import load_Q
from mc_model.training.q_learning import show_Q

Q_tab, args, _, _, _, _ = load_Q(
    "Q_dt1_T100_num_time_buckets100_kappa3_num_levels10_default_order_size5_max_quote_depth5_n3000_1",
    folder_mode=True, folder_name="mc_example"
)
show_Q(Q_tab, args)  # Displays optimal strategy heatmap
```
