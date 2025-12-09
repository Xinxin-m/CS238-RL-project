"""
Utilities to record and replay Monte Carlo market environments so multiple
agents can experience the exact same sequence of order-flow events.
"""

from __future__ import annotations

import copy
import pickle
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from mc_model.evaluation import mc_model_evaluation as mc_q


def filter_args_for_monte_carlo_env(args: Dict[str, Any]) -> Dict[str, Any]:
    """
    Helper to keep only arguments accepted by MonteCarloEnv.
    Mirrors logic used elsewhere but defined locally to avoid circular deps.
    """

    incompatible_params = ["reward_scale"]
    return {k: v for k, v in args.items() if k not in incompatible_params}


def _deepcopy_simulation_results(results: Dict[str, Any]) -> Dict[str, Any]:
    """Return a deepcopy of the simulation results dictionary."""
    copied = {}
    for key, value in results.items():
        if isinstance(value, np.ndarray):
            copied[key] = value.copy()
        else:
            copied[key] = copy.deepcopy(value)
    return copied


@dataclass
class SimulationRecorder:
    """
    Wraps a MarkovChainLobModel.simulate call to capture every set of events
    produced during an environment episode.
    """

    records: List[Dict[str, Any]]
    _original_simulate: Optional[Any] = None

    def attach(self, mc_model) -> None:
        """Monkey-patch mc_model.simulate so every call is recorded."""
        if self._original_simulate is not None:
            return

        self._original_simulate = mc_model.simulate

        def simulate_with_record(self_obj, *args, **kwargs):
            result = self._original_simulate(*args, **kwargs)
            self.records.append(
                {
                    "result": _deepcopy_simulation_results(result),
                    "kwargs": copy.deepcopy(kwargs),
                }
            )
            return result

        mc_model.simulate = types.MethodType(simulate_with_record, mc_model)

    def detach(self, mc_model) -> None:
        """Restore the original simulate method."""
        if self._original_simulate is not None:
            mc_model.simulate = self._original_simulate
            self._original_simulate = None


@dataclass
class SimulationReplayer:
    """
    Replaces MarkovChainLobModel.simulate with a deterministic iterator over a
    previously recorded sequence of events.
    """

    records: List[Dict[str, Any]]
    _original_simulate: Optional[Any] = None
    _idx: int = 0

    def attach(self, mc_model) -> None:
        """Monkey-patch simulate to return recorded data."""
        if self._original_simulate is not None:
            return

        self._original_simulate = mc_model.simulate

        def simulate_replay(self_obj, *args, **kwargs):
            if self._idx >= len(self.records):
                raise RuntimeError("Replay dataset exhausted.")
            record = self.records[self._idx]
            self._idx += 1
            
            # Get the recorded simulation results
            result = _deepcopy_simulation_results(record["result"])
            
            # CRITICAL FIX: Apply the recorded events to update the orderbook state
            # The simulate() method normally updates self.ob internally via transition(),
            # but when replaying, we need to manually apply the events to the current
            # orderbook state (which includes the MM's orders placed before simulate was called).
            # We reconstruct event_dict from the recorded arrays and apply each event.
            if "ob" in result and "num_events" in result:
                num_events = result["num_events"]
                if num_events > 0:
                    # Apply each recorded event to the current orderbook state
                    for e in range(num_events):
                        event_dict = {
                            "event": int(result["event"][e]),
                            "level": int(result["level"][e]),
                            "abs_level": int(result["abs_level"][e]),
                            "size": int(result["size"][e]),
                            "time": float(result["time"][e]) if "time" in result else 0.0,
                        }
                        # Apply the event to update the orderbook
                        self_obj.transition(event_dict)
            
            return result

        mc_model.simulate = types.MethodType(simulate_replay, mc_model)

    def detach(self, mc_model) -> None:
        """Restore the original simulate method."""
        if self._original_simulate is not None:
            mc_model.simulate = self._original_simulate
            self._original_simulate = None
            self._idx = 0


def record_market_instance(
    args: Dict[str, Any],
    seed: Optional[int] = None,
    neutral_action: Optional[Dict[str, Any]] = None,
    save_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Record a full sequence of market events by running a single environment
    episode with a neutral quoting policy.
    """
    if seed is not None:
        np.random.seed(seed)
        import random

        random.seed(seed)

    filtered_args = filter_args_for_monte_carlo_env(args).copy()
    filtered_args["randomize_reset"] = False
    env = mc_q.MonteCarloEnv(**filtered_args, debug=False)
    env.reset(randomized=False)

    recorder = SimulationRecorder(records=[])
    recorder.attach(env.mc_model)

    max_quote_depth = filtered_args.get("max_quote_depth", 5)
    if neutral_action is None:
        depth = max_quote_depth // 2 + 1
        neutral_action = mc_q.tuple_action_to_dict((depth, depth, 0))

    while env.t < env.T:
        env.step(neutral_action)

    recorder.detach(env.mc_model)

    recording = {
        "records": recorder.records,
        "args": filtered_args,
        "seed": seed,
        "neutral_action": neutral_action,
    }

    if save_path:
        save_path = str(Path(save_path))
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "wb") as f:
            pickle.dump(recording, f)

    return recording


def load_market_instance(path: str) -> Dict[str, Any]:
    """Load a previously recorded market instance from disk."""
    with open(path, "rb") as f:
        return pickle.load(f)

