"""
Results Collection and Export

Aggregates per-episode rollout statistics into summary metrics and
optionally exports rollout trajectories to HDF5 datasets or video files.
"""

import json
import logging
from collections import OrderedDict
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


def list_of_flat_dict_to_dict_of_list(list_of_dict: List[Dict]) -> OrderedDict:
    """
    Convert a list of flat dictionaries to a dictionary of lists.

    Each input dictionary should map string keys to scalar or array values
    (not nested dicts).

    Args:
        list_of_dict: List of flat dictionaries with consistent keys.

    Returns:
        An ``OrderedDict`` mapping each key to a list of values across
        all input dictionaries.
    """
    dic = OrderedDict()
    for d in list_of_dict:
        for k in d:
            if k not in dic:
                dic[k] = []
            dic[k].append(d[k])
    return dic


def collect_and_summarize_results(
    rollout_stats: List[Dict],
) -> Dict:
    """
    Aggregate per-episode statistics into summary metrics.

    Args:
        rollout_stats: List of per-episode stat dictionaries, each
            containing keys ``Return``, ``Horizon``, ``Success_Rate``.

    Returns:
        A dictionary with averaged metrics plus ``Num_Success``.

    Example::

        stats_list = [
            {"Return": 1.0, "Horizon": 200, "Success_Rate": 1.0},
            {"Return": 0.5, "Horizon": 400, "Success_Rate": 0.0},
        ]
        summary = collect_and_summarize_results(stats_list)
        # {"Return": 0.75, "Horizon": 300.0, "Success_Rate": 0.5, "Num_Success": 1.0}
    """
    if not rollout_stats:
        logger.warning("No rollout statistics to summarize")
        return {}

    aggregated = list_of_flat_dict_to_dict_of_list(rollout_stats)
    avg_stats = {k: np.mean(aggregated[k]) for k in aggregated}
    avg_stats["Num_Success"] = np.sum(aggregated.get("Success_Rate", [0.0]))

    logger.info("Average Rollout Stats:")
    logger.info("%s", json.dumps({k: float(v) for k, v in avg_stats.items()}, indent=2))

    return avg_stats


def export_trajectories_to_hdf5(
    data_writer,
    episode_index: int,
    traj: Dict,
    include_obs: bool = False,
) -> int:
    """
    Write a single episode trajectory to an open HDF5 file.

    Args:
        data_writer: An ``h5py.Group`` (typically ``f["data"]``) to write
            episode data into.
        episode_index: Zero-based episode index, used for the group name
            (``demo_0``, ``demo_1``, ...).
        traj: Trajectory dictionary from :func:`src.evaluation.rollout.run_rollout`.
        include_obs: If *True*, write high-dimensional observations.

    Returns:
        The number of transitions (samples) written for this episode.
    """
    ep_grp = data_writer.create_group(f"demo_{episode_index}")
    ep_grp.create_dataset("actions", data=np.array(traj["actions"]))
    ep_grp.create_dataset("states", data=np.array(traj["states"]))
    ep_grp.create_dataset("rewards", data=np.array(traj["rewards"]))
    ep_grp.create_dataset("dones", data=np.array(traj["dones"]))

    if include_obs and "obs" in traj:
        for k in traj["obs"]:
            ep_grp.create_dataset(f"obs/{k}", data=np.array(traj["obs"][k]))
            ep_grp.create_dataset(f"next_obs/{k}", data=np.array(traj["next_obs"][k]))

    num_samples = traj["actions"].shape[0]
    if "model" in traj["initial_state_dict"]:
        ep_grp.attrs["model_file"] = traj["initial_state_dict"]["model"]
    ep_grp.attrs["num_samples"] = num_samples

    return num_samples
