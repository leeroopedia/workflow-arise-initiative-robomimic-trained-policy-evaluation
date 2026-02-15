"""
Rollout Execution

Runs a trained policy in an environment for one episode, collecting
per-step transitions (actions, rewards, dones, states) and computing
episode-level statistics (return, horizon, success rate).  Optionally
records video frames and stores full observations.
"""

import logging
from copy import deepcopy
from typing import Dict, List, Optional, Tuple

import numpy as np

import robomimic.utils.tensor_utils as TensorUtils
from robomimic.algo import RolloutPolicy
from robomimic.envs.env_base import EnvBase
from robomimic.envs.wrappers import EnvWrapper

logger = logging.getLogger(__name__)


def run_rollout(
    policy: RolloutPolicy,
    env,
    horizon: int,
    render: bool = False,
    video_writer=None,
    video_skip: int = 5,
    return_obs: bool = False,
    camera_names: Optional[List[str]] = None,
) -> Tuple[Dict, Dict]:
    """
    Execute a single rollout episode.

    The policy is queried at each timestep for an action given the current
    observation.  The environment is stepped, and the transition is
    recorded.  The episode terminates upon task success, an environment
    done signal, or reaching *horizon* steps.

    For RNN-based policies, ``policy.start_episode()`` resets the hidden
    state at the start of each episode.

    Args:
        policy: A ``RolloutPolicy`` wrapping the trained model.
        env: The evaluation environment (``EnvBase`` or ``EnvWrapper``).
        horizon: Maximum number of timesteps per episode.
        render: If *True*, render on-screen (mutually exclusive with
            *video_writer*).
        video_writer: An ``imageio`` writer for off-screen video capture.
        video_skip: Write a video frame every *video_skip* steps.
        return_obs: If *True*, include full observations in the returned
            trajectory.  Excluded by default to save memory.
        camera_names: Camera name(s) for rendering.  Multiple cameras are
            concatenated horizontally in the video output.

    Returns:
        A tuple of ``(stats, traj)``:

        - **stats** — ``dict`` with keys ``Return``, ``Horizon``,
          ``Success_Rate``.
        - **traj** — ``dict`` with keys ``actions``, ``rewards``,
          ``dones``, ``states``, ``initial_state_dict``, and optionally
          ``obs`` / ``next_obs``.
    """
    assert isinstance(env, (EnvBase, EnvWrapper))
    assert isinstance(policy, RolloutPolicy)
    assert not (render and (video_writer is not None)), (
        "Cannot use on-screen rendering and video writer simultaneously"
    )

    if camera_names is None:
        camera_names = ["agentview"]

    policy.start_episode()
    obs = env.reset()
    state_dict = env.get_state()

    # Deterministic reset for robosuite environments
    obs = env.reset_to(state_dict)

    video_count = 0
    total_reward = 0.0
    success = False

    traj = dict(
        actions=[],
        rewards=[],
        dones=[],
        states=[],
        initial_state_dict=state_dict,
    )
    if return_obs:
        traj.update(dict(obs=[], next_obs=[]))

    step_i = 0
    try:
        for step_i in range(horizon):
            # Query the policy
            act = policy(ob=obs)

            # Step the environment
            next_obs, r, done, _ = env.step(act)

            total_reward += r
            success = env.is_success()["task"]

            # On-screen rendering
            if render:
                env.render(mode="human", camera_name=camera_names[0])

            # Off-screen video capture
            if video_writer is not None:
                if video_count % video_skip == 0:
                    video_img = []
                    for cam_name in camera_names:
                        video_img.append(
                            env.render(
                                mode="rgb_array",
                                height=512,
                                width=512,
                                camera_name=cam_name,
                            )
                        )
                    video_img = np.concatenate(video_img, axis=1)
                    video_writer.append_data(video_img)
                video_count += 1

            # Record transition
            traj["actions"].append(act)
            traj["rewards"].append(r)
            traj["dones"].append(done)
            traj["states"].append(state_dict["states"])
            if return_obs:
                traj["obs"].append(obs)
                traj["next_obs"].append(next_obs)

            if done or success:
                break

            obs = deepcopy(next_obs)
            state_dict = env.get_state()

    except env.rollout_exceptions as e:
        logger.warning("Rollout exception: %s", e)

    stats = dict(
        Return=total_reward,
        Horizon=(step_i + 1),
        Success_Rate=float(success),
    )

    # Convert observation lists to dict-of-arrays
    if return_obs:
        traj["obs"] = TensorUtils.list_of_flat_dict_to_dict_of_list(traj["obs"])
        traj["next_obs"] = TensorUtils.list_of_flat_dict_to_dict_of_list(traj["next_obs"])

    # Convert all trajectory lists to numpy arrays
    for k in traj:
        if k == "initial_state_dict":
            continue
        if isinstance(traj[k], dict):
            for kp in traj[k]:
                traj[k][kp] = np.array(traj[k][kp])
        else:
            traj[k] = np.array(traj[k])

    return stats, traj
