"""
Environment Reconstruction

Recreates the simulation environment from the metadata embedded in a
checkpoint.  The metadata includes the environment name, robosuite
configuration (robot type, controller settings), and any additional
keyword arguments.  The builder configures the environment for evaluation
with appropriate rendering settings.
"""

import logging
from typing import Optional, Tuple

import robomimic.utils.file_utils as FileUtils

logger = logging.getLogger(__name__)


def create_env_from_checkpoint(
    ckpt_dict: dict,
    env_name: Optional[str] = None,
    render: bool = False,
    render_offscreen: bool = False,
    verbose: bool = False,
) -> Tuple:
    """
    Create a simulation environment from checkpoint metadata.

    The environment is reconstructed to match the exact training conditions
    (robot, controller, observation space).  The caller can optionally
    override the environment name to evaluate cross-task transfer.

    Args:
        ckpt_dict: Loaded checkpoint dictionary (from
            :func:`src.checkpoint.loader.load_policy_from_checkpoint`).
        env_name: Override the environment name stored in the checkpoint.
            Useful for testing cross-task generalisation.
        render: If *True*, enable on-screen rendering (requires a display).
        render_offscreen: If *True*, enable off-screen rendering for video
            capture.  Forced to *True* automatically when the checkpoint
            uses image observations.
        verbose: If *True*, print environment info after creation.

    Returns:
        A tuple of ``(env, ckpt_dict)`` where *env* is an ``EnvBase``
        instance and *ckpt_dict* is passed through for convenience.

    Example::

        from src.environment.builder import create_env_from_checkpoint

        env, _ = create_env_from_checkpoint(
            ckpt_dict=ckpt_dict,
            render_offscreen=True,
        )
    """
    env_meta = ckpt_dict.get("env_metadata", {})
    resolved_name = env_name or env_meta.get("env_name", "unknown")
    logger.info("Reconstructing environment: %s", resolved_name)

    env, ckpt_dict = FileUtils.env_from_checkpoint(
        ckpt_dict=ckpt_dict,
        env_name=env_name,
        render=render,
        render_offscreen=render_offscreen,
        verbose=verbose,
    )

    logger.info("Environment ready — action dim: %d", env.action_dimension)

    return env, ckpt_dict
