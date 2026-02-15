"""
Checkpoint Loading

Loads trained robomimic policy checkpoints and restores the full policy
including network weights, observation/action normalization statistics,
and the training configuration.

The checkpoint `.pth` file is self-contained: it stores the serialized model
weights, algorithm name, config JSON, environment metadata, shape metadata,
and normalization statistics.  The loading pipeline deserializes the config,
instantiates the correct algorithm class via `algo_factory`, loads the network
weights with `model.deserialize`, and wraps the result in a `RolloutPolicy`
for inference.
"""

import logging
from typing import Optional, Tuple

import numpy as np
import torch

import robomimic.utils.file_utils as FileUtils
import robomimic.utils.torch_utils as TorchUtils

logger = logging.getLogger(__name__)


def load_policy_from_checkpoint(
    ckpt_path: str,
    device: Optional[torch.device] = None,
    verbose: bool = False,
) -> Tuple:
    """
    Restore a trained RolloutPolicy from a checkpoint file.

    This is a thin wrapper around ``FileUtils.policy_from_checkpoint`` that
    adds structured logging and lets callers pass the checkpoint path as the
    sole required argument.

    Args:
        ckpt_path: Path to the ``.pth`` checkpoint file produced by
            ``TrainUtils.save_model``.
        device: Torch device to place the model on.  When *None*, the device
            is inferred from the training config stored in the checkpoint
            (CUDA if available and enabled during training, else CPU).
        verbose: If *True*, print the restored config and policy summary.

    Returns:
        A tuple of ``(policy, ckpt_dict)`` where *policy* is a
        ``RolloutPolicy`` instance ready for environment interaction, and
        *ckpt_dict* is the raw checkpoint dictionary (useful for
        environment reconstruction in subsequent steps).

    Raises:
        FileNotFoundError: If *ckpt_path* does not exist.
        KeyError: If the checkpoint is missing required keys.

    Example::

        from src.checkpoint.loader import load_policy_from_checkpoint

        policy, ckpt_dict = load_policy_from_checkpoint(
            ckpt_path="checkpoints/model_epoch_200.pth",
            device=torch.device("cuda:0"),
        )
    """
    if device is None:
        device = TorchUtils.get_torch_device(try_to_use_cuda=True)

    logger.info("Loading policy from checkpoint: %s", ckpt_path)
    logger.info("Target device: %s", device)

    policy, ckpt_dict = FileUtils.policy_from_checkpoint(
        ckpt_path=ckpt_path,
        device=device,
        verbose=verbose,
    )

    algo_name = ckpt_dict.get("algo_name", "unknown")
    logger.info("Restored algorithm: %s", algo_name)

    return policy, ckpt_dict


def load_config_from_checkpoint(
    ckpt_dict: dict,
    verbose: bool = False,
) -> Tuple:
    """
    Extract the training configuration from a loaded checkpoint dictionary.

    Args:
        ckpt_dict: Checkpoint dictionary (e.g. second return value from
            :func:`load_policy_from_checkpoint`).
        verbose: If *True*, print the full config JSON.

    Returns:
        A tuple of ``(config, ckpt_dict)``.
    """
    logger.info("Extracting config from checkpoint dict")
    config, ckpt_dict = FileUtils.config_from_checkpoint(
        ckpt_dict=ckpt_dict,
        verbose=verbose,
    )
    return config, ckpt_dict
