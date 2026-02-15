#!/usr/bin/env python3
"""
Evaluate a trained robomimic policy through environment rollouts.

This is the main entry point for the evaluation workflow.  It loads a
trained checkpoint, reconstructs the evaluation environment, runs
multiple rollout episodes, and reports aggregated statistics.  Optionally
records video and/or exports rollout data to HDF5.

Usage:
    # Basic evaluation (50 rollouts, default horizon from checkpoint)
    python scripts/evaluate_policy.py --agent /path/to/model.pth --n_rollouts 50

    # With video recording
    python scripts/evaluate_policy.py --agent /path/to/model.pth \\
        --n_rollouts 50 --horizon 400 --seed 0 \\
        --video_path /path/to/output.mp4 \\
        --camera_names agentview robot0_eye_in_hand

    # Export rollouts to HDF5 dataset
    python scripts/evaluate_policy.py --agent /path/to/model.pth \\
        --n_rollouts 50 --horizon 400 --seed 0 \\
        --dataset_path /path/to/output.hdf5

    # Full options
    python scripts/evaluate_policy.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import h5py
import imageio
import numpy as np
import torch

# Ensure the project root is on sys.path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.checkpoint.loader import load_policy_from_checkpoint, load_config_from_checkpoint
from src.environment.builder import create_env_from_checkpoint
from src.evaluation.rollout import run_rollout
from src.evaluation.collector import collect_and_summarize_results, export_trajectories_to_hdf5
from src.utils.logging import setup_logging

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--agent",
        type=str,
        required=True,
        help="Path to saved checkpoint .pth file",
    )
    parser.add_argument(
        "--n_rollouts",
        type=int,
        default=27,
        help="Number of rollout episodes (default: 27)",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=None,
        help="Override max rollout horizon (default: from checkpoint config)",
    )
    parser.add_argument(
        "--env",
        type=str,
        default=None,
        help="Override environment name (default: from checkpoint)",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Enable on-screen rendering (single camera only)",
    )
    parser.add_argument(
        "--video_path",
        type=str,
        default=None,
        help="Path to save rollout video (.mp4)",
    )
    parser.add_argument(
        "--video_skip",
        type=int,
        default=5,
        help="Record a video frame every N steps (default: 5)",
    )
    parser.add_argument(
        "--camera_names",
        type=str,
        nargs="+",
        default=["agentview"],
        help="Camera name(s) for rendering (default: agentview)",
    )
    parser.add_argument(
        "--dataset_path",
        type=str,
        default=None,
        help="Path to save rollout trajectories as HDF5",
    )
    parser.add_argument(
        "--dataset_obs",
        action="store_true",
        help="Include high-dimensional observations in HDF5 output",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducible rollouts",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed loading information",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging(level=logging.DEBUG if args.verbose else logging.INFO)

    # --- Validation ---
    write_video = args.video_path is not None
    assert not (args.render and write_video), (
        "Cannot use on-screen rendering and video output simultaneously"
    )
    if args.render:
        assert len(args.camera_names) == 1, (
            "On-screen rendering supports a single camera only"
        )

    # --- Step 1: Checkpoint Loading ---
    logger.info("Step 1/4: Loading policy checkpoint")
    policy, ckpt_dict = load_policy_from_checkpoint(
        ckpt_path=args.agent,
        verbose=args.verbose,
    )

    # --- Determine rollout horizon ---
    rollout_horizon = args.horizon
    if rollout_horizon is None:
        config, _ = load_config_from_checkpoint(ckpt_dict=ckpt_dict)
        rollout_horizon = config.experiment.rollout.horizon
        logger.info("Using horizon from checkpoint config: %d", rollout_horizon)

    # --- Step 2: Environment Reconstruction ---
    logger.info("Step 2/4: Reconstructing environment")
    env, _ = create_env_from_checkpoint(
        ckpt_dict=ckpt_dict,
        env_name=args.env,
        render=args.render,
        render_offscreen=write_video,
        verbose=args.verbose,
    )

    # --- Seeding ---
    if args.seed is not None:
        logger.info("Setting random seed: %d", args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    # --- Video writer ---
    video_writer = None
    if write_video:
        video_writer = imageio.get_writer(args.video_path, fps=20)
        logger.info("Video output: %s", args.video_path)

    # --- HDF5 writer ---
    write_dataset = args.dataset_path is not None
    data_writer = None
    data_grp = None
    total_samples = 0
    if write_dataset:
        data_writer = h5py.File(args.dataset_path, "w")
        data_grp = data_writer.create_group("data")
        logger.info("Dataset output: %s", args.dataset_path)

    # --- Step 3: Rollout Execution ---
    logger.info("Step 3/4: Running %d rollout episodes (horizon=%d)", args.n_rollouts, rollout_horizon)
    rollout_stats = []
    for i in range(args.n_rollouts):
        stats, traj = run_rollout(
            policy=policy,
            env=env,
            horizon=rollout_horizon,
            render=args.render,
            video_writer=video_writer,
            video_skip=args.video_skip,
            return_obs=(write_dataset and args.dataset_obs),
            camera_names=args.camera_names,
        )
        rollout_stats.append(stats)
        logger.info(
            "  Episode %d/%d — Return: %.3f, Horizon: %d, Success: %s",
            i + 1, args.n_rollouts, stats["Return"], stats["Horizon"],
            "Yes" if stats["Success_Rate"] > 0 else "No",
        )

        if write_dataset and data_grp is not None:
            n = export_trajectories_to_hdf5(
                data_writer=data_grp,
                episode_index=i,
                traj=traj,
                include_obs=args.dataset_obs,
            )
            total_samples += n

    # --- Step 4: Results Collection and Export ---
    logger.info("Step 4/4: Collecting and summarizing results")
    avg_stats = collect_and_summarize_results(rollout_stats)

    print("\n" + "=" * 50)
    print("Average Rollout Stats")
    print("=" * 50)
    print(json.dumps({k: float(v) for k, v in avg_stats.items()}, indent=4))
    print("=" * 50)

    # Finalize outputs
    if video_writer is not None:
        video_writer.close()
        logger.info("Video saved to %s", args.video_path)

    if write_dataset and data_writer is not None:
        data_grp.attrs["total"] = total_samples
        data_grp.attrs["env_args"] = json.dumps(env.serialize(), indent=4)
        data_writer.close()
        logger.info("Dataset saved to %s (%d total samples)", args.dataset_path, total_samples)

    logger.info("Evaluation complete.")


if __name__ == "__main__":
    main()
