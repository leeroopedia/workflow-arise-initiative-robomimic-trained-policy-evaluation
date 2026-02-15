# Robomimic Trained Policy Evaluation

> Load a trained robomimic policy checkpoint and evaluate it through environment rollouts with optional video recording and dataset export.

## Overview

### What is this?

This workflow takes a trained robot manipulation policy (saved as a `.pth` checkpoint) and runs it in simulation to measure how well it performs. It reports success rates, cumulative rewards, and episode lengths, and can record videos or save rollout data for further analysis.

### Why use this?

After training a policy with robomimic, you need a structured way to evaluate it. This workflow handles checkpoint restoration (including normalization statistics and recurrent hidden states), environment reconstruction from saved metadata, multi-episode rollout execution, and results aggregation — all in a single command.

### When to use this?

Use this workflow when you need to:

- **Benchmark** a trained model across different checkpoints or training runs
- **Generate videos** of policy rollouts for papers, presentations, or debugging
- **Collect rollout data** as an HDF5 dataset (e.g. for DAgger-style dataset aggregation)
- **Compare algorithms** by evaluating multiple policies on the same task
- **Test cross-task transfer** by overriding the environment at evaluation time

**Example use cases:**
- Evaluate a BC-RNN policy on the Lift task after 200 epochs of training
- Record side-by-side camera videos of a policy performing the Can task
- Generate a new demonstration dataset from policy rollouts for further training

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 1.12+
- A robomimic-compatible simulation backend (robosuite 1.4+)
- A trained checkpoint `.pth` file (produced by robomimic's training pipeline)
- GPU recommended for faster rollouts with image observations

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-arise-initiative-robomimic-trained-policy-evaluation.git
cd workflow-arise-initiative-robomimic-trained-policy-evaluation
pip install -r requirements.txt
```

### Basic Usage

```bash
# Evaluate a policy with 50 rollouts (horizon read from checkpoint)
python scripts/evaluate_policy.py --agent /path/to/model.pth --n_rollouts 50 --seed 0
```

---

## Project Structure

```
workflow-arise-initiative-robomimic-trained-policy-evaluation/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml               # Default evaluation parameters
├── src/
│   ├── __init__.py
│   ├── checkpoint/
│   │   ├── __init__.py
│   │   └── loader.py              # Step 1: Checkpoint loading
│   ├── environment/
│   │   ├── __init__.py
│   │   └── builder.py             # Step 2: Environment reconstruction
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── rollout.py             # Step 3: Rollout execution
│   │   └── collector.py           # Step 4: Results collection & export
│   └── utils/
│       ├── __init__.py
│       └── logging.py             # Logging configuration
├── scripts/
│   └── evaluate_policy.py         # Main entry point
└── tests/
    ├── __init__.py
    └── test_collector.py           # Unit tests for results aggregation
```

**Why this structure?** The workflow has four distinct steps (load checkpoint, build environment, run rollouts, collect results). Each step maps to a subpackage under `src/`, making it easy to import individual components for custom evaluation scripts. The `scripts/` directory provides the main CLI entry point, while `config/` stores reusable defaults.

---

## Configuration

### CLI Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--agent` | Path to `.pth` checkpoint file | **required** |
| `--n_rollouts` | Number of rollout episodes | `27` |
| `--horizon` | Max timesteps per episode | from checkpoint |
| `--env` | Override environment name | from checkpoint |
| `--seed` | Random seed for reproducibility | `None` |
| `--render` | On-screen rendering | `false` |
| `--video_path` | Path for video output (`.mp4`) | `None` |
| `--video_skip` | Record frame every N steps | `5` |
| `--camera_names` | Camera(s) for rendering | `agentview` |
| `--dataset_path` | Path for HDF5 dataset output | `None` |
| `--dataset_obs` | Include observations in HDF5 | `false` |
| `--verbose` | Print detailed loading info | `false` |

### Default Config File

The `config/default.yaml` file documents all default values. You can reference it when building custom evaluation scripts.

---

## Detailed Usage

### Step-by-Step Guide

The evaluation workflow runs four steps in sequence:

1. **Checkpoint Loading** — Deserializes the `.pth` file, restores model weights, normalization statistics, and wraps the model in a `RolloutPolicy` for inference.

2. **Environment Reconstruction** — Creates the simulation environment from metadata stored in the checkpoint (environment name, robot type, controller config). Ensures consistency with training conditions.

3. **Rollout Execution** — Runs the policy for `n_rollouts` episodes. Each episode resets the environment, queries the policy at each timestep, and records transitions until success, done, or horizon is reached.

4. **Results Collection** — Aggregates per-episode statistics (Return, Horizon, Success_Rate) and prints a summary. Optionally writes video and/or HDF5 files.

### Recording Videos

```bash
python scripts/evaluate_policy.py --agent /path/to/model.pth \
    --n_rollouts 50 --horizon 400 --seed 0 \
    --video_path results/eval_video.mp4 \
    --camera_names agentview robot0_eye_in_hand
```

Multiple cameras are concatenated horizontally in the output video at 20 FPS.

### Exporting Rollouts to HDF5

```bash
# Without observations (compact — states can be re-rendered later)
python scripts/evaluate_policy.py --agent /path/to/model.pth \
    --n_rollouts 50 --horizon 400 --seed 0 \
    --dataset_path results/rollouts.hdf5

# With full observations
python scripts/evaluate_policy.py --agent /path/to/model.pth \
    --n_rollouts 50 --horizon 400 --seed 0 \
    --dataset_path results/rollouts.hdf5 --dataset_obs
```

### Cross-Task Evaluation

Override the environment name to test whether a policy trained on one task transfers to another:

```bash
python scripts/evaluate_policy.py --agent /path/to/lift_model.pth \
    --env PickPlaceCan --n_rollouts 20
```

### Using Components Programmatically

```python
from src.checkpoint.loader import load_policy_from_checkpoint
from src.environment.builder import create_env_from_checkpoint
from src.evaluation.rollout import run_rollout
from src.evaluation.collector import collect_and_summarize_results

policy, ckpt_dict = load_policy_from_checkpoint("model.pth")
env, _ = create_env_from_checkpoint(ckpt_dict)

stats_list = []
for _ in range(10):
    stats, traj = run_rollout(policy, env, horizon=400)
    stats_list.append(stats)

summary = collect_and_summarize_results(stats_list)
print(f"Success rate: {summary['Success_Rate']:.1%}")
```

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Code Style

This project follows standard Python conventions: type hints on public APIs, docstrings with Args/Returns sections, and structured logging via the `logging` module.

---

## References

- [robomimic repository](https://github.com/ARISE-Initiative/robomimic) — Source framework for robot learning from demonstrations
- [robomimic documentation](https://robomimic.github.io/docs/introduction/overview.html) — Official docs
- [Using Pretrained Models](https://robomimic.github.io/docs/tutorials/using_pretrained_models.html) — Tutorial on loading and evaluating trained policies
- [robosuite](https://robosuite.ai/) — Simulation framework for robot manipulation

---

## License

This project is released under the MIT License.
