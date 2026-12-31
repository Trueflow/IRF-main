# IRF
Unity ML-Agents-based Multi-Agent Reinforcement Learning Tool

## Overview

This repository provides a multi-agent reinforcement learning framework built on a **pre-built Unity ML-Agents environment**. Unity Editor and the Unity-side ML-Agents package are not required to run the provided builds. Install the Python dependencies and extract the appropriate Unity build before running an experiment.

Experimental artifacts accompanying the study are hosted separately on [Hugging Face: Trueflow/IRF-artifacts](https://huggingface.co/Trueflow/IRF-artifacts).

## 1. Environment Setup

### 1.1. Clone the repository

Git LFS is required to retrieve the compressed Unity builds.

```bash
git lfs install
git clone https://github.com/Trueflow/IRF.git
cd IRF
git lfs pull
```

### 1.2. Python and dependencies

The repository includes a `.python-version` file specifying **Python 3.10.12**. With [uv](https://docs.astral.sh/uv/) installed, run:

```bash
uv venv --python 3.10.12
uv sync
```

The project dependencies are pinned in `pyproject.toml` and `uv.lock`:

- Python 3.10.12
- `mlagents==1.1.0`
- `mlagents-envs==1.1.0`
- `python-box==7.3.2`
- `torch==2.2.1`

The project selects the PyTorch CUDA 12.1 wheel index on Windows. Check PyTorch and GPU compatibility on the target machine before running experiments.

### 1.3. Pre-built Unity environments

Compressed builds for Windows and Linux are available in [`builds/`](builds/). Select the archive for the required operating system, opponent type, and scenario. Extract the complete build, preserving its accompanying data files.

The code expects the following directory structure under `src/UnityEnv/`:

```text
<OS>/
  RBA/<environment>/MARLvsRBA
  RSA/MARL/<environment>/MARLvsRSA
  MARLvsMARL/<environment>/MARLvsMARL
```

The executable extension is `.exe` on Windows and `.x86_64` on Linux. If an extracted directory retains an older environment name, rename it to match the corresponding environment key below. Alternatively, specify the executable directly using `--env-executable` for training or `--env-path` for standalone RBA evaluation. On Linux, grant executable permission if necessary.

## 2. Running the Code

### 2.1. Available scenarios

| Environment key | Scenario |
| --- | --- |
| `i2a1` | 3v3 |
| `i3a2l1` | 6v6 |
| `i3a3l3` | 9v9 |
| `i3a2l1_r_3` | 6v6, stochasticity level 3 |
| `i3a2l1_r_7` | 6v6, stochasticity level 7 |

Environment settings are stored in `src/UnityEnv/EnvInfo.yaml`. Training and evaluation settings are stored in `src/RLsetting.yaml` and `src/config/`.

### 2.2. Run training

From the repository root, after extracting the corresponding Unity build:

```bash
uv run python src/main.py --alg irf --env i3a3l3 --opponent rba --seed 1001
```

The default configuration uses IRF against the rule-based opponent in the 9v9 scenario. The command-line options allow users to select a run without editing `src/RLsetting.yaml`.

### 2.3. Available frameworks and algorithms

**Frameworks**

- `marl`: learning agents in a multi-agent environment.
- `rsa`: an opponent that selects actions uniformly at random (Red team).
- `rba`: a fixed rule-based opponent (Red team).

**Public algorithm implementations**

- `irf`: Intrinsic Reward Function, based on Learning Individual Intrinsic Reward (LIIR).
- `coma`: Counterfactual Multi-Agent Policy Gradients (COMA).
- `cds`: Celebrating Diversity in Shared Multi-Agent Reinforcement Learning (CDS).
- `qmix`: QMIX value decomposition.

MA-POCA is provided as a partial reference implementation; EMC implementation files are excluded. See Section 4 for the release scope.

## 3. Command-Line Arguments

| Argument | Description |
| --- | --- |
| `--alg` | Training algorithm |
| `--env` | Environment key |
| `--opponent` | `rsa` or `rba` |
| `--seed` | Explicit random seed |
| `--workerid` | Unique nonnegative Unity worker ID for each concurrent process (default: 0) |
| `--graphic` | `True` to display the Unity environment; `False` by default |
| `--lambda` | Override the IRF reward scaling coefficient |
| `--run-step` | Override training steps |
| `--test-step` | Override evaluation steps |
| `--run-label` | Specify a relative result subdirectory |
| `--env-executable` | Explicit path to the Unity executable |

Run `uv run python src/main.py --help` for the complete argument list. The repository defaults are configurable; use the hyperparameter records and evaluation settings associated with the paper's artifacts when reproducing a reported result.

### 3.1. Rule-based Evaluation During Training

`LearningControl.rule_based_test` in `src/RLsetting.yaml` controls scheduled evaluation against the fixed rule-based opponent. With `execution_mode: queue`, the just-saved checkpoint is copied to an immutable checkpoint directory and an evaluation job is queued. Training can continue while a separate evaluator processes the queued jobs.

By default, scheduled evaluation starts after episode 20 and repeats every 20 episodes, using five evaluation seeds and 20 episodes per seed. Artifacts are written beneath the training run directory:

```text
team0MARL-<algorithm>/
  evaluation_checkpoints/episode_000020/ckpt
  rba_evaluations/episode_000020/
    episodes.csv
    manifest.json
    summary.json
```

To evaluate an existing checkpoint independently, run the following command from the repository root:

```bash
uv run python src/rule_based_test.py --algorithm irf --env i3a2l1 --model-path "path/to/team0MARL-irf" --seeds 1001,1002,1003,1004,1005 --episodes-per-seed 20 --policy-mode native
```

`--model-path` must refer to a directory containing the file named `ckpt`. If the RBA executable is not at the expected location, specify its path with `--env-path`.

Queued evaluations can be processed separately:

```bash
uv run python scripts/run_rba_evaluation_worker.py --results-root src/results/MARLvsRBA --max-parallel 5
```

Use `--exit-when-idle-seconds` to stop the worker after the queue becomes idle.

### 3.2. Reward analysis

The `scripts/` directory includes utilities for evaluating reward traces for a single checkpoint or across training checkpoints. See [scripts/README.md](scripts/README.md) and the scripts' `--help` output for available options.

## 4. Baseline Provenance and Release Scope

IRF is adapted from LIIR; COMA and QMIX are adapted from PyMARL; CDS is adapted from its published codebase.

- **MA-POCA:** The adapted learner and configuration are provided in [`reference/ma-poca/`](reference/ma-poca/). Its attention-based critic was adapted from privately supplied third-party PyTorch code rather than copied from the official Unity ML-Agents repository. The critic is excluded pending redistribution permission. Consequently, this is a partial reference implementation, not a complete runnable MA-POCA implementation.
- **EMC:** The private EMC adaptation used in the study is not redistributed in this public codebase.

See [Third-Party Notices](THIRD_PARTY_NOTICES.md), [MA-POCA implementation details](ma_poca_implementation.md), and [LICENSE](LICENSE) for further information.

## 5. Experimental Artifacts

The experimental artifact repository is available at [Trueflow/IRF-artifacts](https://huggingface.co/Trueflow/IRF-artifacts). Consult that repository for the available checkpoints, experiment records, and analysis materials associated with the study.

The public codebase does not include the complete automated cross-play evaluation workflow or the restricted baseline implementations. The available experimental artifacts support inspection of the reported results; reproducing each experiment from scratch may require additional components.

## 6. Repository Structure

```text
IRF/
  builds/                  # Compressed Unity builds (Git LFS)
  reference/ma-poca/       # Partial MA-POCA reference implementation
  scripts/                 # Evaluation and reward analysis utilities
  src/
    Algorithm/             # Public learner implementations
    config/                # Algorithm configurations
    UnityEnv/              # Environment settings and extracted builds
    main.py                # Training entry point
    rule_based_test.py     # Standalone RBA evaluation
    RLsetting.yaml         # Run configuration
  .python-version
  pyproject.toml
  uv.lock
  LICENSE
  THIRD_PARTY_NOTICES.md
  README.md
```
