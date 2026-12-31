"""Reproducible, evaluation-only benchmark against a fixed rule-based opponent.

This entry point reuses the environment/config/model setup from ``main.py``
without training, replay insertion, checkpoint selection, or epsilon
exploration.  A fresh Unity process is launched for each evaluation seed.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import yaml
from box import Box
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.exception import UnityWorkerInUseException
from mlagents_envs.side_channel.engine_configuration_channel import (
    EngineConfigurationChannel,
)

import EnvSetting.TeamInfo as teaminfo
import run_utils.EnvManager as EnvManager
from EnvSetting.GameInfo import GameSetting
from Utils.GetConfig import config_env_merge
from main import set_random_seed
from modules.action_selector import action_selector_registry
from modules.action_selector.action_selector import _actor_input
from run_utils.mlagents_trans import (
    actions_for_decision_rows,
    align_decision_step,
    merge_next_steps,
    set_action,
)


SUPPORTED_ALGORITHMS = ("irf", "qmix", "coma", "poca", "cds")
PROJECT_DIR = Path(__file__).resolve().parent


def parse_test_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate one frozen MARL checkpoint against fixed RBA.",
    )
    parser.add_argument("--algorithm", required=True, choices=SUPPORTED_ALGORITHMS)
    parser.add_argument("--env", required=True, help="EnvInfo key, e.g. i3a2l1")
    parser.add_argument(
        "--model-path",
        required=True,
        help="Checkpoint directory containing the file named 'ckpt'.",
    )
    parser.add_argument(
        "--env-path",
        default=None,
        help="Optional explicit MARLvsRBA executable path.",
    )
    parser.add_argument(
        "--seeds",
        default="1001,1002,1003,1004,1005",
        help="Comma-separated independent evaluation seeds.",
    )
    parser.add_argument("--episodes-per-seed", type=int, default=200)
    parser.add_argument("--irf-reward-trace", action="store_true", help="Write selected IRF critic rewards per agent and step.")
    parser.add_argument("--worker-id", type=int, default=20)
    parser.add_argument("--time-scale", type=float, default=20.0)
    parser.add_argument(
        "--training-episode",
        type=int,
        default=None,
        help="Optional training episode associated with this checkpoint.",
    )
    parser.add_argument(
        "--training-step",
        type=int,
        default=None,
        help="Optional environment timestep associated with this checkpoint.",
    )
    parser.add_argument("--graphics", action="store_true")
    parser.add_argument(
        "--policy-mode",
        choices=("native", "greedy"),
        default="native",
        help=(
            "native preserves main.py evaluation semantics; greedy uses "
            "masked argmax for every algorithm."
        ),
    )
    parser.add_argument(
        "--max-steps-per-episode",
        type=int,
        default=0,
        help="Harness safety cap; 0 uses only the Unity environment limit.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Defaults to evaluation_results/rba/<env>/<algorithm>/<timestamp>.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Reuse a compatible output directory and skip seeds that already "
            "have all requested episodes."
        ),
    )
    return parser.parse_args()


def parse_seeds(raw: str) -> list[int]:
    seeds = [int(value.strip()) for value in raw.split(",") if value.strip()]
    if not seeds:
        raise ValueError("At least one evaluation seed is required.")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"Evaluation seeds must be unique: {seeds}")
    return seeds


def load_evaluation_config(
    algorithm: str,
    env_name: str,
    model_path: Path,
) -> tuple[list[Box], Box, dict[str, Any]]:
    """Build a MARL-vs-RBA config without mutating RLsetting.yaml."""
    with (PROJECT_DIR / "RLsetting.yaml").open("r", encoding="utf-8") as stream:
        config = yaml.load(stream, Loader=yaml.FullLoader)
    with (PROJECT_DIR / "UnityEnv/EnvInfo.yaml").open(
        "r", encoding="utf-8"
    ) as stream:
        unity_config = yaml.load(stream, Loader=yaml.FullLoader)

    config["LearningControl"].update(
        {
            "env": env_name,
            "training": False,
            "run_step": 1,
            "test_step": 0,
        }
    )
    config["Framework"] = ["marl", "rba"]
    config["Algorithm"] = [algorithm, algorithm]
    config["train_mode"] = [False, False]
    config["load_model"] = [True, False]
    config["load_path"] = [str(model_path), ""]

    team0, team1, control, merged = config_env_merge(config, unity_config)
    return [Box(team0), Box(team1)], Box(control), merged


def validate_inputs(
    model_path: Path,
    executable: Path,
    episodes_per_seed: int,
    time_scale: float,
    max_steps_per_episode: int,
) -> None:
    checkpoint = model_path / "ckpt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    if not executable.is_file():
        raise FileNotFoundError(f"Unity executable not found: {executable}")
    if episodes_per_seed <= 0:
        raise ValueError("--episodes-per-seed must be positive.")
    if time_scale <= 0:
        raise ValueError("--time-scale must be positive.")
    if max_steps_per_episode < 0:
        raise ValueError("--max-steps-per-episode cannot be negative.")


def file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def unity_build_fingerprints(executable: Path) -> dict[str, Any]:
    """Identify both the Unity launcher and the project-specific game code."""
    data_dir = executable.with_name(f"{executable.stem}_Data")
    candidates = {
        "executable": executable,
        "assembly_csharp": data_dir / "Managed" / "Assembly-CSharp.dll",
        "globalgamemanagers": data_dir / "globalgamemanagers",
    }
    result: dict[str, Any] = {}
    for label, path in candidates.items():
        result[label] = {
            "path": str(path),
            "sha256": file_sha256(path) if path.is_file() else None,
        }
    return result


def set_actor_evaluation_mode(agent: dict[str, Any]) -> None:
    actor = agent["actor"]
    if isinstance(actor, list):
        for model in actor:
            model.eval()
    else:
        actor.eval()


def _masked_argmax(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    masked = values.masked_fill(mask <= 0, -1e9)
    actions = masked.argmax(dim=-1)
    no_action_available = mask.sum(dim=-1) <= 0
    actions[no_action_available] = 0
    return actions


def deterministic_actions(agent: dict[str, Any], args: Box) -> np.ndarray:
    """Greedy masked action selection for every supported learner."""
    mask = torch.as_tensor(
        agent["memory"]["ActionMask"],
        dtype=torch.float32,
        device=args.device,
    )

    # Older IRF-full revisions constructed one actor per POCA agent.  The
    # revision codebase uses the same shared recurrent actor for POCA as for
    # the other homogeneous-agent learners, so keep the legacy path only when
    # a list of actors is actually present.
    if agent["algorithm"] == "poca" and isinstance(agent["actor"], list):
        obs = torch.as_tensor(
            agent["memory"]["obs"],
            dtype=torch.float32,
            device=args.device,
        )
        actions: list[int] = []
        for index, actor in enumerate(agent["actor"]):
            actor_input = obs[index : index + 1].unsqueeze(0)
            policy, hidden = actor.inference_forward(
                actor_input, agent["hidden_state"][index]
            )
            agent["hidden_state"][index] = hidden
            action = _masked_argmax(
                policy.squeeze(0), mask[index : index + 1]
            )
            actions.append(int(action.item()))
        agent["last_action"] = actions
        return np.asarray(actions, dtype=np.int32).reshape(-1, 1)

    actor_input = _actor_input(agent, args)
    if agent["algorithm"] == "qmix":
        values, agent["hidden_state"] = agent["actor"].inference_forward(
            actor_input, agent["hidden_state"], softmax=False
        )
    else:
        values, agent["hidden_state"] = agent["actor"].inference_forward(
            actor_input, agent["hidden_state"]
        )
    actions = _masked_argmax(values.squeeze(0), mask)
    action_array = (
        actions.detach().cpu().numpy().astype(np.int32).reshape(-1, 1)
    )
    agent["last_action"] = action_array.reshape(-1).tolist()
    return action_array


def evaluation_actions(
    agent: dict[str, Any], args: Box, policy_mode: str
) -> np.ndarray:
    if policy_mode == "native":
        return action_selector_registry[agent["algorithm"]](
            agent, args, False
        )
    return deterministic_actions(agent, args)


def evaluation_step(
    env: UnityEnvironment,
    info: list[Any],
    policy_mode: str,
    reward_trace: Any = None,
    episode: int = 0,
    episode_step: int = 0,
) -> tuple[dict[str, Any], Any]:
    """Run one inference-only environment transition."""
    agent = info[-1]
    args = info[1]
    decision, _ = env.get_steps(agent["behavior"])

    if len(decision.agent_id):
        state, obs, action_mask, active = align_decision_step(
            decision, args, agent
        )
        agent["memory"]["state"] = state
        agent["memory"]["obs"] = obs
        agent["memory"]["ActionMask"] = action_mask
        agent["memory"]["activeSelf"] = active
        fixed_actions = evaluation_actions(agent, args, policy_mode)
        if reward_trace is not None:
            reward_trace.record(episode, episode_step, state, obs, fixed_actions)
        agent["memory"]["actions"] = fixed_actions
        decision_actions = actions_for_decision_rows(
            fixed_actions, decision, agent
        )
        set_action(decision_actions, env, agent["behavior"])

    env.step()
    next_decision, terminal = env.get_steps(agent["behavior"])
    transition = merge_next_steps(next_decision, terminal, args, agent)
    return transition, terminal


def terminal_outcome(terminal: Any, args: Box) -> int | None:
    if len(terminal.agent_id) == 0:
        return None
    return int(terminal.obs[args.VEC_IDX][0, -2])


def classify_outcome(value: int | None) -> str:
    if value == 1:
        return "win"
    if value == -1:
        return "loss"
    return "draw"


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    proportion = successes / total
    denominator = 1.0 + z * z / total
    centre = (proportion + z * z / (2.0 * total)) / denominator
    margin = (
        z
        * math.sqrt(
            proportion * (1.0 - proportion) / total
            + z * z / (4.0 * total * total)
        )
        / denominator
    )
    return centre - margin, centre + margin


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    wins = sum(row["outcome"] == "win" for row in rows)
    losses = sum(row["outcome"] == "loss" for row in rows)
    draws = sum(row["outcome"] == "draw" for row in rows)
    total = len(rows)
    lower, upper = wilson_interval(wins, total)
    lengths = [row["episode_steps"] for row in rows]
    returns = [row["episode_return"] for row in rows]
    return {
        "episodes": total,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "win_rate": wins / total if total else 0.0,
        "win_rate_wilson_95": [lower, upper],
        "non_draw_win_rate": wins / (wins + losses) if wins + losses else 0.0,
        "mean_episode_steps": float(np.mean(lengths)) if lengths else 0.0,
        "std_episode_steps": float(np.std(lengths, ddof=1)) if len(lengths) > 1 else 0.0,
        "mean_episode_return": float(np.mean(returns)) if returns else 0.0,
        "std_episode_return": float(np.std(returns, ddof=1)) if len(returns) > 1 else 0.0,
        "forced_resets": sum(bool(row["forced_reset"]) for row in rows),
    }


def write_episode_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "seed",
        "episode",
        "outcome",
        "episode_steps",
        "episode_return",
        "forced_reset",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_episode_csv(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", newline="", encoding="utf-8") as stream:
        for raw in csv.DictReader(stream):
            rows.append(
                {
                    "seed": int(raw["seed"]),
                    "episode": int(raw["episode"]),
                    "outcome": raw["outcome"],
                    "episode_steps": int(raw["episode_steps"]),
                    "episode_return": float(raw["episode_return"]),
                    "forced_reset": raw["forced_reset"].lower() == "true",
                }
            )
    return rows


def completed_seed_rows(
    output_dir: Path,
    seed: int,
    episodes_per_seed: int,
) -> list[dict[str, Any]]:
    rows = read_episode_csv(output_dir / f"episodes_seed_{seed}.csv")
    expected_episodes = list(range(1, episodes_per_seed + 1))
    if (
        len(rows) == episodes_per_seed
        and all(row["seed"] == seed for row in rows)
        and [row["episode"] for row in rows] == expected_episodes
    ):
        return rows
    return []


def evaluate_seed(
    cli: argparse.Namespace,
    seed: int,
    worker_id: int,
    configlist: list[Box],
    executable: Path,
    output_dir: Path,
) -> list[dict[str, Any]]:
    set_random_seed(seed)
    channel = EngineConfigurationChannel()
    env: UnityEnvironment | None = None
    reward_trace = None
    rows: list[dict[str, Any]] = []

    try:
        env = UnityEnvironment(
            file_name=str(executable),
            side_channels=[channel],
            worker_id=worker_id,
            seed=seed,
            no_graphics=not cli.graphics,
        )
        env.reset()
        channel.set_configuration_parameters(
            time_scale=cli.time_scale,
            quality_level=1,
        )
        team_info = teaminfo.teamInfo(env, configlist)
        if list(team_info.keys()) != [0]:
            raise RuntimeError(
                f"Expected one learned team against RBA, got {list(team_info.keys())}"
            )
        info = team_info[0]
        EnvManager.InitialSetting(
            0,
            info,
            env,
            str(output_dir),
            str(configlist[0].load_path),
        )
        set_actor_evaluation_mode(info[-1])
        if cli.irf_reward_trace:
            from irf_reward_trace import IRFRewardTrace
            reward_trace = IRFRewardTrace(
                output_dir / f"irf_reward_seed_{seed}.csv",
                info[-1]["agent"].critic,
                info[1].device,
                float(info[1]._lambda),
            )

        episode = 0
        episode_steps = 0
        episode_return = 0.0
        last_outcome: int | None = None

        while episode < cli.episodes_per_seed:
            transition, terminal = evaluation_step(
                env, info, cli.policy_mode, reward_trace, episode + 1, episode_steps + 1
            )
            episode_steps += 1
            episode_return += float(transition["reward"])
            observed_outcome = terminal_outcome(terminal, info[1])
            if observed_outcome is not None:
                last_outcome = observed_outcome

            forced_reset = False
            done = bool(transition["episode_done"])
            if (
                cli.max_steps_per_episode > 0
                and episode_steps >= cli.max_steps_per_episode
                and not done
            ):
                forced_reset = True
                done = True
                env.reset()

            if not done:
                continue

            episode += 1
            row = {
                "seed": seed,
                "episode": episode,
                "outcome": classify_outcome(last_outcome),
                "episode_steps": episode_steps,
                "episode_return": episode_return,
                "forced_reset": forced_reset,
            }
            rows.append(row)
            # Preserve completed episodes even if a later episode/process fails.
            write_episode_csv(output_dir / f"episodes_seed_{seed}.csv", rows)
            print(
                f"seed={seed} episode={episode}/{cli.episodes_per_seed} "
                f"outcome={row['outcome']} steps={episode_steps}"
            )

            EnvManager.memoryClear(team_info)
            if reward_trace is not None:
                reward_trace.end_episode()
            info[-1]["memory"].clear()
            episode_steps = 0
            episode_return = 0.0
            last_outcome = None

        return rows
    finally:
        if reward_trace is not None:
            reward_trace.close()
        if env is not None:
            env.close()


def evaluate_seed_with_worker_retry(
    cli: argparse.Namespace,
    seed: int,
    base_worker_id: int,
    configlist: list[Box],
    executable: Path,
    output_dir: Path,
    retry_count: int = 5,
    retry_delay_seconds: float = 2.0,
) -> tuple[list[dict[str, Any]], int]:
    for attempt in range(retry_count + 1):
        try:
            rows = evaluate_seed(
                cli,
                seed,
                base_worker_id,
                configlist,
                executable,
                output_dir,
            )
            return rows, base_worker_id
        except UnityWorkerInUseException:
            if attempt >= retry_count:
                raise
            print(
                f"worker_id={base_worker_id} is still in use; waiting "
                f"{retry_delay_seconds:g}s before retry "
                f"({attempt + 1}/{retry_count}).",
                flush=True,
            )
            time.sleep(retry_delay_seconds)
    raise AssertionError("Unreachable worker retry state.")


def validate_resume_manifest(
    existing: dict[str, Any],
    current: dict[str, Any],
) -> None:
    keys = (
        "algorithm",
        "environment",
        "checkpoint_sha256",
        "seeds",
        "episodes_per_seed",
        "time_scale",
        "max_steps_per_episode",
        "policy_selection",
    )
    differences = [
        key for key in keys if existing.get(key) != current.get(key)
    ]
    if differences:
        raise ValueError(
            "Cannot resume an evaluation with changed settings: "
            + ", ".join(differences)
        )


def main() -> int:
    cli = parse_test_args()
    if cli.irf_reward_trace and cli.algorithm != "irf":
        raise ValueError("--irf-reward-trace requires --algorithm irf")
    launch_dir = Path.cwd()
    seeds = parse_seeds(cli.seeds)
    model_path_input = Path(cli.model_path).expanduser()
    model_path = (
        model_path_input
        if model_path_input.is_absolute()
        else launch_dir / model_path_input
    ).resolve()

    # The legacy config merger opens Config/*.yaml relative to the process.
    # Pinning the working directory here preserves that behavior while still
    # accepting user paths relative to the directory where this was launched.
    os.chdir(PROJECT_DIR)

    configlist, _, merged_config = load_evaluation_config(
        cli.algorithm, cli.env, model_path
    )
    default_executable, _, _ = GameSetting(configlist, cli.env)
    if cli.env_path:
        executable_input = Path(cli.env_path).expanduser()
        executable = (
            executable_input
            if executable_input.is_absolute()
            else launch_dir / executable_input
        ).resolve()
    else:
        executable = (PROJECT_DIR / default_executable).resolve()
    validate_inputs(
        model_path,
        executable,
        cli.episodes_per_seed,
        cli.time_scale,
        cli.max_steps_per_episode,
    )

    timestamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    if cli.output_dir:
        output_input = Path(cli.output_dir).expanduser()
        output_dir = (
            output_input
            if output_input.is_absolute()
            else launch_dir / output_input
        ).resolve()
    else:
        output_dir = (
            PROJECT_DIR
            / "evaluation_results"
            / "rba"
            / cli.env
            / cli.algorithm
            / timestamp
        )
    manifest = {
        "procedure": "fixed_rule_based_opponent_evaluation",
        "algorithm": cli.algorithm,
        "environment": cli.env,
        "model_path": str(model_path),
        "checkpoint_sha256": file_sha256(model_path / "ckpt"),
        "unity_executable": str(executable),
        "unity_build_fingerprints": unity_build_fingerprints(executable),
        "evaluation_script_sha256": file_sha256(Path(__file__).resolve()),
        "seeds": seeds,
        "episodes_per_seed": cli.episodes_per_seed,
        "training_episode": cli.training_episode,
        "training_step": cli.training_step,
        "worker_id_base": cli.worker_id,
        "time_scale": cli.time_scale,
        "graphics": cli.graphics,
        "max_steps_per_episode": cli.max_steps_per_episode,
        "policy_selection": cli.policy_mode,
        "irf_reward_trace": cli.irf_reward_trace,
        "action_mask_enforced": True,
        "training_enabled": False,
        "config": merged_config,
    }
    manifest_path = output_dir / "manifest.json"
    if output_dir.exists():
        if not cli.resume:
            raise FileExistsError(
                f"Output directory already exists: {output_dir}. "
                "Use --resume only for the same evaluation."
            )
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Resume manifest not found: {manifest_path}"
            )
        with manifest_path.open("r", encoding="utf-8") as stream:
            existing_manifest = json.load(stream)
        validate_resume_manifest(existing_manifest, manifest)
        manifest["resumed"] = True
    else:
        output_dir.mkdir(parents=True, exist_ok=False)

    with manifest_path.open("w", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False, default=str)

    all_rows: list[dict[str, Any]] = []
    per_seed: dict[str, Any] = {}
    worker_ids_by_seed: dict[str, int | None] = {}
    for seed in seeds:
        seed_rows = completed_seed_rows(
            output_dir, seed, cli.episodes_per_seed
        )
        if seed_rows:
            print(
                f"seed={seed}: {cli.episodes_per_seed} completed episodes "
                "found; skipping.",
                flush=True,
            )
            worker_id = None
        else:
            seed_rows, worker_id = evaluate_seed_with_worker_retry(
                cli,
                seed,
                cli.worker_id,
                configlist,
                executable,
                output_dir,
            )
        all_rows.extend(seed_rows)
        per_seed[str(seed)] = summarize(seed_rows)
        worker_ids_by_seed[str(seed)] = worker_id
        write_episode_csv(output_dir / "episodes.csv", all_rows)
        manifest["worker_ids_by_seed"] = worker_ids_by_seed
        with manifest_path.open("w", encoding="utf-8") as stream:
            json.dump(
                manifest,
                stream,
                indent=2,
                ensure_ascii=False,
                default=str,
            )

    seed_win_rates = [summary["win_rate"] for summary in per_seed.values()]
    summary = {
        "pooled": summarize(all_rows),
        "per_seed": per_seed,
        "seed_level_win_rate_mean": float(np.mean(seed_win_rates)),
        "seed_level_win_rate_std": (
            float(np.std(seed_win_rates, ddof=1)) if len(seed_win_rates) > 1 else 0.0
        ),
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Evaluation artifacts: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
