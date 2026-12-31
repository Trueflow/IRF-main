"""Schedule immutable training checkpoints for rule-based evaluation."""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any


def validate_schedule_config(
    config: Any,
    save_interval: int,
    training_worker_id: int,
) -> None:
    if not config.enabled:
        return
    if config.after_episode <= 0:
        raise ValueError(
            "rule_based_test.after_episode must be positive when enabled."
        )
    if save_interval <= 0:
        raise ValueError("save_interval must be positive.")
    if config.after_episode % save_interval != 0:
        raise ValueError(
            "rule_based_test.after_episode must be divisible by save_interval "
            f"({save_interval})."
        )
    if config.every_episodes <= 0:
        raise ValueError(
            "rule_based_test.every_episodes must be positive."
        )
    if config.every_episodes % save_interval != 0:
        raise ValueError(
            "rule_based_test.every_episodes must be divisible by "
            f"save_interval ({save_interval})."
        )
    if config.episodes_per_seed <= 0:
        raise ValueError(
            "rule_based_test.episodes_per_seed must be positive."
        )
    if not config.seeds:
        raise ValueError("rule_based_test.seeds cannot be empty.")
    if len(set(config.seeds)) != len(config.seeds):
        raise ValueError("rule_based_test.seeds must be unique.")
    if config.policy_mode not in ("native", "greedy"):
        raise ValueError(
            "rule_based_test.policy_mode must be 'native' or 'greedy'."
        )
    if config.time_scale <= 0:
        raise ValueError("rule_based_test.time_scale must be positive.")
    if config.max_steps_per_episode < 0:
        raise ValueError(
            "rule_based_test.max_steps_per_episode cannot be negative."
        )
    if config.max_retries < 0:
        raise ValueError("rule_based_test.max_retries cannot be negative.")
    if config.execution_mode not in ("blocking", "queue"):
        raise ValueError(
            "rule_based_test.execution_mode must be 'blocking' or 'queue'."
        )
    if config.worker_id is not None:
        if config.worker_id < 0:
            raise ValueError("rule_based_test.worker_id cannot be negative.")
        if config.worker_id == training_worker_id:
            raise ValueError(
                "Training and RBA evaluation must use different worker IDs."
            )


def snapshot_checkpoint(
    checkpoint: str | Path,
    training_episode: int,
    name: str | None = None,
) -> Path:
    """Copy the just-written mutable ckpt into a unique immutable directory."""
    source = Path(checkpoint).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Saved checkpoint not found: {source}")

    snapshot_dir = (
        source.parent
        / "evaluation_checkpoints"
        / (name or f"episode_{training_episode:06d}")
    )
    snapshot_dir.mkdir(parents=True, exist_ok=False)
    temporary = snapshot_dir / "ckpt.copying"
    destination = snapshot_dir / "ckpt"
    try:
        shutil.copy2(source, temporary)
        os.replace(temporary, destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return snapshot_dir


def run_scheduled_rba_test(
    config: Any,
    env_name: str,
    training_worker_id: int,
    save_event: dict[str, Any],
    final: bool = False,
) -> Path | None:
    """Queue or run a frozen checkpoint evaluation."""
    if not config.enabled or save_event["team"] != 0:
        return None
    episode = save_event["episode"]
    if not final and episode < config.after_episode:
        return None
    if not final and (episode - config.after_episode) % config.every_episodes != 0:
        return None

    learner_dir = Path(save_event["checkpoint"]).expanduser().resolve().parent
    job_stem = f"final_step_{save_event['training_step']:09d}" if final else f"episode_{episode:06d}"
    queue_dir = learner_dir / "rba_evaluation_queue"
    if config.execution_mode == "queue":
        existing = [queue_dir / f"{job_stem}.{state}.json"
                    for state in ("pending", "running", "done")]
        if any(path.is_file() for path in existing):
            return learner_dir / "rba_evaluations" / job_stem

    snapshot_dir = snapshot_checkpoint(save_event["checkpoint"], episode, job_stem)
    output_dir = (
        learner_dir
        / "rba_evaluations"
        / job_stem
    )
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    source_dir = Path(__file__).resolve().parents[1]
    evaluator = source_dir / "rule_based_test.py"
    worker_id = (
        config.worker_id
        if config.worker_id is not None
        else training_worker_id + 100
    )
    command = [
        sys.executable,
        str(evaluator),
        "--algorithm",
        str(save_event["algorithm"]).lower(),
        "--env",
        env_name,
        "--model-path",
        str(snapshot_dir),
        "--seeds",
        ",".join(str(seed) for seed in config.seeds),
        "--episodes-per-seed",
        str(config.episodes_per_seed),
        "--worker-id",
        str(worker_id),
        "--time-scale",
        str(config.time_scale),
        "--policy-mode",
        config.policy_mode,
        "--max-steps-per-episode",
        str(config.max_steps_per_episode),
        "--output-dir",
        str(output_dir),
        "--training-episode",
        str(save_event["episode"]),
        "--training-step",
        str(save_event["training_step"]),
        "--resume",
    ]
    if config.graphics:
        command.append("--graphics")
    if save_event.get("env_executable"):
        command.extend(("--env-path", str(save_event["env_executable"])))

    child_environment = os.environ.copy()
    if not config.use_gpu:
        child_environment["CUDA_VISIBLE_DEVICES"] = ""

    if config.execution_mode == "queue":
        queue_dir.mkdir(parents=True, exist_ok=True)
        completed_job = queue_dir / f"{job_stem}.done.json"
        pending_job = queue_dir / f"{job_stem}.pending.json"
        running_job = queue_dir / f"{job_stem}.running.json"
        if completed_job.is_file():
            print(
                f"[Scheduled RBA] Evaluation already complete: {completed_job}",
                flush=True,
            )
            return output_dir
        if pending_job.is_file() or running_job.is_file():
            print(
                f"[Scheduled RBA] Evaluation already queued: {job_stem}",
                flush=True,
            )
            return output_dir

        payload = {
            "schema_version": 1,
            "state": "pending",
            "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "training_episode": save_event["episode"],
            "training_step": save_event["training_step"],
            "final": final,
            "training_seed": save_event.get("training_seed"),
            "train_opponent": save_event.get("train_opponent"),
            "algorithm": str(save_event["algorithm"]).lower(),
            "environment": env_name,
            "checkpoint": str(snapshot_dir),
            "output_dir": str(output_dir),
            "command": command,
            "cwd": str(source_dir),
            "use_gpu": bool(config.use_gpu),
            "max_retries": int(config.max_retries),
        }
        temporary_job = queue_dir / f"{job_stem}.pending.json.tmp"
        with temporary_job.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, ensure_ascii=False)
        os.replace(temporary_job, pending_job)
        print(
            "\n[Scheduled RBA] Frozen checkpoint queued for asynchronous "
            f"evaluation: {pending_job}\n",
            flush=True,
        )
        return output_dir

    print(
        "\n[Scheduled RBA] Training paused after checkpoint "
        f"save #{save_event['save_index']} (episode {save_event['episode']}).",
        flush=True,
    )
    print(
        f"[Scheduled RBA] Frozen checkpoint: {snapshot_dir}",
        flush=True,
    )
    for attempt in range(config.max_retries + 1):
        try:
            subprocess.run(
                command,
                cwd=source_dir,
                env=child_environment,
                check=True,
            )
            break
        except subprocess.CalledProcessError:
            if attempt >= config.max_retries:
                raise
            print(
                "[Scheduled RBA] Evaluation process failed; resuming "
                f"completed seeds and retrying "
                f"({attempt + 1}/{config.max_retries}).",
                flush=True,
            )
    print(
        "[Scheduled RBA] Evaluation complete. Resuming training.\n",
        flush=True,
    )
    return output_dir
