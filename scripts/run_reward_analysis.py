"""Measure Unity reward events and IRF critic output for one checkpoint.

Example:
  python scripts/run_reward_analysis.py --env 3v3 --model-path PATH_TO_CHECKPOINT
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
from pathlib import Path
import statistics
import subprocess


ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENTS = {"3v3": ("i2a1", "3v3_rba"), "6v6": ("i3a2l1", "6v6_rba"), "9v9": ("i3a3l3", "9v9_rba")}
TERMS = ("shoot", "kill", "tactical", "hp_loss", "death", "noise", "terminal", "step_total")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", required=True, choices=tuple(ENVIRONMENTS))
    parser.add_argument("--model-path", required=True, type=Path, help="Directory containing ckpt")
    parser.add_argument("--policy-seed", type=int, help="Training seed, for output labeling")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--worker-id", type=int, default=7200)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    model = args.model_path.expanduser().resolve()
    if not (model / "ckpt").is_file():
        parser.error(f"Checkpoint not found: {model / 'ckpt'}")
    env, build_name = ENVIRONMENTS[args.env]
    build = ROOT / "src" / "UnityEnv" / "Windows" / "reward_analysis" / build_name / "MARLvsRBA.exe"
    if not build.is_file():
        parser.error(f"Instrumented build not found: {build}")
    label = f"seed_{args.policy_seed}" if args.policy_seed is not None else model.name
    output = (args.output_dir or ROOT / "src" / "results" / "reward_analysis" / f"{args.env}_{label}_{dt.datetime.now():%Y%m%d_%H%M%S}").resolve()
    if not args.dry_run:
        output.mkdir(parents=True, exist_ok=True)
    python = ROOT / ".venv" / "Scripts" / "python.exe"
    summaries: list[dict[str, object]] = []
    for index, seed in enumerate(range(1001, 1006)):
        seed_dir = output / f"eval_seed_{seed}"
        trace_dir = seed_dir / "unity_trace"
        command = [str(python), "rule_based_test.py", "--algorithm", "irf", "--env", env,
                   "--model-path", str(model), "--env-path", str(build), "--seeds", str(seed),
                   "--episodes-per-seed", "2", "--worker-id", str(args.worker_id + index),
                   "--output-dir", str(seed_dir / "evaluation"), "--policy-mode", "native",
                   "--irf-reward-trace"]
        if args.dry_run:
            print(" ".join(command))
            continue
        trace_dir.mkdir(parents=True, exist_ok=True)
        with (seed_dir / "run.log").open("w", encoding="utf-8") as log:
            subprocess.run(command, cwd=ROOT / "src", env={**os.environ, "IRF_REWARD_LOG_DIR": str(trace_dir)},
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        reward_files = list(trace_dir.rglob("rewards.csv"))
        if len(reward_files) != 1:
            raise RuntimeError(f"Expected one rewards.csv for seed {seed}, found {len(reward_files)}")
        rewards = read_csv(reward_files[0])
        intrinsic = read_csv(seed_dir / "evaluation" / f"irf_reward_seed_{seed}.csv")
        outcomes = read_csv(seed_dir / "evaluation" / "episodes.csv")
        for outcome in outcomes:
            episode = outcome["episode"]
            steps = [row for row in rewards if row["episode"] == episode]
            if not steps or not steps[-1]["reason"].strip():
                raise RuntimeError(f"Incomplete reward trace: seed={seed} episode={episode}")
            values = [row for row in intrinsic if row["episode"] == episode]
            row: dict[str, object] = {"environment": args.env, "policy_seed": args.policy_seed or "",
                                     "evaluation_seed": seed, "episode": episode, "outcome": outcome["outcome"],
                                     "steps": len(steps), "agent_steps": len(values),
                                     "r_in_mean": statistics.mean(float(x["r_in"]) for x in values) if values else "",
                                     "lambda_r_in_mean": statistics.mean(float(x["lambda_r_in"]) for x in values) if values else ""}
            for term in TERMS:
                numbers = [float(step[term]) for step in steps]
                row[f"{term}_occurrences"] = sum(abs(value) > 1e-12 for value in numbers)
                row[f"{term}_sum"] = sum(numbers)
            summaries.append(row)
        print(f"seed={seed}: {len(outcomes)} episodes; {reward_files[0]}", flush=True)
    if summaries:
        with (output / "episode_summary.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
            writer.writeheader()
            writer.writerows(summaries)
        print(f"Wrote {len(summaries)} episode rows to {output / 'episode_summary.csv'}")


if __name__ == "__main__":
    main()
