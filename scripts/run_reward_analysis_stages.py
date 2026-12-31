"""Run 20/60/100/200/final checkpoint reward analysis for one policy seed."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
STAGES = ("episode_000020", "episode_000060", "episode_000100", "episode_000200", "final_step_001000000")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", required=True, choices=("3v3", "6v6", "9v9"))
    parser.add_argument("--policy-seed", type=int, required=True)
    parser.add_argument("--archive-dir", type=Path, required=True,
                        help="Training run directory containing evaluation_checkpoints")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--worker-id", type=int, default=7200)
    parser.add_argument("--stages", nargs="+", default=STAGES,
                        help="Checkpoint directory names under evaluation_checkpoints")
    args = parser.parse_args()
    archive = args.archive_dir.expanduser().resolve()
    output = (args.output_dir or ROOT / "src" / "results" / "reward_analysis" /
              f"{args.env}_irf_seed{args.policy_seed}_2eps_5seeds").resolve()
    output.mkdir(parents=True, exist_ok=True)
    combined: list[dict[str, str]] = []
    for stage in args.stages:
        model = archive / "evaluation_checkpoints" / stage
        if not (model / "ckpt").is_file():
            raise FileNotFoundError(model / "ckpt")
        stage_output = output / stage
        summary = stage_output / "episode_summary.csv"
        if not summary.is_file():
            command = [sys.executable, str(ROOT / "scripts" / "run_reward_analysis.py"),
                       "--env", args.env, "--policy-seed", str(args.policy_seed),
                       "--model-path", str(model), "--output-dir", str(stage_output),
                       "--worker-id", str(args.worker_id)]
            print(f"START {stage}", flush=True)
            subprocess.run(command, check=True)
        with summary.open(newline="", encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != 10:
            raise RuntimeError(f"Expected 10 completed episodes in {summary}; found {len(rows)}")
        combined.extend({"checkpoint": stage, **row} for row in rows)
        print(f"DONE {stage}: 10 episodes", flush=True)
    destination = output / "all_checkpoints_episode_summary.csv"
    with destination.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(combined[0]))
        writer.writeheader()
        writer.writerows(combined)
    print(f"Wrote {len(combined)} episodes: {destination}", flush=True)


if __name__ == "__main__":
    main()
