"""Consume queued rule-based checkpoint evaluations with bounded parallelism."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Continuously evaluate queued frozen checkpoints against RBA."
    )
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--path-contains", default=None)
    parser.add_argument(
        "--recover-stale", action="store_true",
        help="Requeue interrupted running jobs after confirming no other worker owns them.",
    )
    parser.add_argument("--max-parallel", type=int, default=1)
    parser.add_argument("--worker-slot-offset", type=int, default=0)
    parser.add_argument("--poll-seconds", type=float, default=2.0)
    parser.add_argument(
        "--completion-file",
        default=None,
        help="Exit after this file exists and all matching jobs finish.",
    )
    parser.add_argument(
        "--exit-when-idle-seconds",
        type=float,
        default=0.0,
        help="0 keeps the worker alive until interrupted.",
    )
    return parser.parse_args()


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False)
    os.replace(temporary, path)


def discover_pending(root: Path, path_contains: str | None) -> list[Path]:
    jobs = []
    for path in root.rglob("*.pending.json"):
        if path.name.endswith(".json.tmp"):
            continue
        if path_contains and path_contains not in str(path):
            continue
        jobs.append(path)
    return sorted(jobs, key=lambda item: item.stat().st_mtime)


def recover_stale_jobs(root: Path, path_contains: str | None) -> None:
    """Recover jobs left in running state when no evaluator worker exists."""
    for running in root.rglob("*.running.json"):
        if path_contains and path_contains not in str(running):
            continue
        pending = running.with_name(
            running.name.removesuffix(".running.json") + ".pending.json"
        )
        if pending.exists():
            continue
        os.replace(running, pending)
        print(f"Recovered interrupted job: {pending}", flush=True)


def claim_job(path: Path) -> tuple[Path, dict[str, Any]] | None:
    running = path.with_name(
        path.name.removesuffix(".pending.json") + ".running.json"
    )
    try:
        os.replace(path, running)
    except FileNotFoundError:
        return None
    with running.open("r", encoding="utf-8") as stream:
        payload = json.load(stream)
    payload["state"] = "running"
    payload["started_at"] = utc_now()
    payload["attempt"] = int(payload.get("attempt", 0)) + 1
    atomic_write_json(running, payload)
    return running, payload


def launch_job(running: Path, payload: dict[str, Any], slot: int, worker_slot_offset: int = 0) -> dict[str, Any]:
    log_path = running.with_name(
        running.name.removesuffix(".running.json") + ".evaluation.log"
    )
    environment = os.environ.copy()
    if not payload.get("use_gpu", True):
        environment["CUDA_VISIBLE_DEVICES"] = ""
    log_stream = log_path.open("a", encoding="utf-8", buffering=1)
    command = [str(item) for item in payload["command"]]
    worker_arg = command.index("--worker-id") + 1
    command[worker_arg] = str(int(command[worker_arg]) + (slot + worker_slot_offset) * 1000)
    log_stream.write(
        f"\n[{utc_now()}] attempt={payload['attempt']} command="
        + " ".join(command) + "\n"
    )
    try:
        process = subprocess.Popen(
            command,
            cwd=payload["cwd"],
            env=environment,
            stdout=log_stream,
            stderr=subprocess.STDOUT,
        )
    except Exception:
        log_stream.close()
        pending = running.with_name(
            running.name.removesuffix(".running.json") + ".pending.json"
        )
        os.replace(running, pending)
        raise
    print(
        f"START pid={process.pid} env={payload['environment']} "
        f"alg={payload['algorithm']} episode={payload['training_episode']}",
        flush=True,
    )
    return {
        "process": process,
        "running": running,
        "payload": payload,
        "log_stream": log_stream,
        "slot": slot,
    }


def retry_or_finish(active: dict[str, Any], exit_code: int) -> None:
    running: Path = active["running"]
    payload: dict[str, Any] = active["payload"]
    active["log_stream"].close()
    payload["last_exit_code"] = exit_code
    payload["last_finished_at"] = utc_now()
    max_attempts = int(payload.get("max_retries", 0)) + 1
    stem = running.name.removesuffix(".running.json")

    if exit_code != 0 and int(payload["attempt"]) < max_attempts:
        payload["state"] = "pending"
        pending = running.with_name(stem + ".pending.json")
        atomic_write_json(running, payload)
        os.replace(running, pending)
        print(
            f"RETRY env={payload['environment']} alg={payload['algorithm']} "
            f"episode={payload['training_episode']} "
            f"attempt={payload['attempt']}/{max_attempts}",
            flush=True,
        )
        return

    payload["state"] = "done" if exit_code == 0 else "failed"
    payload["finished_at"] = utc_now()
    destination = running.with_name(
        stem + (".done.json" if exit_code == 0 else ".failed.json")
    )
    atomic_write_json(running, payload)
    os.replace(running, destination)
    print(
        f"{payload['state'].upper()} env={payload['environment']} "
        f"alg={payload['algorithm']} episode={payload['training_episode']} "
        f"exit={exit_code}",
        flush=True,
    )


def main() -> int:
    args = parse_args()
    root = Path(args.results_root).expanduser().resolve()
    completion_file = (
        Path(args.completion_file).expanduser().resolve()
        if args.completion_file
        else None
    )
    if not root.is_dir():
        raise FileNotFoundError(f"Results root not found: {root}")
    if args.max_parallel <= 0:
        raise ValueError("--max-parallel must be positive.")
    if args.worker_slot_offset < 0:
        raise ValueError("--worker-slot-offset must be non-negative.")
    if args.poll_seconds <= 0:
        raise ValueError("--poll-seconds must be positive.")

    if args.recover_stale:
        recover_stale_jobs(root, args.path_contains)
    active: list[dict[str, Any]] = []
    last_activity = time.monotonic()
    print(
        f"Watching {root} with max_parallel={args.max_parallel} "
        f"filter={args.path_contains!r}",
        flush=True,
    )

    try:
        while True:
            for item in list(active):
                exit_code = item["process"].poll()
                if exit_code is None:
                    continue
                active.remove(item)
                retry_or_finish(item, exit_code)
                last_activity = time.monotonic()

            available = args.max_parallel - len(active)
            if available > 0:
                for pending in discover_pending(root, args.path_contains)[:available]:
                    claimed = claim_job(pending)
                    if claimed is None:
                        continue
                    running, payload = claimed
                    occupied = {item["slot"] for item in active}
                    slot = next(index for index in range(args.max_parallel) if index not in occupied)
                    active.append(launch_job(running, payload, slot, args.worker_slot_offset))
                    last_activity = time.monotonic()

            if (
                completion_file is not None
                and completion_file.is_file()
                and not active
                and not discover_pending(root, args.path_contains)
            ):
                print("Training complete and evaluation queue empty.", flush=True)
                return 0
            if (
                args.exit_when_idle_seconds > 0
                and not active
                and not discover_pending(root, args.path_contains)
                and time.monotonic() - last_activity >= args.exit_when_idle_seconds
            ):
                print("Idle timeout reached; evaluator exiting.", flush=True)
                return 0
            time.sleep(args.poll_seconds)
    except KeyboardInterrupt:
        print("Evaluator interrupted; active child processes are left running.", flush=True)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
