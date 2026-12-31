"""Record the selected IRF critic reward during evaluation only."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch


class IRFRewardTrace:
    def __init__(self, path: Path, critic: torch.nn.Module, device: torch.device, reward_weight: float):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = path.open("w", newline="", encoding="utf-8")
        self.writer = csv.writer(self.stream)
        self.writer.writerow(("episode", "step", "agent", "action", "r_in", "lambda_r_in"))
        self.critic = critic.eval()
        self.device = device
        self.reward_weight = reward_weight
        self.previous = None

    def record(self, episode: int, step: int, state: np.ndarray, obs: np.ndarray, actions: np.ndarray) -> None:
        current = (np.asarray(state), np.asarray(obs), np.asarray(actions, dtype=np.int64).reshape(-1, 1))
        # The critic builds its previous joint-action input from the preceding
        # time position. A two-step window preserves that input at inference.
        window = (current,) if self.previous is None else (self.previous, current)
        states, observations, chosen = (
            torch.as_tensor(np.stack([item[index] for item in window]), device=self.device)
            for index in range(3)
        )
        states = states.float()
        observations = observations.float()
        chosen = chosen.long()
        with torch.no_grad():
            _, _, all_actions = self.critic(states, observations, chosen)
            selected = all_actions[-1].gather(1, chosen[-1]).squeeze(1).cpu().tolist()
        for agent, (action, value) in enumerate(zip(current[2].reshape(-1), selected)):
            self.writer.writerow((episode, step, agent, int(action), value, self.reward_weight * value))
        self.previous = current

    def end_episode(self) -> None:
        self.previous = None
        self.stream.flush()

    def close(self) -> None:
        self.stream.close()
