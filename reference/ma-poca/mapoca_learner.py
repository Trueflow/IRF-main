"""MA-POCA-based learner for the project's fixed-size, group-reward environment.

The implementation follows the essential on-policy mechanics of Unity
ML-Agents MA-POCA: action-time behavior log-probabilities, lambda returns, a
counterfactual baseline, clipped PPO objectives, recurrent sequence
minibatches, multiple epochs, and entropy regularization. The Unity scenario
exposes only a shared Group Reward, so a single group return is broadcast to
the active agents instead of collecting individual/groupmate reward streams.
"""

from datetime import datetime

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from modules.Critic.POCAcritic import POCAcritic


class POCAagent:
    def __init__(self, args, actor, epsilon, save_path, load_path):
        self.args = args
        self.algorithm = "MA-POCA"
        self.num_agents = args.num_agents
        self.discount_factor = args.gamma
        self.td_lambda = args.td_lambda
        self.clip_eps = args.clip_eps
        self.grad_norm_clip = args.grad_norm_clip
        self.device = args.device
        self.save_path = save_path
        self.load_path = load_path

        self.ppo_epochs = int(getattr(args, "ppo_epochs", 3))
        self.ppo_batch_size = int(getattr(args, "ppo_batch_size", 1024))
        self.sequence_length = int(getattr(args, "ppo_sequence_length", 64))
        self.entropy_coef = float(getattr(args, "entropy_coef", 5.0e-3))
        self.value_loss_coef = float(getattr(args, "value_loss_coef", 0.5))
        self.baseline_loss_coef = float(
            getattr(args, "baseline_loss_coef", 0.25)
        )
        if self.ppo_epochs < 1 or self.ppo_batch_size < 1 or self.sequence_length < 1:
            raise ValueError("PPO epoch, batch, and sequence settings must be positive.")
        if getattr(args, "use_last_action", False):
            raise ValueError(
                "MA-POCA recurrent minibatches currently require use_last_action=False."
            )

        self.actor = actor
        self.critic = POCAcritic(args).to(self.device)
        self.memory = []
        self.writer = SummaryWriter(save_path)

    def SetOptimiser(self):
        optim_class = getattr(torch.optim, self.args.optimiser)
        self.actor_optimiser = optim_class(
            self.actor.parameters(), **self.args.optimiser_param
        )
        self.critic_optimiser = optim_class(
            self.critic.parameters(), **self.args.optimiser_param
        )

        if self.args.load_model:
            checkpoint = torch.load(
                self.load_path + "/ckpt", map_location=self.device
            )
            self.actor.load_state_dict(checkpoint["actor"])
            self.actor_optimiser.load_state_dict(checkpoint["actor_optimiser"])
            self.critic.load_state_dict(checkpoint["critic"])
            self.critic_optimiser.load_state_dict(checkpoint["critic_optimiser"])
            print(f"... Load Model from {self.load_path}/ckpt complete ...")

    def save_model(self):
        print(f"... Save Model to {self.save_path}/ckpt ...")
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "actor_optimiser": self.actor_optimiser.state_dict(),
                "critic": self.critic.state_dict(),
                "critic_optimiser": self.critic_optimiser.state_dict(),
            },
            self.save_path + "/ckpt",
        )

    def append_sample(
        self,
        states,
        obs,
        actions,
        actionmask,
        reward,
        next_states,
        next_obs,
        done,
        actives,
        next_actives,
        behavior_log_probs,
        policy_hidden,
    ):
        """Store one on-policy transition and its behavior-policy statistics."""
        self.memory.append(
            (
                states,
                obs,
                actions,
                actionmask,
                reward,
                next_states,
                next_obs,
                done,
                actives,
                next_actives,
                behavior_log_probs,
                policy_hidden,
            )
        )

    def _stack_memory(self):
        if not self.memory:
            raise RuntimeError("MA-POCA cannot train because memory is empty.")
        arrays = [
            np.stack([sample[i] for sample in self.memory], axis=0)
            for i in range(12)
        ]
        self.memory.clear()
        return [
            torch.as_tensor(value, dtype=torch.float32, device=self.device)
            for value in arrays
        ]

    @staticmethod
    def _masked_mean(values, mask):
        return (values * mask).sum() / mask.sum().clamp_min(1.0)

    @staticmethod
    def _masked_policy(probabilities, action_mask):
        masked = probabilities * action_mask
        available = action_mask.sum(dim=-1, keepdim=True)
        fallback = action_mask / available.clamp_min(1.0)
        normalized = masked / masked.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return torch.where(available > 0, normalized, fallback)

    def _policy_statistics(self, obs, actions, action_mask, initial_hidden):
        probabilities, _ = self.actor.forward(obs, initial_hidden)
        probabilities = self._masked_policy(probabilities, action_mask)
        selected = probabilities.gather(-1, actions.long())
        log_probs = torch.log(selected.clamp_min(1e-12))
        entropy = -(
            probabilities * torch.log(probabilities.clamp_min(1e-12))
        ).sum(dim=-1, keepdim=True)
        return log_probs, entropy

    def _critic_baselines(self, states, obs, actions, actives):
        return torch.stack(
            [
                self.critic.compute_q(states, obs, actions, i, actives)
                for i in range(self.num_agents)
            ],
            dim=1,
        )

    def _lambda_returns(
        self,
        states,
        obs,
        rewards,
        next_states,
        next_obs,
        dones,
        actives,
        next_actives,
    ):
        with torch.no_grad():
            old_values = self.critic(states, obs, actives)
            next_values = self.critic(next_states, next_obs, next_actives)
            deltas = (
                rewards
                + (1.0 - dones) * self.discount_factor * next_values
                - old_values
            )
            advantages = torch.zeros_like(deltas)
            running = torch.zeros_like(deltas[-1])
            for t in reversed(range(deltas.shape[0])):
                running = deltas[t] + (
                    (1.0 - dones[t])
                    * self.discount_factor
                    * self.td_lambda
                    * running
                )
                advantages[t] = running
            returns = advantages + old_values
        return returns, old_values

    def _chunk_tensor(self, tensor, starts):
        chunks = tensor.new_zeros(
            (len(starts), self.sequence_length, *tensor.shape[1:])
        )
        for row, start in enumerate(starts):
            length = min(self.sequence_length, tensor.shape[0] - start)
            chunks[row, :length] = tensor[start : start + length]
        return chunks

    def _clipped_value_loss(self, prediction, old_prediction, target, mask):
        clipped = old_prediction + (prediction - old_prediction).clamp(
            -self.clip_eps, self.clip_eps
        )
        loss = torch.maximum(
            (prediction - target).pow(2),
            (clipped - target).pow(2),
        )
        return self._masked_mean(loss, mask)

    def train_model(self):
        self.actor.train()
        self.critic.train()
        (
            states,
            obs,
            actions,
            action_mask,
            rewards,
            next_states,
            next_obs,
            dones,
            actives,
            next_actives,
            old_log_probs,
            policy_hidden,
        ) = self._stack_memory()

        returns, old_values = self._lambda_returns(
            states,
            obs,
            rewards,
            next_states,
            next_obs,
            dones,
            actives,
            next_actives,
        )
        with torch.no_grad():
            old_baselines = self._critic_baselines(states, obs, actions, actives)
            group_returns = returns.unsqueeze(1).expand(-1, self.num_agents, -1)
            policy_advantages = group_returns - old_baselines
            valid_advantages = policy_advantages[actives.bool()]
            if valid_advantages.numel() > 1:
                policy_advantages = (
                    policy_advantages - valid_advantages.mean()
                ) / (valid_advantages.std(unbiased=False) + 1e-8)
            elif valid_advantages.numel() == 1:
                policy_advantages = policy_advantages - valid_advantages.mean()
            else:
                raise RuntimeError("MA-POCA rollout contains no active agents.")

        starts = list(range(0, states.shape[0], self.sequence_length))
        tensors = {
            "states": states,
            "obs": obs,
            "actions": actions,
            "action_mask": action_mask,
            "actives": actives,
            "old_log_probs": old_log_probs,
            "returns": returns,
            "old_values": old_values,
            "old_baselines": old_baselines,
            "advantages": policy_advantages,
        }
        chunks = {
            name: self._chunk_tensor(value, starts)
            for name, value in tensors.items()
        }
        initial_hidden = torch.stack(
            [policy_hidden[start] for start in starts], dim=0
        )

        sequences_per_batch = max(1, self.ppo_batch_size // self.sequence_length)
        actor_losses = []
        critic_losses = []
        entropy_values = []

        for _ in range(self.ppo_epochs):
            sequence_order = torch.randperm(len(starts), device=self.device)
            for offset in range(0, len(starts), sequences_per_batch):
                ids = sequence_order[offset : offset + sequences_per_batch]
                batch = {name: value[ids] for name, value in chunks.items()}
                hidden = initial_hidden[ids].reshape(
                    1, -1, initial_hidden.shape[-1]
                ).contiguous()

                log_probs, entropy = self._policy_statistics(
                    batch["obs"],
                    batch["actions"],
                    batch["action_mask"],
                    hidden,
                )
                ratio = torch.exp(log_probs - batch["old_log_probs"])
                surrogate_1 = ratio * batch["advantages"]
                surrogate_2 = ratio.clamp(
                    1.0 - self.clip_eps, 1.0 + self.clip_eps
                ) * batch["advantages"]
                policy_loss = -self._masked_mean(
                    torch.minimum(surrogate_1, surrogate_2), batch["actives"]
                )
                entropy_mean = self._masked_mean(entropy, batch["actives"])
                actor_loss = policy_loss - self.entropy_coef * entropy_mean

                self.actor_optimiser.zero_grad()
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.actor.parameters(), self.grad_norm_clip
                )
                self.actor_optimiser.step()

                flat_states = batch["states"].reshape(
                    -1, *batch["states"].shape[2:]
                )
                flat_obs = batch["obs"].reshape(-1, *batch["obs"].shape[2:])
                flat_actions = batch["actions"].reshape(
                    -1, *batch["actions"].shape[2:]
                )
                flat_actives = batch["actives"].reshape(
                    -1, *batch["actives"].shape[2:]
                )
                values = self.critic(flat_states, flat_obs, flat_actives).reshape(
                    *batch["returns"].shape
                )
                baselines = self._critic_baselines(
                    flat_states, flat_obs, flat_actions, flat_actives
                ).reshape(*batch["old_baselines"].shape)

                timestep_mask = batch["actives"].amax(dim=2)
                value_loss = self._clipped_value_loss(
                    values,
                    batch["old_values"],
                    batch["returns"],
                    timestep_mask,
                )
                baseline_targets = batch["returns"].unsqueeze(2).expand(
                    -1, -1, self.num_agents, -1
                )
                baseline_loss = self._clipped_value_loss(
                    baselines,
                    batch["old_baselines"],
                    baseline_targets,
                    batch["actives"],
                )
                critic_loss = (
                    self.value_loss_coef * value_loss
                    + self.baseline_loss_coef * baseline_loss
                )

                self.critic_optimiser.zero_grad()
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.critic.parameters(), self.grad_norm_clip
                )
                self.critic_optimiser.step()

                actor_losses.append(actor_loss.detach().item())
                critic_losses.append(critic_loss.detach().item())
                entropy_values.append(entropy_mean.detach().item())

        return {
            "actor_loss": float(np.mean(actor_losses)),
            "critic_loss": float(np.mean(critic_losses)),
            "entropy": float(np.mean(entropy_values)),
        }

    def write_scheme(self, scheme, learn_scheme, args):
        scheme["critic_losses"].append(learn_scheme["critic_loss"])
        scheme["actor_losses"].append(learn_scheme["actor_loss"])

    def write_summary(self, scheme, step, ENVargs, win_rate=0):
        episode = scheme["episode"]
        team = scheme["team"]
        ep_length = scheme["EpisodeInfo"]["episode_length"]
        total_episode = np.sum(ep_length)
        total_score = np.sum(scheme["EpisodeInfo"]["scores"])
        current_time = datetime.now().strftime("%m-%d %H:%M:%S")
        if self.args.train_mode:
            critic_loss = np.mean(scheme["EpisodeInfo"]["critic_losses"])
            actor_loss = np.mean(scheme["EpisodeInfo"]["actor_losses"])
            print(
                f"\n[{current_time}] Episode {episode} team{team} "
                f"({self.algorithm}) Summary ({total_episode} step / {step} step)"
            )
            print(
                f"[Reward] Total Reward: {total_score:.4f} | "
                f"win_rate: {100 * win_rate:.3f}%"
            )
            print(f"[Loss] Critic: {critic_loss:.4f} / Actor: {actor_loss:.4f}")
            self.writer.add_scalar("episode/episode_length", np.mean(ep_length), episode)
            self.writer.add_scalar("episode/reward", total_score, episode)
            self.writer.add_scalar("episode/win_rate", 100 * win_rate, episode)
            self.writer.add_scalar("model/actor_loss", actor_loss, episode)
            self.writer.add_scalar("model/critic_loss", critic_loss, episode)
            scheme["EpisodeInfo"].clear()
            scheme["EpisodeInfo"]["critic_losses"] = []
            scheme["EpisodeInfo"]["actor_losses"] = []
        else:
            print(
                f"\nTestStep {step - ENVargs.run_step} team{team} "
                f"({self.algorithm}) Summary ({total_episode} step / {step} step)"
            )
            print(
                f"Episode {episode} | Reward: {total_score:.2f} | "
                f"win_rate: {100 * win_rate:.3f}%"
            )
            self.writer.add_scalar("Test/episode_length", np.mean(ep_length), episode)
            self.writer.add_scalar("Test/Win_rate", 100 * win_rate, episode)
            self.writer.add_scalar("Test/Reward", total_score, episode)
            scheme["EpisodeInfo"].clear()

        scheme["EpisodeInfo"]["scores"] = []
        scheme["EpisodeInfo"]["episode_length"] = []

    def memoryClear(self):
        self.memory.clear()
