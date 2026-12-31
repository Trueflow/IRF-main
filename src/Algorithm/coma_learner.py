import copy
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from modules.Critic.COMAcritic import COMAcritic
from modules.action_selector.policy_utils import epsilon_soft_policy


class COMAagent:
    """COMA learner with correctly indexed TD(lambda) returns.

    The replay memory stores T transitions and T current states.  Consequently,
    the return recursion must visit every reward index T-1 ... 0.  The legacy
    learner copied PyMARL's T+1-state loop bound into this T-state layout and
    silently left the final target at zero.
    """

    def __init__(self, args, actor, epsilon, save_path, load_path):
        self.algorithm = "coma"
        self.args = args
        self.state_size = args.state_size
        self.obs_size = args.obs_size
        self.n_agents = args.num_agents
        self.n_actions = args.action_size
        self.grad_norm_clip = args.grad_norm_clip
        self.critic_training_interval = 0
        self.target_update_interval = args.target_update_interval

        self.save_path = save_path
        self.load_path = load_path
        self.device = args.device

        self.td_lambda = args.td_lambda
        self.epsilon = epsilon
        self.gamma = args.gamma

        self.critic = COMAcritic(args).to(self.device)
        self.target_critic = copy.deepcopy(self.critic)

        self.actor = actor
        # Keep concrete lists.  Storing parameters() generators makes later
        # gradient clipping operate on an already-consumed iterator.
        self.actor_params = list(self.actor.parameters())
        self.critic_params = list(self.critic.parameters())

        self.memory = []
        self.writer = SummaryWriter(save_path)

    def SetOptimiser(self):
        OptimClass = getattr(torch.optim, self.args.optimiser)
        self.actor_optimiser = OptimClass(
            self.actor_params, **self.args.optimiser_param
        )
        self.critic_optimiser = OptimClass(
            self.critic_params, **self.args.optimiser_param
        )
        if self.args.load_model:
            checkpoint = torch.load(
                self.load_path + "/ckpt", map_location=self.device
            )
            self.actor.load_state_dict(checkpoint["actor"])
            self.actor_optimiser.load_state_dict(
                checkpoint["actor_optimizer"]
            )
            self.actor.flattenParameters()
            self.critic.load_state_dict(checkpoint["critic"])
            self.critic_optimiser.load_state_dict(
                checkpoint["critic_optimizer"]
            )
            self.target_critic.load_state_dict(self.critic.state_dict())
            print(f"... Load Model from {self.load_path}/ckpt complete ...")

    def append_sample(
        self, states, obs, actions, actionmask, Reward, done, actives
    ):
        self.memory.append(
            (states, obs, actions, actionmask, Reward, done, actives)
        )

    def memoryClear(self):
        self.memory.clear()

    def train_model(self):
        self.actor.train()
        self.critic.train()

        states = np.stack([m[0] for m in self.memory], axis=0)
        obs = np.stack([m[1] for m in self.memory], axis=0)
        actions = np.stack([m[2] for m in self.memory], axis=0)
        actionmask = np.stack([m[3] for m in self.memory], axis=0)
        Reward = np.stack([m[4] for m in self.memory], axis=0)
        done = np.stack([m[5] for m in self.memory], axis=0)
        actives = np.stack([m[6] for m in self.memory], axis=0)
        self.memoryClear()

        states, obs, actions, actionmask, Reward, done, actives = map(
            lambda x: torch.as_tensor(
                x, dtype=torch.float32, device=self.device
            ),
            (states, obs, actions, actionmask, Reward, done, actives),
        )

        # Target construction is intentionally gradient-free: the target
        # critic is never optimised through the TD target.
        targets = self.build_td_lambda_targets(
            states, obs, actions, Reward, done
        )
        critic_loss = self.train_critic(
            states, obs, actions, targets
        )

        # COMA's policy gradient treats critic values as a fixed baseline.
        # Re-evaluate after the critic update so the actor sees the latest Q.
        with torch.no_grad():
            q_vals = self.critic(states, obs, actions)
        actor_loss = self.train_actor(
            obs, actions, actionmask, actives, q_vals
        )

        self.critic_training_interval += 1
        if self.critic_training_interval % self.target_update_interval == 0:
            self.target_critic.load_state_dict(self.critic.state_dict())

        return {"critic_loss": critic_loss, "actor_loss": actor_loss}

    def _td_lambda_return(
        self, rewards, dones, target_values, final_next_value=None
    ):
        """Return T TD(lambda) targets while including reward[T-1]."""
        if rewards.size(0) != target_values.size(0):
            raise ValueError("rewards/target_values length mismatch")
        if final_next_value is None:
            final_next_value = torch.zeros_like(target_values[-1])
        else:
            final_next_value = final_next_value.detach()

        next_return = final_next_value
        returns = []
        for t in range(rewards.size(0) - 1, -1, -1):
            next_value = (
                target_values[t + 1]
                if t + 1 < target_values.size(0)
                else final_next_value
            )
            nonterminal = 1.0 - dones[t]
            current = rewards[t] + self.gamma * nonterminal * (
                self.td_lambda * next_return
                + (1.0 - self.td_lambda) * next_value
            )
            returns.append(current)
            next_return = current
        return torch.stack(returns[::-1], dim=0)

    def build_td_lambda_targets(
        self, states, obs, actions, Reward, done
    ):
        with torch.no_grad():
            target_q_vals = self.target_critic(states, obs, actions)
            target_taken = target_q_vals.gather(
                dim=-1, index=actions.long()
            ).squeeze(-1)
            return self._td_lambda_return(
                Reward, done, target_taken
            )

    def train_critic(self, states, obs, actions, targets):
        critic_losses = []
        for t in reversed(range(states.size(0))):
            q_t = self.critic(states, obs, actions, t).squeeze(0)
            q_taken = q_t.gather(
                dim=-1, index=actions[t].long()
            ).squeeze(-1)
            loss = F.mse_loss(q_taken, targets[t])

            self.critic_optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.critic_params, self.grad_norm_clip
            )
            self.critic_optimiser.step()
            critic_losses.append(loss.item())

        return float(np.mean(critic_losses))

    def train_actor(self, obs, actions, actionmask, actives, q_vals):
        self.actor.flattenParameters()
        hidden_state = self.actor.init_hidden()
        pi, _ = self.actor.forward(obs, hidden_state)

        pi = epsilon_soft_policy(
            pi,
            actionmask,
            self.epsilon if self.args.train_mode else 0.0,
            mask_before_softmax=getattr(
                self.args, "mask_before_softmax", False
            ),
        )

        pi_taken = torch.gather(
            pi, dim=-1, index=actions.long()
        ).clamp_min(1e-12)
        log_pi_taken = torch.log(pi_taken)

        q_vals = q_vals.detach()
        baseline = (pi * q_vals).sum(-1)
        q_taken = torch.gather(
            q_vals, dim=-1, index=actions.long()
        ).squeeze(-1)
        advantage = (q_taken - baseline).detach()

        active_mask = actives.squeeze(-1)
        coma_loss = -(
            advantage * log_pi_taken.squeeze(-1) * active_mask
        ).sum() / active_mask.sum().clamp_min(1.0)

        self.actor_optimiser.zero_grad(set_to_none=True)
        coma_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.actor_params, self.grad_norm_clip
        )
        self.actor_optimiser.step()
        return coma_loss.item()

    def write_scheme(self, scheme, learn_scheme, args):
        scheme["critic_losses"].append(learn_scheme["critic_loss"])
        scheme["actor_losses"].append(learn_scheme["actor_loss"])

    def write_summary(self, scheme, step, ENVargs, win_rate):
        episode = scheme["episode"]
        team = scheme["team"]
        interval = ENVargs.print_interval
        total_reward = np.sum(scheme["EpisodeInfo"]["scores"]) / interval
        ep_length = scheme["EpisodeInfo"]["episode_length"]
        total_episode = np.sum(ep_length)

        if self.args.train_mode:
            mean_critic_loss = np.mean(
                scheme["EpisodeInfo"]["critic_losses"]
            )
            mean_actor_loss = np.mean(
                scheme["EpisodeInfo"]["actor_losses"]
            )
            current_time = datetime.now().strftime("%m-%d %H:%M:%S")
            print(" ")
            print(
                f"[{current_time}] Episode {episode} team{team} "
                f"({self.algorithm}) Summary ({total_episode} step / "
                f"{step} step)"
            )
            print(
                f"[Reward] {total_reward:.4f} | "
                f"win_rate: {100 * win_rate:.3f} "
            )
            print(
                f"[Loss] Critic: {mean_critic_loss:.4f} / "
                f"Actor: {mean_actor_loss:.4f}"
            )
            print(" ")
            self.writer.add_scalar("reward/score", total_reward, episode)
            self.writer.add_scalar(
                "episode/episode_length", np.mean(ep_length), episode
            )
            self.writer.add_scalar(
                "episode/win_rate", 100 * win_rate, episode
            )
            self.writer.add_scalar(
                "model/critic_loss", mean_critic_loss, episode
            )
            self.writer.add_scalar(
                "model/actor_loss", mean_actor_loss, episode
            )
            scheme["EpisodeInfo"].clear()
            scheme["EpisodeInfo"]["critic_losses"] = []
            scheme["EpisodeInfo"]["actor_losses"] = []
        else:
            print(" ")
            print(
                f"TestStep {step - ENVargs.run_step} team{team} "
                f"({self.algorithm}) Summary "
                f"({total_episode} step / {step} step)"
            )
            print(
                f"Episode {episode} | Reward: {total_reward:.2f} | "
                f"win_rate: {100 * win_rate:.3f}%"
            )
            self.writer.add_scalar(
                "Test/episode_length", np.mean(ep_length), episode
            )
            self.writer.add_scalar(
                "Test/Win_rate", win_rate * 100, episode
            )
            self.writer.add_scalar("Test/Reward", total_reward, episode)
            scheme["EpisodeInfo"].clear()

        scheme["EpisodeInfo"]["episode_length"] = []
        scheme["EpisodeInfo"]["scores"] = []

    def save_model(self):
        print(f"... Save Model to {self.save_path}/ckpt ...")
        obj = {
            "actor": self.actor.state_dict(),
            "actor_optimizer": self.actor_optimiser.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_optimizer": self.critic_optimiser.state_dict(),
        }
        torch.save(obj, self.save_path + "/ckpt")

    def load_model(self):
        if self.args.load_model:
            checkpoint = torch.load(
                self.load_path + "/ckpt", map_location=self.device
            )
            self.actor.load_state_dict(checkpoint["actor"])
            self.actor_optimiser.load_state_dict(
                checkpoint["actor_optimizer"]
            )
            self.actor.flattenParameters()
            self.critic.load_state_dict(checkpoint["critic"])
            self.critic_optimiser.load_state_dict(
                checkpoint["critic_optimizer"]
            )
            self.target_critic.load_state_dict(self.critic.state_dict())
            print(f"... Load Model from {self.load_path}/ckpt complete ...")
