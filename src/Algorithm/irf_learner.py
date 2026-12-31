import numpy as np
import copy
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from modules.Critic.IRFcritic import IRFcritic
from Utils.calculate_pi import decentralized_pi
from datetime import datetime

class IRFagent:
    def __init__(self, args, actor, epsilon, save_path, load_path):  
        self.args = args
        self.algorithm = "irf"
        self.n_agents = args.num_agents
        self.state_size = args.state_size
        self.n_actions = args.action_size
        self.grad_norm_clip = args.grad_norm_clip
        self.critic_training_interval = 0
        self.target_update_interval = args.target_update_interval

        self.save_path = save_path
        self.load_path = load_path
        self.device = args.device

        self._lambda = args._lambda
        self.epsilon = epsilon
        
        self.td_lambda = args.td_lambda
        self.gamma = args.gamma
        self.vt_coef = args.vt_coef

        self.critic = IRFcritic(args).to(self.device)
        self.target_critic = copy.deepcopy(self.critic)   

        self.actor = actor
        self.policy_old = copy.deepcopy(self.actor)
        self.policy_new = copy.deepcopy(self.actor)

        self.actor_param = list(self.actor.parameters())
        self.critic_params = list(self.critic.fc1.parameters())+list(self.critic.fc2.parameters())+list(self.critic.v_mix.parameters())
        self.intrinsic_params = list(self.critic.r_in.parameters()) + list(self.critic.v_ex.parameters())
        self.params = self.critic_params + self.intrinsic_params
        
        self.memory = list()
        self.writer =SummaryWriter(save_path)
    
    def SetOptimiser(self):
        OptimClass = getattr(torch.optim, self.args.optimiser)
        self.actor_optimiser     = OptimClass(self.actor_param,      **self.args.optimiser_param)
        self.critic_optimiser    = OptimClass(self.critic_params,    **self.args.optimiser_param)
        self.intrinsic_optimiser = OptimClass(self.intrinsic_params, **self.args.optimiser_param)
        
        if self.args.load_model == True:
            checkpoint = torch.load(self.load_path + '/ckpt', map_location=self.device)
            self.actor.load_state_dict(checkpoint["actor"])
            self.actor_optimiser.load_state_dict(checkpoint[f"actor_optimizer"])
            self.actor.flattenParameters()
            self.critic.load_state_dict(checkpoint["critic"])
            self.critic_optimiser.load_state_dict(checkpoint["critic_optimizer"])
            self.intrinsic_optimiser.load_state_dict(checkpoint["intrinsic_optimizer"])
            # Target and meta-policy copies are not stored separately. 
            # # They must be synchronised to the loaded online networks before the first resumed update.
            self.target_critic.load_state_dict(self.critic.state_dict())
            self.policy_old.load_state_dict(self.actor.state_dict())
            self.policy_new.load_state_dict(self.actor.state_dict())
            print(f"... Load Model from {self.load_path}/ckpt complete ...")
    
    def append_sample(self, states, obs, actions, actionmask, Reward, done, actives):
            self.memory.append((states, obs, actions, actionmask, Reward, done, actives))

    def memoryClear(self):
        self.memory.clear()
             
    def train_model(self):
        self.actor.train()
        self.critic.train()

        # extract episode data from memory
        states      = np.stack([m[0] for m in self.memory], axis=0)
        obs         = np.stack([m[1] for m in self.memory], axis=0)
        actions     = np.stack([m[2] for m in self.memory], axis=0)
        actionmask  = np.stack([m[3] for m in self.memory], axis=0)
        Reward      = np.stack([m[4] for m in self.memory], axis=0)
        done        = np.stack([m[5] for m in self.memory], axis=0)
        actives     = np.stack([m[6] for m in self.memory], axis=0)

        self.memoryClear()

        states, obs, actions, actionmask, Reward, done, actives = map(
            lambda x: torch.as_tensor(
                x, dtype=torch.float32, device=self.device
            ),
            (states, obs, actions, actionmask, Reward, done, actives),
        )
        
        # 1. calculate critic-loss 
        target_ex, q_vals, target_mix, r_in, v_ex = self.train_critic(states, obs, actions, Reward, done)
        # 2. calculate actor-loss 
        actor_loss, log_pi_taken = self.train_actor(
            obs, actions, actionmask, actives, q_vals, target_mix
        )
        
        # 3. calculate intrinsic-loss (compare pi-old and pi-new)
        intrinsic_loss = self.train_intrinsic(obs, actions, actionmask, actives, target_mix, target_ex, log_pi_taken, v_ex)    

        self.intrinsic_optimiser.zero_grad(set_to_none=True)
        # Only r_in and v_ex belong to the intrinsic optimiser. 
        # exactly those gradients avoids leaving unused/stale gradients on the shared fc1/fc2 critic layers.
        intrinsic_grads = torch.autograd.grad(
            intrinsic_loss, self.intrinsic_params
        )
        for parameter, gradient in zip(
            self.intrinsic_params, intrinsic_grads
        ):
            parameter.grad = gradient
        r_in_grad_norm = sum(
            (p.grad.detach().square().sum() for p in self.critic.r_in.parameters()
             if p.grad is not None),
            torch.zeros((), device=self.device),
        ).sqrt().item()
        torch.nn.utils.clip_grad_norm_(self.intrinsic_params, self.grad_norm_clip)
        self.intrinsic_optimiser.step()
        critic_loss = []
        for t in reversed(range(states.size(0))):
            q_t, _, _ = self.critic(states, obs, actions, t)
            targets_t = target_mix[t]
            loss = F.mse_loss(q_t.view(self.n_agents), targets_t.detach())
            self.critic_optimiser.zero_grad(set_to_none=True)
            loss.backward()  # separate fresh forward graph per time step
            torch.nn.utils.clip_grad_norm_(self.critic_params, self.grad_norm_clip)
            self.critic_optimiser.step()
            critic_loss.append(loss.item())
        del q_t, targets_t, loss

        self.policy_old.load_state_dict(self.actor.state_dict())

        if (self.critic_training_interval+1) % self.target_update_interval == 0:
            self.target_critic.load_state_dict(self.critic.state_dict())

        learn_scheme = {
            # r_in is [T, N]; transpose instead of reshape so each row is one agent's complete trajectory.
            "r_in":r_in.transpose(0, 1).detach(),
            "critic_loss":critic_loss,
            "actor_loss":actor_loss,
            "intrinsic_loss":intrinsic_loss.item(),
            "r_in_grad_norm":r_in_grad_norm,
        }
        del target_ex, q_vals, target_mix, log_pi_taken, states, actions, Reward, done, actives, critic_loss, actor_loss, intrinsic_loss, intrinsic_grads
        self.critic_training_interval+=1
        return learn_scheme
    
    def _td_lambda_return(self, rewards, dones, target_values, final_next_value=None):
        """Differentiable TD(lambda) returns without in-place tensor writes.

        Args:
            rewards: [T, N] or [T, 1]; may carry an autograd graph (r_in).
            dones: [T, 1], 1 for true environment termination.
            target_values: [T, N] or [T, 1], DETACHED values at states 0..T-1.
            final_next_value: detached value at state T, if available.
                Without a next-state observation, this defaults to zero,
                and time-limit truncation cannot be bootstrapped correctly.
        """
        if rewards.size(0) != target_values.size(0):
            raise ValueError("rewards/target_values length mismatch")
        if final_next_value is None:
            final_next_value = torch.zeros_like(target_values[-1])
        else:
            final_next_value = final_next_value.detach()

        next_return = final_next_value
        output = []
        for t in range(rewards.size(0) - 1, -1, -1):
            next_value = (target_values[t + 1]
                          if t + 1 < rewards.size(0)
                          else final_next_value)
            nonterminal = 1.0 - dones[t]
            current = rewards[t] + self.gamma * nonterminal * (
                self.td_lambda * next_return
                + (1.0 - self.td_lambda) * next_value
            )
            output.append(current)
            next_return = current
        return torch.stack(output[::-1], dim=0)

    def train_critic(self, states, obs, actions, Reward, done):
        # Only the bootstrap networks should be detached. Keep the r_in path.
        with torch.no_grad():
            target_v_mix, target_v_ex, _ = self.target_critic(states, obs, actions)
            target_v_mix = target_v_mix.squeeze(-1)  # [T, N]

        v_mix, v_ex, r_explore = self.critic(states, obs, actions)
        r_in = r_explore.gather(dim=-1, index=actions.long()).squeeze(-1)
        r_combined = Reward + self._lambda * r_in  # [T, N]

        # No no_grad and no ret[t] = ... : preserve differentiability wrt r_in.
        # The final transition's reward is included in the return.
        target_mix = self._td_lambda_return(r_combined, done, target_v_mix)
        # No direct intrinsic gradient is required through the extrinsic return.
        with torch.no_grad():
            target_ex = self._td_lambda_return(Reward, done, target_v_ex)

        # This is a scalar-value baseline (v_mix), NOT a COMA Q-action vector.
        q_vals = v_mix.detach().squeeze(-1)
        return target_ex, q_vals, target_mix, r_in, v_ex

    def train_actor(self, obs, actions, actionmask, actives, q_vals, target_mix):
        log_pi_taken = decentralized_pi(self.actor, obs, actions, actionmask, actives, self.args, self.epsilon)
        log_pi_taken = log_pi_taken * actives.squeeze(-1)
        advantage = (target_mix.detach() - q_vals)
        adv_std = advantage.std()
        if adv_std<1e-12 or torch.isnan(adv_std):
            advantage = advantage - advantage.mean()
        else:
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)

        actor_loss = - (advantage * log_pi_taken.squeeze(-1)).sum() / actives.sum()
        self.actor_optimiser.zero_grad(set_to_none=True)
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor_param, self.grad_norm_clip)
        self.actor_optimiser.step()
        actor_loss_ = actor_loss.item()
        del advantage, target_mix, actor_loss
        # No later backward should traverse an actor graph after actor.step().
        return actor_loss_, log_pi_taken.detach()
    

    def train_intrinsic(self, obs, actions, actionmask, actives, target_mix, target_ex, log_pi_taken, v_ex):
        # 3.1 v_ex (v_ex_loss, adv_ex)
        v_ex_loss = F.mse_loss(v_ex, target_ex)
        adv_ex = target_ex - v_ex.detach()
        std_adv_ex = adv_ex.std()
        if std_adv_ex < 1e-12 or torch.isnan(std_adv_ex):
            adv_ex = adv_ex - adv_ex.mean()
        else:
            adv_ex = (adv_ex - adv_ex.mean()) / (adv_ex.std() + 1e-8)

        log_pi_taken_old = decentralized_pi(self.policy_old, obs, actions, actionmask, actives, self.args, self.epsilon, training=False)
        log_pi_taken_old = log_pi_taken_old * actives.squeeze(-1)

        # 3.2.2. pg2 : new pi theta (policy_new)
        self.policy_new.load_state_dict(
            self.actor.state_dict()
        )  # update policy_new to new params
        log_pi_taken_new = decentralized_pi(self.policy_new, obs, actions, actionmask, actives, self.args, self.epsilon, training=False)
        log_pi_taken_new = log_pi_taken_new * actives.squeeze(-1)

        neglogpac_new = log_pi_taken_new.sum(-1)
        pi2 = log_pi_taken.reshape(-1,self.n_agents).sum(-1)
        ratio_new = torch.exp(neglogpac_new - pi2)

        # 3.2.3 gradient for pg1 and 2
        active_count = actives.sum().clamp_min(1.0)
        active_time = (
            actives.squeeze(-1).sum(dim=-1) > 0
        ).to(adv_ex.dtype)
        pg_loss1 = log_pi_taken_old.view(-1, 1).sum() / active_count
        # The LIIR reference normalises pg2 over valid time steps, not over
        # time-step x agent entries.  Dividing this term by actives.sum()
        # attenuates the meta-gradient by roughly 1 / n_agents.
        pg_loss2 = (
            adv_ex.view(-1) * ratio_new * active_time
        ).sum() / active_time.sum().clamp_min(1.0)

        self.policy_old.zero_grad()
        pg_loss1_grad = torch.autograd.grad(pg_loss1, self.policy_old.parameters())
        self.policy_new.zero_grad()
        pg_loss2_grad = torch.autograd.grad(pg_loss2, self.policy_new.parameters())

        # 3.2.4 calculate pg_ex_loss
        grad_total = 0
        for grad1, grad2 in zip(pg_loss1_grad, pg_loss2_grad):
            grad_total += (grad1 * grad2).sum()
        # LIIR uses the policy-gradient alignment as a scalar coefficient; it
        # does not differentiate through this inner-product calculation.
        grad_total = grad_total.detach()
        target_mix_ = target_mix.reshape(obs.shape[0], -1, self.n_agents)
        pg_ex_loss = (grad_total * target_mix_).mean()

        intrinsic_loss = pg_ex_loss + self.vt_coef * v_ex_loss

        del std_adv_ex, adv_ex, pg_loss1, pg_loss2, ratio_new, neglogpac_new, pi2, pg_loss1_grad, pg_loss2_grad, grad_total, log_pi_taken_new, log_pi_taken_old, target_mix_, active_count, active_time
        return intrinsic_loss
    
    # write train summary
    def write_scheme(self, scheme, learn_scheme, args):
        scheme["critic_losses"].append(np.mean(learn_scheme["critic_loss"])) # np.mean은 임시방편
        scheme["actor_losses"].append(learn_scheme["actor_loss"])
        scheme["intrinsic_losses"].append(learn_scheme["intrinsic_loss"])
        scheme["r_in_grad_norms"].append(
            learn_scheme["r_in_grad_norm"]
        )
        scheme["r_in_list"].append(learn_scheme["r_in"])
    
    def write_summary(self, scheme, step, ENVargs, win_rate):
        episode, team, ep_length, interval = scheme["episode"], scheme["team"], scheme["EpisodeInfo"]["episode_length"], ENVargs.print_interval
        total_episode = np.sum(ep_length)
        total_r_ex = np.sum(scheme["EpisodeInfo"]["scores"])
        current_time = datetime.now().strftime('%m-%d %H:%M:%S')
        if self.args.train_mode==True:
            r_in_trajectories = torch.cat(
                scheme["EpisodeInfo"]["r_in_list"], dim=1
            )
            mean_r_in = r_in_trajectories.mean(dim=1).tolist()
            mean_critic_loss = np.mean(scheme["EpisodeInfo"]["critic_losses"]) # if len(scheme["critic_losses"]) > 0 else 0
            mean_actor_loss = np.mean(scheme["EpisodeInfo"]["actor_losses"])
            mean_intrinsic_loss = np.mean(scheme["EpisodeInfo"]["intrinsic_losses"]) # if len(scheme["intrinsic_losses"]) > 0 else 0
            mean_r_in_grad_norm = np.mean(
                scheme["EpisodeInfo"]["r_in_grad_norms"]
            )
            r_in_ = [round(r,5) for r in mean_r_in]
            print(" ")
            print(f"[{current_time}] Episode {episode} team{team} ({self.algorithm}) Summary ({total_episode} step / {step} step)")
            print(f"[Reward] r_in: {r_in_}" )
            print(f"[Reward] r_ex: {total_r_ex:.4f} | win_rate: {100*win_rate:.3f}%")
            print(f"[Loss] Critic: {mean_critic_loss:.4f} | Actor: {mean_actor_loss:.4f} | Intrinsic: {mean_intrinsic_loss:.4f}")
            print(f"[Gradient] r_in: {mean_r_in_grad_norm:.6g}")
            print(" ")
            self.writer.add_scalar("episode/reward", total_r_ex, episode)
            self.writer.add_scalar("episode/episode_length", np.mean(ep_length), episode)
            self.writer.add_scalar("episode/win_rate", win_rate*100, episode)
            self.writer.add_scalar("model/intrinsic_reward", np.mean(mean_r_in), episode)
            self.writer.add_scalar("model/critic_loss", mean_critic_loss, episode)
            self.writer.add_scalar("model/actor_loss", mean_actor_loss, episode)
            self.writer.add_scalar("model/intrinsic_loss", mean_intrinsic_loss, episode)
            self.writer.add_scalar(
                "model/r_in_grad_norm", mean_r_in_grad_norm, episode
            )
            scheme["EpisodeInfo"].clear()
            scheme["EpisodeInfo"]["critic_losses"] = []
            scheme["EpisodeInfo"]["actor_losses"] = []
            scheme["EpisodeInfo"]["intrinsic_losses"] = []
            scheme["EpisodeInfo"]["r_in_grad_norms"] = []
            scheme["EpisodeInfo"]["r_in_list"] = []
            del r_in_
        else:
            print(" ")
            print(f"TestStep {step - ENVargs.run_step} team{team} ({self.algorithm}) Summary ({total_episode} step / {step} step)")
            print(f"Episode {episode} | Reward: {total_r_ex:.2f} | win_rate: {100*win_rate:.3f}%")
            self.writer.add_scalar("Test/episode_length", np.mean(ep_length), episode)
            self.writer.add_scalar("Test/win_rate", win_rate*100, episode)
            self.writer.add_scalar("Test/reward", total_r_ex, episode)
            scheme["EpisodeInfo"].clear()

        scheme["EpisodeInfo"]["episode_length"], scheme["EpisodeInfo"]["scores"] = [], []

    def save_model(self):
        print(" ")
        print(f"... Save Model to {self.save_path}/ckpt ...")
        obj = {}
        obj["actor"] = self.actor.state_dict()
        obj["actor_optimizer"] = self.actor_optimiser.state_dict()
        obj["critic"] = self.critic.state_dict()
        obj["critic_optimizer"] = self.critic_optimiser.state_dict()
        obj[f"intrinsic_optimizer"] = self.intrinsic_optimiser.state_dict()
        
        torch.save(obj, self.save_path+'/ckpt')
