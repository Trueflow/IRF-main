import torch
import torch.nn.functional as F
import gc
import tracemalloc

from modules.action_selector.policy_utils import epsilon_soft_policy

def decentralized_pi(policy, state, action, actionmask, active, args, eps, training=True):
    policy.flattenParameters()
    hidden_state = policy.init_hidden()
    pi, _ = policy.forward(state, hidden_state) # dhstate : (sq_length, value)
    epsilon = eps if training else 0.0
    pi = epsilon_soft_policy(
        pi,
        actionmask,
        epsilon,
        mask_before_softmax=getattr(args, "mask_before_softmax", False),
    )
    pi_taken = torch.gather(pi, dim=-1, index=action.long())

    # pi_active = pi_taken * active + (1-active) # active=0 즉,비활성화 상태일떄 학습에 영향 X (->pi_active = 1 -> log_pi_taken = 0)
    log_pi_taken = torch.log(pi_taken.squeeze(-1) + 1e-9)
    del pi, hidden_state, pi_taken
    torch.cuda.empty_cache()
    return log_pi_taken
