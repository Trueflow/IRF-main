import torch


def epsilon_soft_policy(
    policy,
    actionmask,
    epsilon,
    mask_before_softmax=False,
):
    """Build the masked epsilon-soft policy used by PyMARL COMA/LIIR.

    ``policy`` is the actor's already-softmaxed categorical distribution.
    The original COMA/LIIR configuration sets ``mask_before_softmax=False``:
    epsilon mass is spread over the full action space, unavailable actions are
    then removed, and the remaining probabilities are renormalized.

    The ``True`` branch is provided for completeness. Since this project keeps
    softmax inside the actor, it first renormalizes over available actions and
    then mixes a uniform distribution over those actions.
    """
    actionmask = actionmask.to(dtype=policy.dtype, device=policy.device)
    available_count = actionmask.sum(dim=-1, keepdim=True).clamp_min(1.0)

    if mask_before_softmax:
        masked_policy = policy * actionmask
        masked_policy = masked_policy / masked_policy.sum(
            dim=-1, keepdim=True
        ).clamp_min(1e-12)
        mixed_policy = (
            (1.0 - epsilon) * masked_policy
            + epsilon * actionmask / available_count
        )
    else:
        total_action_count = policy.size(-1)
        mixed_policy = (
            (1.0 - epsilon) * policy
            + torch.ones_like(policy) * epsilon / total_action_count
        )
        mixed_policy = mixed_policy * actionmask

    normalizer = mixed_policy.sum(dim=-1, keepdim=True)
    fallback = actionmask / available_count
    return torch.where(
        normalizer > 0,
        mixed_policy / normalizer.clamp_min(1e-12),
        fallback,
    )
