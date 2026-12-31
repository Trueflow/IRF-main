# MA-POCA-based PyTorch implementation

This repository runs a project-specific PyTorch adaptation of MA-POCA for fixed-size homogeneous teams in a Unity ML-Agents environment. Its shared policy, attention-based centralized critic, counterfactual baseline, and PPO learning structure closely follow the original method. It does not launch the unmodified [Unity ML-Agents MA-POCA trainer](https://github.com/Unity-Technologies/ml-agents).

## Source and scope

- `src/Algorithm/mapoca_learner.py` implements the local training flow and PPO objectives.
- `src/modules/Critic/POCAcritic.py` is a PyTorch critic adapted from third-party code supplied privately to the authors. Its original repository URL is not available; the official Unity repository is an algorithm reference, not the direct code source for this critic.
- `src/config/poca.yaml` records the experiment settings. The current configuration uses `embed_dim: 32`, `ppo_sequence_length: 16`, and `ppo_epochs: 1`.

## Implemented mechanics

- A shared recurrent categorical policy and stored action-time log-probabilities and recurrent states.
- A centralized group-value critic and a counterfactual baseline that excludes the focal agent's action while conditioning on the other agents' actions.
- Group-reward lambda returns, normalized counterfactual advantages, clipped PPO objectives, contiguous recurrent minibatches, entropy regularization, inactive-agent masking, and gradient clipping.

The environment supplies a Unity Group Reward rather than individual rewards. The group return is therefore shared by active agents; individual groupmate-reward fields used by the official trainer are not reproduced. Agent slots remain fixed within an episode, and inactive agents are masked in the policy and critic calculations. These are environment and implementation adaptations within the same core MA-POCA structure. The PyTorch modules and fixed-slot handling are not a file-for-file reproduction of the Unity trainer.
