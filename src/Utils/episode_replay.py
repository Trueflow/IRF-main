import numpy as np
import torch
import torch.nn.functional as F


class EpisodeReplayBuffer:
    """PyMARL-style CPU ring buffer for complete episodes.

    Capacity is expressed in complete episodes. Episodes remain as NumPy
    arrays on CPU and are copied to the learner device only when sampled.
    """

    def __init__(self, capacity):
        self.buffer_size = int(capacity)
        if self.buffer_size < 1:
            raise ValueError("Replay capacity must be positive.")
        self.buffer_index = 0
        self.episodes_in_buffer = 0
        self._episodes = [None for _ in range(self.buffer_size)]

    def __len__(self):
        return self.episodes_in_buffer

    def insert_episode_batch(self, episodes):
        """Insert one episode dict or an iterable of episode dicts.

        This is the equivalent of PyMARL's ``insert_episode_batch`` for this
        project's dynamic NumPy episode representation. New episodes overwrite
        the oldest slots once the fixed-size ring is full.
        """
        if isinstance(episodes, dict):
            episodes = [episodes]
        for episode in episodes:
            if "length" not in episode:
                raise KeyError("Replay episode is missing its length.")
            self._episodes[self.buffer_index] = episode
            self.buffer_index = (self.buffer_index + 1) % self.buffer_size
            self.episodes_in_buffer = min(
                self.buffer_size, self.episodes_in_buffer + 1
            )

    def add_transitions(self, transitions, names):
        if not transitions:
            return None
        episode = {
            name: np.stack(
                [transition[index] for transition in transitions], axis=0
            )
            for index, name in enumerate(names)
        }
        episode["length"] = len(transitions)
        self.insert_episode_batch(episode)
        return episode

    def can_sample(self, batch_size):
        return self.episodes_in_buffer >= int(batch_size)

    def sample(self, batch_size):
        batch_size = int(batch_size)
        if not self.can_sample(batch_size):
            raise RuntimeError(
                f"Replay contains {len(self)} episodes; {batch_size} required."
            )
        if self.episodes_in_buffer == batch_size:
            indices = np.arange(batch_size)
        else:
            indices = np.random.choice(
                self.episodes_in_buffer, batch_size, replace=False
            )
        return [self._episodes[index] for index in indices]

    def __repr__(self):
        return (
            "EpisodeReplayBuffer. "
            f"{self.episodes_in_buffer}/{self.buffer_size} episodes. "
            f"Next index: {self.buffer_index}"
        )


def collate_episodes(episodes, names, device, n_actions):
    """Pad variable-length episodes and return a PyTorch batch."""
    if not episodes:
        raise ValueError("Cannot collate an empty replay sample.")

    batch_size = len(episodes)
    max_length = max(int(episode["length"]) for episode in episodes)
    batch = {}

    for name in names:
        example = episodes[0][name]
        shape = (batch_size, max_length, *example.shape[1:])
        # Padding is terminal so it can never bootstrap if a mask is missed.
        fill_value = 1.0 if name == "terminated" else 0.0
        padded = np.full(shape, fill_value, dtype=np.float32)
        for batch_index, episode in enumerate(episodes):
            length = int(episode["length"])
            padded[batch_index, :length] = episode[name]
        batch[name] = torch.as_tensor(
            padded, dtype=torch.float32, device=device
        )

    filled = torch.zeros(
        batch_size, max_length, 1, dtype=torch.float32, device=device
    )
    for batch_index, episode in enumerate(episodes):
        filled[batch_index, : int(episode["length"])] = 1.0
    batch["filled"] = filled

    batch["actions"] = batch["actions"].long()
    batch["actions_onehot"] = F.one_hot(
        batch["actions"], num_classes=n_actions
    ).squeeze(-2).float()
    return batch
