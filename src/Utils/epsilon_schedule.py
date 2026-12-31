"""Linear epsilon annealing at episode boundaries."""


class epsilon_schedule:
    def __init__(self, args):
        self.start = float(args.epsilon_start)
        self.finish = float(args.epsilon_finish)
        self.time_length = max(1, int(args.epsilon_anneal_episodes))

        self.delta = (
            self.start - self.finish
        ) / self.time_length

        self.epsilon = self.start

    def init_schedule(self, train):
        self.epsilon = self.start if train else 0.0

    def update_epsilon(self, episode):
        self.epsilon = max(
            self.finish,
            self.start - self.delta * max(0, episode)
        )

        return self.epsilon
