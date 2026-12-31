import torch
import torch.nn.functional as F


class RNNActor(torch.nn.Module):
    def __init__(self, args, input_size, action_size):
        super().__init__()
        self.device = args.device
        self.n_agents = args.num_agents
        self.embadding_dim = args.embadding_dim
        self.action_size = action_size

        self.fc1 = torch.nn.Linear(input_size, self.embadding_dim)
        self.rnn = torch.nn.GRU(self.embadding_dim, self.embadding_dim)
        self.fc2 = torch.nn.Linear(self.embadding_dim, self.action_size)

        self.to(self.device)
        self.rnn.flatten_parameters()

    def init_hidden(self, batch_size=1):
        return torch.zeros(
            1,
            batch_size * self.n_agents,
            self.embadding_dim,
            device=self.device,
        )

    def init_hidden_2(self):
        return torch.zeros(
            1, 1, self.embadding_dim, device=self.device
        )

    def forward(self, inputs, hidden_state, softmax=True):
        batched = inputs.dim() == 4
        if batched:
            batch_size, sequence_length, n_agents, input_size = inputs.shape
            inputs = inputs.permute(1, 0, 2, 3).reshape(
                sequence_length, batch_size * n_agents, input_size
            )
            if hidden_state.size(1) != batch_size * n_agents:
                hidden_state = self.init_hidden(batch_size)
        x = F.relu(self.fc1(inputs))
        output, hidden = self.rnn(x, hidden_state)
        values = self.fc2(output)
        if softmax:
            values = torch.softmax(values, dim=-1)
        if batched:
            values = values.reshape(
                sequence_length, batch_size, n_agents, self.action_size
            ).permute(1, 0, 2, 3)
        return values, hidden

    def inference_forward(self, inputs, hidden_state, softmax=True):
        with torch.no_grad():
            x = F.relu(self.fc1(inputs))
            output, hidden = self.rnn(x, hidden_state)
            values = self.fc2(output)
            if softmax:
                values = torch.softmax(values, dim=-1)
        return values, hidden

    def cds_forward(self, inputs, hidden_state, softmax=True):
        """Return values and the recurrent output at every timestep."""
        batched = inputs.dim() == 4
        if batched:
            batch_size, sequence_length, n_agents, input_size = inputs.shape
            inputs = inputs.permute(1, 0, 2, 3).reshape(
                sequence_length, batch_size * n_agents, input_size
            )
            if hidden_state.size(1) != batch_size * n_agents:
                hidden_state = self.init_hidden(batch_size)
        x = F.relu(self.fc1(inputs))
        output, _ = self.rnn(x, hidden_state)
        values = self.fc2(output)
        if softmax:
            values = torch.softmax(values, dim=-1)
        if batched:
            values = values.reshape(
                sequence_length, batch_size, n_agents, self.action_size
            ).permute(1, 0, 2, 3)
            output = output.reshape(
                sequence_length, batch_size, n_agents, self.embadding_dim
            ).permute(1, 0, 2, 3)
        return values, output

    def flattenParameters(self):
        self.rnn.flatten_parameters()
