import torch
import torch.nn as nn
from torch.distributions import Categorical

class ActorCritic(nn.Module):
    """
    Actor Critic neural network class inheriting torch's nn.module. Establishes \
    neural network, samples best action, performs forward passes and evaluates \
    actions to determine logprobs, value, and entropy.

    Args:
        state_dim: Size of the state input tensor.
        n_actions: Size of the network's output layer.
        device: Device to load checkpoint to. Primarily GPU unless.
        hidden: Size of the hidden network layers.
    """
    def __init__(self, state_dim: int, n_actions: int, device, hidden: int = 256):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.actor = nn.Linear(hidden, n_actions)
        self.critic = nn.Linear(hidden, 1)
        self.device = device
        self.to(device)

    def forward(self, batch: torch.Tensor):
        """
        Performs a forward pass through the neural network.

        Args:
            batch: A batch of game state features.

        Returns:
            logits: Action scores from the actor.
            value: Critic's estimate of future rewards from each state.
        """
        h = self.trunk(batch)
        logits = self.actor(h)
        value = self.critic(h).squeeze(-1)
        return logits, value

    @torch.no_grad()
    def act(self, state, deterministic: bool = False):
        """
        Decides an action to take from the output of the forward pass through the network.

        Args:
            state: Normalized state input list.
            deterministic: If True, network chooses the strictly best action, instead \
            of sampling.

        Returns:
            action(int): Value to select game action for agent.
            logprob: Scalar tensor.
            value: Scalar tensor.
        """
        x = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        logits, value = self.forward(x)
        dist = Categorical(logits=logits)
        action = logits.argmax(dim=-1) if deterministic else dist.sample()
        logprob = dist.log_prob(action)
        return action.item(), logprob.squeeze(0), value.squeeze(0)

    def evaluate_actions(self, states: torch.Tensor, actions: torch.Tensor):
        """
        Evaluates past actions against current network scores.

        Args:
            states: Batch of stored states.
            actions: Actions chosen at stored states.

        Returns:
            logprobs: Ratio determining how much the policy has changed since the action.
            values: Value loss against returns.
            entropy: Entropy bonus.
        """
        logits, values = self.forward(states)
        dist = Categorical(logits=logits)
        logprobs = dist.log_prob(actions)
        entropy = dist.entropy()
        return logprobs, values, entropy
