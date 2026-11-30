from dataclasses import dataclass

import torch

@dataclass
class Batch:
    """
    Dataclass for training batches.

    Args:
        states: Normalized state lists.
        actions: Chosen actions from frame.
        old_logprobs: Previous probabilities that the action was the best action.
        advantages: Calculated advantage from frame.
        returns: Sum of advantages and values.
    """
    states: torch.Tensor
    actions: torch.Tensor
    old_logprobs: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor

class RolloutBuffer():
    """
    Buffer class that holds slices of learning information by the frame.
    """
    def __init__(self):
        self.clear()

    def clear(self):
        """
        Resets the class attribute lists.
        """
        self.states = []
        self.actions = []
        self.logprobs = []
        self.values = []
        self.rewards = []
        self.dones = []
        self.advantages = []
        self.returns = []

    def add(self, state, action, logprob, value):
        """
        Adds frame slice information to the buffer.

        Args:
            state: Normalized state list.
            action: Chosen action from frame.
            logprob: Probability that the action was the best choice.
            value: Estimated value of taken action.
        """
        self.states.append(state)
        self.actions.append(action)
        self.logprobs.append(logprob.item())
        self.values.append(value.item())
        self.rewards.append(None)
        self.dones.append(None)

    def set_reward(self, reward, done):
        """
        Sets the reward and dones record of the last item in their lists.

        Args:
            reward: Reward value of the buffer slice.
            done: Boolean flag determining if the round has ended.
        """
        self.rewards[-1] = reward
        self.dones[-1] = done

    def compute_gae(self, gamma, lam):
        """
        Computes the generalized advantage estimation.

        Args:
            gamma: Hyperparameter for GAE.
            lam: Hyperparameter for GAE
        """
        assert self.dones[-1]

        self.advantages = [0] * len(self)
        self.returns = [0] * len(self)
        gae = 0

        for i in range(len(self) - 1, -1, -1):
            next_value = 0 if self.dones[i] else self.values[i+1]
            delta = self.rewards[i] + gamma * next_value - self.values[i]
            gae = delta + gamma * lam * (0 if self.dones[i] else gae)
            self.advantages[i] = gae
            self.returns[i] = self.advantages[i] + self.values[i]

    def get_minibatches(self, minibatch_size, device):
        """
        Creates a shuffled batch of buffer slices.

        Args:
            minibatch_size: Hyperparameter controlling size of minibatch. \
            Can be adjusted in the user config.
            device: Device to load checkpoint to. Primarily GPU unless.

        Returns:
            Batch(): Batch containing a random slice of states, actions, \
            old_logprobs, advantages, and returns.
        """
        states = torch.stack(self.states).to(device)
        actions = torch.tensor(self.actions, dtype=torch.long, device=device)
        logprobs = torch.tensor(self.logprobs, dtype=torch.float32, device=device)
        advantages = torch.tensor(self.advantages, dtype=torch.float32, device=device)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        returns = torch.tensor(self.returns, dtype=torch.float32, device=device)

        n = len(self)

        indices = torch.randperm(n, device=device)

        for i in range(0, n, minibatch_size):
            b = indices[i:i + minibatch_size]
            yield Batch(
                states=states[b],
                actions=actions[b],
                old_logprobs=logprobs[b],
                advantages=advantages[b],
                returns=returns[b]
            )

    def __len__(self):
        """
        Returns:
            int: Length of buffer.
        """
        return len(self.states)

    def extend(self, other):
        """
        Extends class attribute lists.

        Args:
            other: RolloutBuffer object.
        """
        self.states.extend(other.states)
        self.actions.extend(other.actions)
        self.logprobs.extend(other.logprobs)
        self.advantages.extend(other.advantages)
        self.returns.extend(other.returns)