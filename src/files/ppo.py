import torch
import torch.nn as nn

class PPO():
    """
    Update's an agent's neural network utilizing the PPO algorithm.

    Args:
        network: ActorCritic object containing the agent's neural network.
        config: Global user config.
    """
    
    def __init__(self, network, config):
        self.network = network
        self.config = config
        self.optimizer = torch.optim.Adam(network.parameters(), lr=config.lr)

    def update(self, buffer):
        """
        Update's the agent's neural network with PPO.

        Trains for k epoch passes over the buffer arg in shuffled minibatches. Minimizes
        the clipped surrogate policy loss plus a weighted value loss, minus an entropy bonus.
        Gradients are clipped to a max gradient norm before each optimizer step.

        Args:
            buffer: Master RolloutBuffer object for the learning system.

        Returns:
            dict: Mean "policy_loss", "value_loss" and "entropy" across all minibatch updates.
        """
        policy_loss_list = []
        value_loss_list = []
        entropy_list = []

        for _ in range(self.config.k_epochs):
            for batch in buffer.get_minibatches(self.config.minibatch_size, self.network.device):
                ###############################################################
                # Minimizing the clipped surrogate policy loss
                logprobs, values, entropy = self.network.evaluate_actions(batch.states, batch.actions)

                ratio = torch.exp(logprobs - batch.old_logprobs)

                advantages = batch.advantages

                surr1 = ratio * advantages
                surr2 = torch.clamp(ratio, 1 - self.config.clip, 1 + self.config.clip) * advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                ###############################################################

                ###############################################################
                # Weighted value loss and minus entropy
                value_loss = nn.functional.mse_loss(values, batch.returns)

                entropy_bonus = entropy.mean()

                loss = (
                    policy_loss
                    + self.config.value_coef * value_loss
                    - self.config.entropy_coef * entropy_bonus
                )
                ###############################################################

                ###############################################################
                # Gradients clipped to max_grad_norm before each optimizer step
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), self.config.max_grad_norm)
                self.optimizer.step()
                ###############################################################

                policy_loss_list.append(policy_loss.item())
                value_loss_list.append(value_loss.item())
                entropy_list.append(entropy_bonus.item())

        return {
            "policy_loss": (sum(policy_loss_list) / len(policy_loss_list)),
            "value_loss": (sum(value_loss_list) / len(value_loss_list)),
            "entropy": (sum(entropy_list) / len(entropy_list))
        }