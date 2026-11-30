import torch

class CheckpointManager():
    """
    Handles checkpoint operations for training agents. Creates and \
    loads latest checkpoints from given directory.

    Args:
        agent_folder: Agent directory to save checkpoints.
    """
    def __init__(self, agent_folder):
        self.agents_folder = agent_folder / "checkpoints"

    def _checkpoint_number(self, path):
        """
        Returns checkpoint number from given path.

        Args:
            path: Directory for an agents checkpoints.

        Returns:
            int: Checkpoint number.
        """
        return int(path.stem.split("_")[1])

    def load_latest_checkpoint(self, device):
        """
        Loads latest checkpoint from agent directory.

        Args:
            device: Device to load checkpoint to. Primarily GPU unless \
            the nocuda launch flag is set.

        Returns:
            torch.load: Contents of latest checkpoint package.
        """
        checkpoints = list(self.agents_folder.glob("ckpt_*.pt"))
        if not checkpoints:
            return None

        latest = max(checkpoints, key=self._checkpoint_number)
        return torch.load(latest, map_location=device)

    def create_new_checkpoint(self, update_count, round_count, network, optimizer, mirror):
        """
        Creates new checkpoint package.

        Args:
            update_count: Total amount of updates agent has received.
            round_count: Total number of rounds agent has trained.
            network: ActorCritic object containing neural network.
            optimizer: Adam optimizer for neural network training.
            mirror: Boolean flag representing self-play training status.
        """
        self.agents_folder.mkdir(parents=True, exist_ok=True)
        save_dict = {
            "network": network.state_dict(),
            "optimizer": optimizer.state_dict(),
            "update_count": update_count,
            "round_count": round_count,
            "is_mirror": mirror
        }

        f = self.agents_folder / f"ckpt_{update_count}.pt"
        torch.save(save_dict, f)