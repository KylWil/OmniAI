import torch

class CheckpointManager():
    def __init__(self, agent_folder):
        self.agents_folder = agent_folder / "checkpoints"

    def _checkpoint_number(self, path):
        return int(path.stem.split("_")[1])

    def load_latest_checkpoint(self, device):
        checkpoints = list(self.agents_folder.glob("ckpt_*.pt"))
        if not checkpoints:
            return None

        latest = max(checkpoints, key=self._checkpoint_number)
        return torch.load(latest, map_location=device)

    def create_new_checkpoint(self, update_count, round_count, network, optimizer, mirror):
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