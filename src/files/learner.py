import logging
import threading

from src.files.buffer import RolloutBuffer

log = logging.getLogger(__name__)

class Learner():
    """
    Purposed with grouping all variables and class objects shared by OmniAI
    AI controllers.

    Args:
        ppo: PPO object responsible for updating the neural network.
        network: The neural network for the primary agent.
        update_counter: Neural network's update count.
        round_counter: Neural network's round's played count.
        tb_writer: SummaryWriter object for writing to TensorBoard.
        checkpoint_manager: CheckpointManager object for handling, loading, \
        and creating checkpoints.
        cfg: Global user config.
        encoder: StateEncoder object responsible for translating game state \
        to be fed into the network.
        mirror: Boolean flag to determine if the system is training with self-play.
    """
    def __init__(self, ppo, network, update_counter, 
                 round_counter, tb_writer, checkpoint_manager, cfg, encoder, mirror):
        self.ppo = ppo
        self.network = network
        self.update_counter = update_counter
        self.round_counter = round_counter
        self.tb_writer = tb_writer
        self.checkpoint_manager = checkpoint_manager
        self.cfg = cfg
        self.encoder = encoder
        self.mirror = mirror

        self.buffer = RolloutBuffer()
        self.lock = threading.Lock()

    def submit(self, buffer):
        """
        Appends buffer arg to master learning buffer. Triggers training
        from master buffer if exceeding buffer cap. Writes learning stats
        to TensorBoard graphs if training.

        Args:
            buffer: RolloutBuffer object containing a batch of frame slices to \
            train on.
        """
        self.buffer.extend(buffer)

        if len(self.buffer) < self.cfg.n_steps:
            return

        with self.lock:
            learning_stats = self.ppo.update(self.buffer)

            self.update_counter += 1

        for key, value in learning_stats.items():
            self.tb_writer.add_scalar(key, value, self.update_counter)
        self.tb_writer.flush()

        self.buffer.clear()
        log.info("Network Updated")

        if self.update_counter % self.cfg.checkpoint_every == 0:
            self.create_checkpoint()
            log.info("Checkpoint %s saved", self.update_counter)

    def create_checkpoint(self):
        """
        Creates a new checkpoint with the CheckpointManager attribute.
        """
        self.checkpoint_manager.create_new_checkpoint(self.update_counter,
                                                      self.round_counter,
                                                      self.network,
                                                      self.ppo.optimizer,
                                                      self.mirror)

    def log_round(self, player_hp, opp_hp):
        """
        Writes round information to TensorBoard graphs.

        Args:
            player_hp: Primary agent's health at end of round.
            opp_hp: Secondary agent's health at end of round.
        """
        if self.tb_writer is None:
            return
        
        self.round_counter += 1
        self.tb_writer.add_scalar("round/win", 1 if player_hp > opp_hp else 0, self.round_counter)
        self.tb_writer.add_scalar("round/hp_diff", player_hp - opp_hp, self.round_counter)
        self.tb_writer.flush()

    def log_validation(self, player_hp, opp_hp, step):
        """
        Writes evaluation information to TensorBoard graphs. Used for validation
        client.
        """
        if self.tb_writer is None:
            return

        self.tb_writer.add_scalar("eval/win", 1 if player_hp > opp_hp else 0, step)
        self.tb_writer.add_scalar("eval/hp_diff", player_hp - opp_hp, step)
        self.tb_writer.flush()

    def snapshot(self, target):
        """
        Loads snapshot of current network into target arg.

        Args:
            target: ActorCritic object used for validation.

        Returns:
            int: Current update counter of network.
        """
        with self.lock:
            target.load_state_dict(self.network.state_dict())

            return self.update_counter