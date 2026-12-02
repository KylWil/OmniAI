import logging

from pyftg import (AIInterface, GameData, FrameData, ScreenData, 
                   AudioData, Key, RoundResult, CommandCenter)

from src.files.rewards import Reward
from src.vars.actions import ACTIONS

log = logging.getLogger(__name__)

class OmniAI(AIInterface):
    """
    Primary bridge between DareFightingICE client and learning environment.
    Called by pyftg's Gateway class every frame to get updated state information and
    deliver a response. Inherits AIInterface to communicate with Gateway.

    Args:
        learner: Learner class object, holds shared variables and class objects.
        buffer: Frame buffer, individual to each AI controller.
        data_center: DataCenter object, controls round data export.
        deterministic: If True, instructs the agent to use the strictly best action.
        port: Associated client connection port.
        label: Custom string to name the AI controller.
        eval_network: ActorCritic object used for validation clients only.
        primary: Flags the class as a primary agent, enabling primary logging.
        validation: Flags the class as a validation agent.
    """

    def __init__(self,
                 learner,
                 buffer,
                 data_center,
                 deterministic,
                 port,
                 label="OmniAI",
                 eval_network=None,
                 primary=True,
                 validation=False):
        super().__init__()

        self.learner = learner
        self.buffer = buffer
        self.deterministic = deterministic
        self.port = port
        self.data_center = data_center
        self.label = label
        self.eval_network = eval_network
        self.primary = primary
        self.validation = validation

        self.game_counter = 1

    def name(self) -> str:
        """
        Returns:
            str: Label of controller
        """
        return self.label

    def is_blind(self) -> bool:
        """
        Returns:
            bool: Blind flag
        """
        return False 

    def initialize(self, game_data: GameData, player_number: bool):
        """
        Sets initial variables and declares initial class objects for
        a game's start.

        Args:
            game_data: GameData object with game information from client.
            player_number: Flag to determine if the agent is primary or secondary.
        """
        if self.primary:
            log.info(f"{self.port} {self.label} controller starting..")

        self.cc = CommandCenter()
        self.key = Key()
        self.player_num = player_number

        self.player_index = 0 if player_number else 1
        self.opp_index = 1 - self.player_index

        player_max_hp = game_data.max_hps[self.player_index]
        opp_max_hp = game_data.max_hps[self.opp_index]

        self.reward = Reward(self.player_num, player_max_hp, opp_max_hp, self.learner.cfg)

        self._take_snapshot()

    def get_information(self, frame_data: FrameData, is_control: bool):
        """
        Called to provide the AI controller with frame data.

        Args:
            frame_data: FrameData object carrying information from the game frame.
            is_control: Unused
        """
        self.frame_data = frame_data
        self.cc.set_frame_data(frame_data, self.player_num) 

    def processing(self):
        """
        Encodes a game frame and receives back an action from the neural network.
        Sets action for the Gateway to call.
        """
        if self.frame_data.empty_flag or self.frame_data.current_frame_number <= 0:
            return

        if self.data_center is not None:
            self.data_center.add_char_data(char_data = self.frame_data.get_character(self.player_num))

        state = self.learner.encoder.encode(self.frame_data, self.player_index)

        if self.cc.get_skill_flag():
            self.key = self.cc.get_skill_key()
        else:
            self.key.empty()
            self.cc.skill_cancel()

            reward = self.reward.compute(self.frame_data)

            if self.buffer is not None and reward is not None:
                self.buffer.set_reward(reward, False)

            # Validation client network snapshot
            if self.eval_network is not None:
                index, logprob, value = self.eval_network.act(state=state, deterministic=self.deterministic)

            # Learning client network
            else:
                with self.learner.lock:
                    index, logprob, value = self.learner.network.act(state=state, deterministic=self.deterministic)

            if self.buffer is not None:
                self.buffer.add(state, index, logprob, value)

            # Sets AI controller's next action
            self.cc.command_call(ACTIONS[index])

    def input(self) -> Key:
        """
        Returns:
            Key: Key object containing controller's current action.
        """
        return self.key

    def round_end(self, round_result: RoundResult):
        """
        Logs round's end information. Computes end of round reward. Computes generalized
        advantage estimation. Empties controller learning buffer into master buffer.

        Args:
            round_result: RoundResult object containing the result of a round played.
        """
        if self.primary and not self.validation:
            log.info(f"{self.port} {self.label} end of round: {round_result.current_round}")
            log.info(f"{self.port} {self.label} {round_result}")

        round_end_reward = self.reward.compute_round_end(round_result)
        if round_end_reward is not None:
            if self.buffer is not None:
                self.buffer.set_reward(round_end_reward, True)

            if self.primary and not self.validation:
                log.info(f"{self.port} {self.label} round end reward: {round_end_reward}")

        player_hp = round_result.remaining_hps[self.player_index]
        opp_hp = round_result.remaining_hps[self.opp_index]

        if self.eval_network is not None:
            self.learner.log_validation(player_hp, opp_hp, self.snapshot_step)
        elif self.player_index == 0:
            self.learner.log_round(player_hp, opp_hp)

        # Computes advantage and empties buffer into master buffer
        if self.buffer is not None:
            if len(self.buffer) > 0:
                self.buffer.compute_gae(self.learner.cfg.gamma, self.learner.cfg.lam)
                self.learner.submit(self.buffer)
                self.buffer.clear()   
                
        self.reward.reset()

        if self.data_center is not None:
            self.data_center.export_data()

        self._take_snapshot()

    def game_end(self):
        """
        Logs the game's end. Increment's game counter.
        """
        if self.primary:
            log.info(f"{self.port} {self.label} end of game: {self.game_counter}")
        self.game_counter += 1

    def _take_snapshot(self):
        """
        Snapshots current network state. Saves snapshot as attribute.
        """
        if self.eval_network is not None:
            self.snapshot_step = self.learner.snapshot(self.eval_network)

    def get_screen_data(self, screen_data: ScreenData):
            """
            Unused.
            """
            pass
    
    def get_audio_data(self, audio_data: AudioData):
            """
            Unused.
            """
            pass

    def close(self):
            """
            Unused.
            """
            pass

    def get_non_delay_frame_data(self, frame_data: FrameData):
            """
            Unused.
            """
            pass