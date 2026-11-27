import logging

from pyftg import (AIInterface, GameData, FrameData, ScreenData, 
                   AudioData, Key, RoundResult, CommandCenter,)

from src.files.rewards import Reward
from src.vars.actions import ACTIONS

log = logging.getLogger(__name__)

class OmniAI(AIInterface):
    """
    Primary bridge between DareFightingICE client and learning environment.
    Called by pyftg's Gateway class every frame to get updated state information and
    deliver a response.

    Args:
    AIInterface: Interface class being inherited from pyftg
    """
    def __init__(self, learner, buffer, exportcsv, data_center, deterministic, port, label="OmniAI", eval_network=None):
        super().__init__()

        self.learner = learner
        self.buffer = buffer
        self.exportcsv = exportcsv
        self.deterministic = deterministic
        self.port = port
        self.data_center = data_center
        self.label = label
        self.eval_network = eval_network

        self.game_counter = 1
        self.blind = True

    def name(self) -> str:
        return self.label

    def is_blind(self) -> bool:
        return self.blind

    def initialize(self, game_data: GameData, player_number: bool):
        log.info(f"{self.port} controller starting..")
        self.cc = CommandCenter()
        self.game_data = game_data
        self.key = Key()
        self.player_num = player_number

        if player_number:
            self.player_index = 0
            self.opp_index = 1
        else:
            self.player_index = 1
            self.opp_index = 0

        player_max_hp = game_data.max_hps[self.player_index]
        opp_max_hp = game_data.max_hps[self.opp_index]

        self.reward = Reward(self.player_num, player_max_hp, opp_max_hp, self.learner.cfg)
        log.info(f"{self.port} exporting daata: {self.exportcsv}")
        self._take_snapshot()

    def get_non_delay_frame_data(self, frame_data: FrameData):
        self.nd_frame_data = frame_data

    def get_information(self, frame_data: FrameData, is_control: bool):
        self.frame_data = frame_data
        self.cc.set_frame_data(frame_data, self.player_num)
        self.is_control = is_control

    def get_screen_data(self, screen_data: ScreenData):
        pass

    def get_audio_data(self, audio_data: AudioData):
        pass

    def processing(self):
        if self.frame_data.empty_flag or self.frame_data.current_frame_number <= 0:
            return

        if self.exportcsv:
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

            if self.eval_network is not None:
                index, logprob, value = self.eval_network.act(state=state, deterministic=self.deterministic)

            else:
                with self.learner.lock:
                    index, logprob, value = self.learner.network.act(state=state, deterministic=self.deterministic)

            if self.buffer is not None:
                self.buffer.add(state, index, logprob, value)

            self.cc.command_call(ACTIONS[index])

    def input(self) -> Key:
        return self.key

    def round_end(self, round_result: RoundResult):
        round_end_reward = self.reward.compute_round_end(round_result)
        if round_end_reward is not None:
            if self.buffer is not None:
                self.buffer.set_reward(round_end_reward, True)
            log.info(f"{self.port} round end reward: {round_end_reward}")

        player_hp = round_result.remaining_hps[self.player_index]
        opp_hp = round_result.remaining_hps[self.opp_index]

        if self.eval_network is not None:
            self.learner.log_validation(player_hp, opp_hp, self.snapshot_step)
        elif self.player_index == 0:
            self.learner.log_round(player_hp, opp_hp)

        if self.buffer is not None:
            if len(self.buffer) > 0:
                self.buffer.compute_gae(self.learner.cfg.gamma, self.learner.cfg.lam)
                self.learner.submit(self.buffer)
                self.buffer.clear()   
                
        self.reward.reset()
        log.info(f"{self.port} end of round: {round_result}")

        if self.exportcsv:
            date = self.data_center.export_data()

        self._take_snapshot()

    def game_end(self):
        log.info(f"{self.port} end of game: {self.game_counter}")
        self.game_counter += 1

    def close(self):
        pass

    def _take_snapshot(self):
        if self.eval_network is not None:
            self.snapshot_step = self.learner.snapshot(self.eval_network)