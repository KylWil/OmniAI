class Reward():
    """
    Calculates the rewards for the system. Compares previous and current states
    health differences and tallies win, loss or tie to calculate rewards.

    Args:
        player_bool: Boolean of which side the main agent is playing.
        player_max_hp: Maximum health of the primary agent.
        opp_max_hp: Maximum health of the secondary agent.
        cfg: Global user config.
    """
    
    def __init__(self, player_bool, player_max_hp, opp_max_hp, cfg):
        self.player_bool = player_bool
        self.player_max_hp = player_max_hp
        self.opp_max_hp = opp_max_hp
        self.cfg = cfg

        self.previous_state = None

    def reset(self):
        """
        Resets reward system back to the beginning of a round.
        """
        self.previous_state = None

    def _snapshot(self, frame_data):
        """
        Snapshots frame data for primary and secondary agents.

        Args:
            frame_data: Object containing data for each agent.

        Returns:
            tuple(CharacterData, CharacterData): Primary and secondary agent CharacterData objects.
        """
        player_agent = frame_data.get_character(self.player_bool)
        opp_agent = frame_data.get_character(not self.player_bool)

        return player_agent, opp_agent

    def compute(self, frame_data):
        """
        Computes state-by-state reward based on agent health differential.

        Args:
            frame_data: FrameData object from client frame slice.

        Returns:
            int: Calculated reward based on health differential
        """
        player, opp = self._snapshot(frame_data)

        if self.previous_state is None:
            self.previous_state = [player, opp]
            return None

        prev_player = self.previous_state[0]
        prev_opp = self.previous_state[1]

        self.previous_state = [player, opp]

        taken = (player.hp - prev_player.hp) / self.player_max_hp
        dealt = (prev_opp.hp - opp.hp) / self.opp_max_hp

        return taken + dealt

    def compute_round_end(self, round_data):
        """
        Computes end of round reward based on health differential and game result.

        Args:
            round_data: RoundResult object containing round data.

        Returns:
            int: Calculated reward based on health differential and game result.
        """
        if self.previous_state is None:
            return None

        prev_player = self.previous_state[0]
        prev_opp = self.previous_state[1]

        player_index = 0 if self.player_bool else 1
        opp_index = 1 - player_index

        player_hp = round_data.remaining_hps[player_index]
        opp_hp = round_data.remaining_hps[opp_index]

        taken = (player_hp - prev_player.hp) / self.player_max_hp
        dealt = (prev_opp.hp - opp_hp) / self.opp_max_hp
        reward = (taken + dealt)*(self.cfg.round_end_scale)

        if player_hp > opp_hp:
            reward += 0.5*(self.cfg.win_scale)
        elif player_hp < opp_hp:
            reward -= 0.5*(self.cfg.loss_scale)
        else:
            reward -= 0.05

        return reward