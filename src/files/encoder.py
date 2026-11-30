import torch

from src.vars import state_parameters as param

class StateEncoder():
    """
    Encodes state values from a frame. Values controlled by parameters.py
    file variables. Flat values are normalized on a 0 to 1 scale. 
    Boolean values are normalized to 0 and 1. Categorical values are
    appended as a binary list with at most one 1 value.
    """
    def __init__(self):
        pass

    def _norm_minmax(self, value, minval, maxval):
        """
        Normalizes numerical values to a 0-1 scale.

        Args:
            value: Value to be normalized.
            minval: Minimum possible value for value arg.
            maxval: Maximum possible value for value arg.

        Returns:
            float: Normalized value.
        """
        return (value - minval) / (maxval - minval)

    def _norm_bool(self, value: bool):
        """
        Converts boolean values to floats 0 or 1.

        Args:
            value: Boolean value to be converted.

        Returns:
            float: Float version of boolean value arg.
        """
        return float(value)

    def _norm_onehot(self, value, num_classes):
        """
        Normalizes categorical data into a list of zeroes with exactly one 1
        to represent the category selection, i.e. [0,0,0,0,1].

        Args:
            value: Index of a list to represent the categorical value.
            num_classes: Number of items in the categorical list.

        Returns:
            list[int]: Zeroed list with a 1 in the value's categorical index.
        """
        vec = [0] * num_classes
        vec[value] = 1.0
        return vec

    def _normalize_data(self, data, schema):
        """
        Helper for normalizing and returning a set of character data.

        Args:
            data: CharacterData object containing state information for \
            a character at a given frame.
            schema: List of tuples acting as a schematic for what data \
            to normalize. Example tuple: ("hp", "minmax", {"minval":0, "maxval":400})

        Returns:
            list[float]: Normalized list of state data.
        """
        params = []
        for field, method, kwargs in schema:
            value = data[field]
            if method == "minmax":
                params.append(self._norm_minmax(value, **kwargs))
            elif method == "bool":
                params.append(self._norm_bool(value))
            elif method == "onehot":
                params.extend(self._norm_onehot(value, **kwargs))
        return params

    def encode(self, frame_data, player_index):
        """
        Normalizes game state values. Changing the order or content of this class
        WILL disable training of an existing model. Updates should be only made for new models.

        Args:
            frame_data: FrameData object containing state information from a single frame.
            player_index: int flag to determine position. 0 = Primary (Left), 1 = Secondary (Right)

        Returns:
            torch.tensor: Tensor of the state array, ready to be fed through the network.
        """
        # Do not change order or content of normalization if you intend to continue training of an existing model.

        self_data = frame_data.character_data[player_index].to_dict()
        opp_data = frame_data.character_data[1 - player_index].to_dict()
        frame_data = frame_data.to_dict()
        state_array = []

        # Primary Agent State
        attack_dict = self_data["attack_data"]
        state_array.extend(self._normalize_data(self_data, param.CHAR_PARAMS))
        state_array.extend(self._normalize_data(attack_dict, param.ATTACK_PARAMS))
        state_array.extend(self._normalize_data(attack_dict["current_hit_area"], param.HIT_AREA_PARAMS))

        # Opposing Agent State
        attack_dict = opp_data["attack_data"]
        state_array.extend(self._normalize_data(opp_data, param.CHAR_PARAMS))
        state_array.extend(self._normalize_data(attack_dict, param.ATTACK_PARAMS))
        state_array.extend(self._normalize_data(attack_dict["current_hit_area"], param.HIT_AREA_PARAMS))

        # Game State
        state_array.extend(self._normalize_data(frame_data, param.GAME_PARAMS))

        return torch.tensor(state_array, dtype=torch.float32)