import datetime

import pandas as pd

class DataCenter():
    """
    Export class that transforms CharacterData information into a CSV \
    stored in the agents directory.

    Args:
        agent_folder: Agent folder directory.
        label: Accompanying AI controller's label.
    """
    def __init__(self, agent_folder, label):
        self.char_history = []
        self.agent_folder = agent_folder
        self.label = label

    def add_char_data(self, char_data):
        """
        Appends char_data to class attribute list.

        Args:
            char_data: CharacterData object containing character information.
        """
        self.char_history.append(char_data)

    def export_data(self):
        """
        Exports class attributes to local data file -> agents/agentname/round_data.
        """
        now = datetime.datetime.now()
        file_prefix = now.strftime("%Y-%m-%d_%H-%M-%S")

        folder_path = self.agent_folder / "round_data"
        folder_path.mkdir(parents=True, exist_ok=True)

        file_name = f"{file_prefix}_{self.label}.csv"
        full_output_path = folder_path / file_name

        df = pd.DataFrame(self.char_history)
        df.to_csv(full_output_path, index=False, encoding="utf-8")

        self._flush_data()

    def _flush_data(self):
        """
        Helper function that empties local round data information.
        """
        self.char_history = []

