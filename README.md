# OmniAI

## Description

OmniAI is a training environment for the game DareFightingICE. It offers a Proximal Policy Optimization (PPO) reinforcement learning (RL) training algorithm, state data CSV exporting, and training data tracking and analysis.

## Getting Started

### Installing

1. Clone the project repo or download it from [GitHub](https://github.com/KylWil/OmniAI/archive/refs/heads/main.zip)
2. Navigate to the project folder and run the setup script associated with your operating system (setup-windows.bat or setup-linux.sh)

## Executing program

### Training an agent

1. Open a terminal and navigate to the OmniAI project folder
2. Launch the game client located at ~/OmniAI/FightingICE7.1/run-YOUROS-headless(.bat for windows, .sh for linux)
3. Open a terminal and navigate to the OmniAI project folder
4. Ensure the virtual environment is activated. (./.venv/Scripts/activate.ps1 for windows // source .venv/bin/activate for linux)
5. Run the command: python main.py --learn --games x (where x is the desired amount of games to train for)

### Playing an agent

1. Open a terminal and navigate to the OmniAI project folder
2. Launch the game client located at ~/OmniAI/FightingICE7.1/run-YOUROS(.bat for windows, .sh for linux)
3. Open a terminal and navigate to the OmniAI project folder
4. Ensure the virtual environment is activated. (./.venv/Scripts/activate.ps1 for windows // source .venv/bin/activate for linux)
5. Run the command: python main.py --games x (where x is the desired amount of games to play)

\*\*Optional tags include:
* --savedata: Saves a csv of frame-by-frame character data to /OmniAI/reports/ each round
* --deterministic: Tells agent to use strictly best move instead of sampling (EXCLUSIVE WITH --learn)
* --nocuda: Disables GPU utilization

## Help

If the setup scripts fail, you can manually install the following requirements to install the program.

* Install JDK 21
* Setup a Python 3.12 virtual environment in the project folder
* Download DareFightingICE v7.1 and resource v7.1 found in External Dependencies
* Extract DareFightingICE into the project folder
* Extract resource into the DareFightingICE folder
* Modify the launch script in the DareFightingICE folder to include --headless-mode and --input-sync for training
* Install the packages found in the requirements.txt file found in the repo to your virtual environment

Contact me [@KylWil](https://github.com/KylWil) if you have any further questions.

## Dependencies

### External

* [DareFightingICE v7.1](https://github.com/TeamFightingICE/FightingICE/releases/tag/v7.1)
* [JDK 21](https://www.oracle.com/java/technologies/downloads/#java21)
* [Python v3.12.13](https://www.python.org/downloads/release/python-31213/)

### Python Packages

- absl-py v.2.5.1
- annotated-doc v.0.0.5
- colorama v.0.4.6
- filelock v.4.2.4
- fsspec v.2026.9.0
- grpcio v.1.62.3
- grpcio-tools v.1.62.3
- Jinja2 v.3.1.6
- Markdown v.3.11.2
- markdown-it-py v.4.2.0
- MarkupSafe v.3.0.4
- mdurl v.0.1.2
- mpmath v.1.3.0
- networkx v.3.7
- numpy v.2.5.4
- packaging v.26.3
- pandas v.3.1.0
- pillow v.13.0.0
- protobuf v.4.25.9
- psutil v.7.2.2
- pyftg v.2.3
- Pygments v.2.21.0
- python-dateutil v.3.0.0
- rich v.15.0.0
- setuptools v.80.9.0
- shellingham v.1.5.4
- six v.1.17.0
- sympy v.1.14.0
- tensorboard v.2.20.0
- tensorboard-data-server v.0.7.2
- typer v.0.27.3
- typing_extensions v.4.16.0
- tzdata v.2026.5
- Werkzeug v.3.1.9

## Authors

[@KylWil](https://github.com/KylWil)

## License

This project is open source and covered under the MIT open-source license. See LICENSE for more details.

## Acknowledgments

* [OpenAI Five](https://openai.com/index/openai-five/)
* [FightingICE team from Ritsumeikan University](https://www.ice.ci.ritsumei.ac.jp/~ftgaic/)
* [DareFightingICE](https://github.com/TeamFightingICE)
* [BlindAI](https://github.com/TeamFightingICE/BlindAI)
* [README-Template](https://gist.github.com/DomPizzie/7a5ff55ffa9081f2de27c315f5018afc)
