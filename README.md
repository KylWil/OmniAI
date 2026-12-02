# OmniAI

## Description

OmniAI is a training environment for the game DareFightingICE. It trains agents with reinforcement learning using the proximal policy optimization algorithm. The system handles both training and playing agents against themselves or the prepackaged DareFightingICE MctsAi23i agent. Learning stats and agent behavior are provided through TensorBoard graphs and raw round data exporting. Agent behavior modification can be achieved through modifying config.cfg. OmniAI aims to be a simple to install and use program through a one-click installation and descriptive launch commands.

## Getting Started

### Installation

1. Clone the project repo or download it from [GitHub](https://github.com/KylWil/OmniAI/archive/refs/heads/main.zip)
2. Navigate to the project folder and run the setup script associated with your operating system (setup-windows.bat or setup-linux.sh)

## Usage

### Launching the Program

From the project root, ensure that your terminal has activated the Python virtual environment
* Windows
  * ~/.venv/Scripts/activate
* Linux
  * source .venv/bin/activate

Launch the program from the program root with "python main.py"  
Use launch flags to change the behavior of the program

### Launch Flags

* --name: (REQUIRED) Name of your agent. Used to name agent directory and continue training between sessions. Ex. --name AwesomeAI
* --games: Declares how many games the system will play. Defaults to 1. Ex. --games 20
* --[export](#data-export): Exports frame data from each round played into a .csv file located in the agent's round_data directory. Defaults to False. Ex. --export
* --learn: Train's agent's neural network. Untrained networks will default to a fresh neural network. Runs clients in headless mode. Defaults to False. Ex. --learn
* --deterministic: (EXCLUSIVE WITH --learn) Instructs the agent to use strictly the best action instead of sampling top actions. Defaults to False. Ex. --deterministic
* --nocuda: Disables GPU training. Defaults to False. Ex. --nocuda
* --clients: Number of game clients the system will run in parallel. When learn is enabled, each client will contribute to the agent's learning. Number of additional clients is hard capped to 1 per 2 CPU cores or 1 per 2gb of available RAM, whichever is lower. Defaults to 1. Ex. --clients 10
* --mirror: Enables self-play training. The agent will compete against itself and both sides will contribute to training. When resuming training, mirror setting must match first session's setting. The system defaults to playing against DareFightingICE's prepackaged MctsAi23i. Defaults to False. Ex. --mirror
* --novalidate: Disables training validation client. Defaults to False. Ex. --novalidate

### Data Export

The export launch flag will save frame data from individual rounds in .csv format located in ~/agents/[youragent]/round_data. The file's first row contains descriptive headers, with each subsequent row being a set of raw data from a frame, in chronological order. This data can be processed to find insights in the agent's behavior.

### Example Usage

#### Training
* Run "python main.py --name AwesomeAI --learn --clients 5 --games 50"

#### Playing
* Run "python main.py --name AwesomeAI"

#### Observing Learning Stats
* Open the [tensorboard](#tensorboard) graphs

## TensorBoard

### Usage

From the project root folder, run "tensorboard --logdir=agents/[agentname]/tensorboard"  
The terminal will host a webpage for the graphs at http://localhost:6006/  
Smoothing scalar helps visualize average values from the graphs

### Cards

* entropy: Measures entropy generated from the PPO algorithm over time
* eval/hp_diff: Measures the health difference between the two characters at rounds end. Measurement taken from validation client
* eval/win: Measures the win rate of your agent. Measurement taken from validation client
* policy_loss: Measures the policy loss from the PPO algorithm over time
* round/hp_diff: Measures the health difference between the two character at rounds end. Measurement taken from training clients
* round/win: Measures the win rate of your agent. Measurement taken from training clients
* value_loss: Measures the value loss from the PPO algorithm over time

## Help

If the setup scripts fail, you can manually install the following requirements to install the program.

* Install JDK 21
* Setup a Python 3.12 virtual environment in the project folder
* Download DareFightingICE v7.1 and resource v7.1 found in External Dependencies
* Extract DareFightingICE into the project folder
* Extract resource into the DareFightingICE folder
* Modify the launch script in the DareFightingICE folder to include --headless-mode and --input-sync for training
* Install the packages found in the requirements.txt file found in the repo to your virtual environment
* Install the torch python package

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
