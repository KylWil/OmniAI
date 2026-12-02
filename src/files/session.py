import asyncio
import logging
import os
from pathlib import Path

import torch
from pyftg.socket.aio.gateway import Gateway
from torch.utils import tensorboard

from src.files.client_manager import ClientManager
from src.files.data_center import DataCenter
from src.files.learner import Learner
from src.files.encoder import StateEncoder
from src.files.omni_ai import OmniAI
from src.files.actor_critic import ActorCritic
from src.files.buffer import RolloutBuffer
from src.files.checkpoint import CheckpointManager
from src.files.ppo import PPO
from src.vars.actions import ACTIONS_DIM
from src.vars.config import Config
from src.vars.state_parameters import STATE_DIM

log = logging.getLogger(__name__)

async def run_session(
                    agent_name: str,
                    games: int, 
                    export: bool,
                    learn: bool=False,
                    deterministic: bool=False,
                    nocuda=False,
                    clients=1,
                    mirror=False,
                    novalidate=False):
    """
    Temp

    Args:
        agent_name: Name of agent, controls storage directory.
        games: Number of games that the system will play.
        export: If True, exports round data to agents folder.
        learn: If True, trains agent's network and saves checkpoints to agents folder.
        deterministic: If True, instead of sampling, the agent uses the strict best action. \
        Exclusive with learn.
        nocuda: If True, disables GPU training.
        clients: Number of parallel training clients. Network trains off shared buffer.
        mirror: If True, enables agent to train against a copy of itself.
        novalidate: Disables validation client.
    """

    ###########################################################################
    # Initializes necessary variables and class objects
    device = torch.device('cuda' if torch.cuda.is_available() and not nocuda else 'cpu')
    network = ActorCritic(STATE_DIM, ACTIONS_DIM, device)
    cfg = Config()
    encoder = StateEncoder()
    validate = learn and not novalidate

    agent_root = Path(__file__).parent.parent.parent / "agents"
    agent_folder = agent_root / agent_name.lower().strip()

    checkpoint_manager = CheckpointManager(agent_folder)
    checkpoint = checkpoint_manager.load_latest_checkpoint(device)

    log_dir = agent_folder / "client_logs"
    log_dir.mkdir(exist_ok=True, parents=True)
    c_manager = ClientManager(learn, log_dir)

    opp_name = f"{agent_name}_2" if mirror else "MctsAi23i"

    host = os.environ.get("SERVER_HOST", "127.0.0.1")
    port_base = 31400
    port_range = list(range(clients))
    ports = [x + port_base for x in port_range]
    
    gateways = []
    buffers = []
    ppo = None
    tb_writer = None
    ###########################################################################

    # Warms up GPU library to avoid action delays during play
    network.act(torch.zeros(STATE_DIM))

    ###########################################################################
    # Creating gateways and buffers for each client
    for port in ports:
        gateways.append(Gateway(host, port))
        if learn:
            buffers.append(RolloutBuffer())
        else:
            buffers.append(None)
    ###########################################################################

    ###########################################################################
    # Existing checkpoint check
    # Additionally checks that mirror setting matches continued training
    if checkpoint is not None:
        if learn:
            cp_is_mirror = checkpoint["is_mirror"]
            mirror_match = (mirror and cp_is_mirror) or (not mirror and not cp_is_mirror)
            if not mirror_match:
                raise TypeError("Mirror launch parameter does not match trained agent's previous training")

        network.load_state_dict(checkpoint["network"])
        log.info(f"Checkpoint {checkpoint["update_count"]} loaded")
        update_counter = checkpoint.get("update_count", 0)
        round_counter = checkpoint.get("round_count", 0)
    else:
        update_counter = 0
        round_counter = 0
        log.info("No checkpoint found, using untrained network.")
    ###########################################################################

    log.info(f"Exporting data: {export}")

    ###########################################################################
    # Instantiating learning loop and tensorboard if the system is learning
    if learn:
        ppo = PPO(network, cfg)
        if checkpoint is not None:
            ppo.optimizer.load_state_dict(checkpoint["optimizer"])

        runs_folder = agent_folder / "tensorboard"
        runs_folder.mkdir(exist_ok=True, parents=True)
        tb_writer = tensorboard.SummaryWriter(runs_folder)
    ###########################################################################

    # Grouping objects shared by each client
    learner = Learner(ppo, network, update_counter, round_counter, tb_writer,
                      checkpoint_manager, cfg, encoder, mirror)

    ###########################################################################
    # Registers an AI controller and DataCenter to each gateway for primary and mirrored agents
    for i, gateway in enumerate(gateways):
        p1_dc = DataCenter(agent_folder, f"{ports[i]}_p1") if export else None
        p1_ai = OmniAI(learner, buffers[i], p1_dc, deterministic, port=ports[i], label=agent_name)
        gateway.register_ai(agent_name, p1_ai)

        if mirror:
            p2_buffer = RolloutBuffer() if learn else None
            p2_dc = DataCenter(agent_folder, f"{ports[i]}_p2") if export else None
            p2_ai = OmniAI(learner, p2_buffer, p2_dc, deterministic,
                           port=ports[i], label=opp_name, primary=False)
            gateway.register_ai(opp_name, p2_ai)
    ###########################################################################

    ###########################################################################
    # Creates a validation client when training, unless disabled with --novalidate
    if validate:
        validation_port = 31000
        validation_gate = Gateway(host, validation_port)
        validation_network = ActorCritic(STATE_DIM, ACTIONS_DIM, device)
        validation_ai = OmniAI(learner, None, None, deterministic=True,
                               port=validation_port, label="validation", eval_network=validation_network, validation=True)
        validation_gate.register_ai(agent_name, validation_ai)

        ports.append(validation_port)
    ###########################################################################

    validation_task = None

    ###########################################################################
    # Launching clients and connecting AI controllers. Kills clients on program exit
    try:
        c_manager.launch_clients(ports)
        if validate:
            validation_task = asyncio.create_task(
                _validation_loop(validation_gate, cfg, agent_name, c_manager, validation_port)
            )

        corouts = []
        for gateway in gateways:
            corouts.append(gateway.run_game([cfg.character_one, cfg.character_two],
                                            [agent_name, opp_name], game_number=games))
        await asyncio.gather(*corouts)

    finally:
        if validation_task is not None:
            validation_task.cancel()
        c_manager.close_clients()
        if learn:
            log.info("Saving final checkpoint")
            learner.create_checkpoint()
    ###########################################################################

async def _validation_loop(validation_gate, cfg, agent_name, c_manager, validation_port):
    """
    Launches asynchronous validation client loop.

    Args:
        validation_gate: Gateway object for validation client.
        cfg: Global config.
        agent_name: Name of primary agent.
        c_manager: Client manager, housing all active client processes.
        validation_port: Connection port for the validation client. 
    """

    while True:
        if c_manager.processes[validation_port].poll() is not None:
            log.warning("Validation client has exited. Stopping validation.")
            break

        try:
            await validation_gate.run_game([cfg.character_one, cfg.character_two], [agent_name, "MctsAi23i"], game_number=1)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("Validation crashed. Stopping validation.")
            break

        await asyncio.sleep(1)