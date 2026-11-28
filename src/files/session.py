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
                    mirror=False):
    """
    Builds connection and gameplay information and runs a match.
    Requires DareFightingICE to be ran in pyftg mode.

    Args:
    p1: Name of player 1 agent
    p2: Name of player 2 agent
    game_num: Number of matches to play
    savedata: Flag for exporting match information for player 1 to a CSV
    randomaction: Instructs the agent to use random actions
    learn: Flags the system to train the agent
    cuda: Use GPU for training
    character: Character to train the agent on
    """
    device = torch.device('cuda' if torch.cuda.is_available() and not nocuda else 'cpu')
    network = ActorCritic(STATE_DIM, ACTIONS_DIM, device)
    cfg = Config()
    encoder = StateEncoder()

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

    # Warms up GPU library to avoid action delays during play
    network.act(torch.zeros(STATE_DIM))

    for port in ports:
        gateways.append(Gateway(host, port))
        if learn:
            buffers.append(RolloutBuffer())
        else:
            buffers.append(None)

    if checkpoint is not None:
        if learn:
            cp_is_mirror = checkpoint["is_mirror"]
            mirror_match = (mirror and cp_is_mirror) or (not mirror and not cp_is_mirror)
            if not mirror_match:
                raise TypeError("Mirror launch parameter does not match trained agent's previous training")

        network.load_state_dict(checkpoint["network"])
        log.info(f"Checkpoint {checkpoint["update_count"]} loaded")
    else:
        log.info("No checkpoint found, using untrained network.")

    if checkpoint:
        update_counter = checkpoint.get("update_count", 0)
        round_counter = checkpoint.get("round_count", 0)
    else:
        update_counter = 0
        round_counter = 0

    if learn:
        ppo = PPO(network, cfg)
        if checkpoint is not None:
            ppo.optimizer.load_state_dict(checkpoint["optimizer"])

        runs_folder = agent_folder / "tensorboard"
        runs_folder.mkdir(exist_ok=True, parents=True)
        tb_writer = tensorboard.SummaryWriter(runs_folder)

    learner = Learner(ppo, network, update_counter, round_counter, tb_writer,
                      checkpoint_manager, cfg, encoder, mirror)

    for i, gateway in enumerate(gateways):
        p1_dc = DataCenter(agent_folder, f"{ports[i]}_p1") if export else None
        p1_ai = OmniAI(learner, buffers[i], export, p1_dc, deterministic, port=ports[i], label=agent_name)
        gateway.register_ai(agent_name, p1_ai)

        if mirror:
            p2_buffer = RolloutBuffer() if learn else None
            p2_dc = DataCenter(agent_folder, f"{ports[i]}_p2") if export else None
            p2_ai = OmniAI(learner, p2_buffer, export, p2_dc, deterministic, port=ports[i], label=opp_name)
            gateway.register_ai(opp_name, p2_ai)

    if mirror and learn:
        validation_port = 31000
        validation_gate = Gateway(host, validation_port)
        validation_network = ActorCritic(STATE_DIM, ACTIONS_DIM, device)
        validation_ai = OmniAI(learner, None, False, None, deterministic=True, port=validation_port, label=agent_name, eval_network=validation_network)
        validation_gate.register_ai(agent_name, validation_ai)

        ports.append(validation_port)

    validation_task = None

    try:
        c_manager.launch_clients(ports)

        if mirror and learn:
            validation_task = asyncio.create_task(
                validation_loop(validation_gate, cfg, agent_name, c_manager, validation_port)
            )

        corouts = []

        for gateway in gateways:
            corouts.append(gateway.run_game([cfg.character_one, cfg.character_two], [agent_name, opp_name], game_number=games))

        await asyncio.gather(*corouts)

    finally:
        if validation_task is not None:
            validation_task.cancel()
        c_manager.close_clients()
        if learn:
            log.info("Saving final checkpoint")
            learner.create_checkpoint()

async def validation_loop(validation_gate, cfg, p1, c_manager, validation_port):
    while True:
        if c_manager.processes[validation_port].poll() is not None:
            log.warning("Validation client has exited. Stopping validation.")
            break

        try:
            await validation_gate.run_game([cfg.character_one, cfg.character_two], [p1, "MctsAi23i"], game_number=1)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("Validation crashed. Stopping validation.")
            break

        await asyncio.sleep(1)