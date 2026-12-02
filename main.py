import asyncio
import logging
import os

import psutil
import typer
from typing_extensions import Annotated, Optional
from pyftg.utils.logging import DEBUG, set_logging

from src.files.session import run_session

app = typer.Typer()
log = logging.getLogger(__name__)
MEM_PER_CLIENT = (2 * 1024**3)

@app.command()
def start(
        name: Annotated[Optional[str], typer.Option(help="Your agent's name. Directs output to agent folder")] = None,
        games: Annotated[Optional[int], typer.Option(help="Number of games to be played")] = 1,
        export: Annotated[Optional[bool], typer.Option(help="Save round data to agents/name/round_data")] = False,
        learn: Annotated[Optional[bool], typer.Option(help="Trains agent's network")] = False,
        deterministic: Annotated[Optional[bool], typer.Option(help="Agent uses determined best move")] = False,
        nocuda: Annotated[Optional[bool], typer.Option(help="Disables GPU training")] = False,
        clients: Annotated[Optional[int], typer.Option(help="Number of parallel training clients")] = 1,
        mirror: Annotated[Optional[bool], typer.Option(help="Enables agent to train against itself")] = False,
        novalidate: Annotated[Optional[bool], typer.Option(help="Disables validation client")] = False):
    """
    Entry point to launch system. Controls variables through launch parameters.
    """

    ###########################################################################
    # Parameter compatibility checks
    if not name:
        raise typer.BadParameter(
            "You must name your agent when launching. " \
            "Use the same name between sessions to continue training.", 
            param_hint="--name")

    if learn and deterministic:
        raise typer.BadParameter("Cannot run with both the learn and deterministic parameters enabled")

    if clients < 1:
        raise typer.BadParameter("Minimum client count is 1")
    ###########################################################################

    ###########################################################################
    # CPU and Memory checks
    # Maximum one client per two cores
    # Maximum one client per two gb of currently available memory
    available_mem = psutil.virtual_memory().available
    cpu_count = os.cpu_count()
    
    cpu_max_client_count = (cpu_count or 2) // 2
    mem_max_client_count = available_mem // MEM_PER_CLIENT

    # Clearing a client spot for the validation client
    if learn and not novalidate:
        cpu_max_client_count -= 1
        mem_max_client_count -= 1
    
    cpu_max_client_count = max(1, cpu_max_client_count)
    mem_max_client_count = max(1, mem_max_client_count)

    max_client_count = min(cpu_max_client_count, mem_max_client_count)

    if clients > max_client_count:   
        log.info(f"Your system supports a maximum of {max_client_count} clients.")
        log.info(f"Setting client count to {max_client_count}. Check README for information on client caps.")

        clients = max_client_count
    ###########################################################################
    
    asyncio.run(run_session(name, games, export, learn, deterministic, nocuda, clients, mirror, novalidate))

if __name__ == '__main__':
    set_logging(log_level=DEBUG)
    app()