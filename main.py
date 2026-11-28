import asyncio
import logging
import os

import typer
from typing_extensions import Annotated, Optional
from pyftg.utils.logging import DEBUG, set_logging

from src.files.session import run_session

app = typer.Typer()
log = logging.getLogger(__name__)

@app.command()
def start(
        name: Annotated[Optional[str], typer.Option(help="Your agent's name. Directs output to agent folder")] = None,
        games: Annotated[Optional[int], typer.Option(help="Number of Rounds")] = 1,
        export: Annotated[Optional[bool], typer.Option(help="Collect and Save Round Data to a csv file")] = False,
        learn: Annotated[Optional[bool], typer.Option(help="Trains agent's network")] = False,
        deterministic: Annotated[Optional[bool], typer.Option(help="Agent uses determined best move")] = False,
        nocuda: Annotated[Optional[bool], typer.Option(help="Disables GPU training")] = False,
        clients: Annotated[Optional[int], typer.Option(help="Number of parallel training clients (+1 validation client with --learn)")] = 1,
        mirror: Annotated[Optional[bool], typer.Option(help="Enables agent to train against itself")] = False):
    
    """
    Entry point to launch system. Controls variables through launch parameters.
    """
    if not name:
        raise typer.BadParameter("You must name your agent when launching. " \
                                 "Use the same name between sessions to continue training.", param_hint="--name")

    if learn and deterministic:
        raise typer.BadParameter("Cannot run with both the learn and deterministic parameters enabled")

    if clients < 1:
        raise typer.BadParameter("Minimum client count is 1")

    max_client_count = (os.cpu_count() or 2) // 2

    if mirror and learn:
        max_client_count -= 1
    
    max_client_count = max(1, max_client_count)

    if clients > max_client_count:   
        log.info(f"Your system supports a maximum of {max_client_count} clients. Setting client count to {max_client_count}")
        clients = max_client_count
    
    asyncio.run(run_session(name, games, export, learn, deterministic, nocuda, clients, mirror))

if __name__ == '__main__':
    set_logging(log_level=DEBUG)
    app()