"""CLI package for GMM Manager.

The RPC client is also located in this package and is used by component CMMs.
Keep the Typer/Rich command application lazy so importing ``gmm.cli.client``
does not pull UI dependencies into a serving or controller process.
"""

from typing import Any

__all__ = ["app"]


def __getattr__(name: str) -> Any:
    if name != "app":
        raise AttributeError(name)
    from .main import app

    return app
