"""Makes sure that neither a test nor the recording reaches a network, not even on this machine."""
import socket
from typing import Any
from unittest import mock

from stand_ins import refuse_to_call

_connect = socket.socket.connect


def _only_files(connection: socket.socket, address: Any) -> None:
    """Sockets that are files stay open: processes talk to their own workers through them."""
    if isinstance(address, tuple):
        refuse_to_call(address)
    _connect(connection, address)


def closed() -> Any:
    """A patch for the time of one test."""
    return mock.patch.object(socket.socket, "connect", _only_files)


def close() -> None:
    """For good, in this process."""
    socket.socket.connect = _only_files
