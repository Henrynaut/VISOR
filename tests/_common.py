"""Shared helpers for the VISOR test suite (stdlib unittest; run from anywhere)."""

import json
import socket
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PY = sys.executable
SCHEMAS = REPO / "visor_modules" / "bridges" / "schemas"

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def load_example(name: str) -> dict:
    with open(SCHEMAS / f"{name}.example.json", encoding="utf-8") as f:
        return json.load(f)


def shape(o):
    """Recursive key structure: dicts keep keys (in order), lists collapse to their first element's shape."""
    if isinstance(o, dict):
        return {k: shape(v) for k, v in o.items()}
    if isinstance(o, list):
        return [shape(o[0])] if o and isinstance(o[0], (dict, list)) else ("list", len(o))
    return type(o).__name__


def free_udp_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def run_visor(*args, timeout=300, **kw) -> subprocess.CompletedProcess:
    """Run ``python visor.py <args>`` from the repo root."""
    return subprocess.run([PY, "visor.py", *map(str, args)], cwd=REPO, capture_output=True,
                          text=True, timeout=timeout, **kw)
