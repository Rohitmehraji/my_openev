"""
server/app.py — FastAPI HTTP server for the Medical Triage RL Environment.
Follows OpenEnv's create_app pattern.
"""
from __future__ import annotations

# Dual-import pattern required by OpenEnv (in-repo vs Docker)
try:
    from ..models import TriageAction, TriageObservation
    from .environment import MedicalTriageEnvironment
except ImportError:
    from models import TriageAction, TriageObservation
    from server.environment import MedicalTriageEnvironment

from openenv.core.env_server import create_app   # type: ignore

app = create_app(
    MedicalTriageEnvironment,
    TriageAction,
    TriageObservation,
    env_name="medical-triage-env",
)
