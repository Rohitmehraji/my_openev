"""
client.py — Python client for the Medical Triage RL Environment.
Compatible with both async and sync usage patterns.
"""
from __future__ import annotations

try:
    from openenv.core.env_client import EnvClient  # type: ignore
    from .models import TriageAction, TriageObservation
except ImportError:
    from openenv.core.env_client import EnvClient   # type: ignore
    from models import TriageAction, TriageObservation


class MedicalTriageEnv(EnvClient):
    """
    Client for the Medical Triage OpenEnv environment.

    Usage (async):
        async with MedicalTriageEnv(base_url="http://localhost:7860") as env:
            obs = await env.reset()
            action = TriageAction(priority_level=1, department_routing="ICU",
                                  recommended_action="Immediate IV access, blood cultures, broad-spectrum antibiotics")
            result = await env.step(action)

    Usage (sync):
        with MedicalTriageEnv(base_url="http://localhost:7860").sync() as env:
            obs = env.reset()
            result = env.step(action)
    """

    action_type = TriageAction
    observation_type = TriageObservation
