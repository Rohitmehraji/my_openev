"""
models.py — Typed Pydantic models for the Medical Triage RL Environment.
"""
from __future__ import annotations
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


# ── Action ──────────────────────────────────────────────────────────────────

class TriageAction(BaseModel):
    """Action taken by the agent during triage."""
    priority_level: int = Field(
        ...,
        ge=1,
        le=5,
        description=(
            "Urgency priority assigned by the agent: "
            "1=Immediate (life-threatening), 2=Urgent, 3=Less-Urgent, "
            "4=Non-Urgent, 5=Dismiss/Refer"
        ),
    )
    department_routing: str = Field(
        ...,
        description=(
            "Target department. One of: 'ICU', 'Emergency', 'Surgery', "
            "'Cardiology', 'Neurology', 'General', 'Pediatrics', 'Psychiatry', "
            "'Discharge'"
        ),
    )
    recommended_action: str = Field(
        ...,
        description="Free-text clinical action recommendation (max 200 chars).",
        max_length=200,
    )


# ── Observation ──────────────────────────────────────────────────────────────

class PatientVitals(BaseModel):
    heart_rate: int          # bpm
    systolic_bp: int         # mmHg
    diastolic_bp: int        # mmHg
    temperature: float       # °C
    spo2: int                # %
    respiratory_rate: int    # breaths/min
    pain_score: int          # 0–10


class TriageObservation(BaseModel):
    """Observation returned to the agent after each step."""
    patient_id: str
    age: int
    sex: str                          # 'M' | 'F'
    chief_complaint: str
    vitals: PatientVitals
    history: List[str]                # brief medical history bullets
    allergies: List[str]
    current_medications: List[str]
    task_id: str
    task_description: str
    step_count: int
    done: bool
    reward: float
    feedback: str                     # grader feedback on last action
    score: float                      # cumulative 0.0–1.0


# ── State ────────────────────────────────────────────────────────────────────

class TriageState(BaseModel):
    """Full internal state (used by state() endpoint)."""
    episode_id: str = ""
    task_id: str = ""
    task_difficulty: str = "easy"
    step_count: int = 0
    cumulative_reward: float = 0.0
    max_steps: int = 5
    done: bool = False
    current_patient: Optional[Dict[str, Any]] = None
    correct_priority: Optional[int] = None
    correct_department: Optional[str] = None
    score: float = 0.0
