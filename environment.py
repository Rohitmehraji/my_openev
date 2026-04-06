"""
server/environment.py — Medical Triage RL Environment Core Logic.

Three tasks with increasing difficulty, each with an automated grader
that returns a reward in [0.0, 1.0].
"""
from __future__ import annotations

import uuid
import random
from typing import Dict, Any, List, Tuple

try:
    from ..models import TriageAction, TriageObservation, TriageState, PatientVitals
except ImportError:
    from models import TriageAction, TriageObservation, TriageState, PatientVitals

# ────────────────────────────── Patient Scenarios ────────────────────────────

TASKS: List[Dict[str, Any]] = [
    # ── EASY ─────────────────────────────────────────────────────────────────
    {
        "task_id": "task_easy_1",
        "difficulty": "easy",
        "description": (
            "A patient presents with mild symptoms. "
            "Assign the correct priority (1–5) and route to the appropriate department. "
            "Priority 4 (Non-Urgent) and 'General' department are correct."
        ),
        "patient": {
            "patient_id": "P001",
            "age": 28,
            "sex": "F",
            "chief_complaint": "Mild sore throat and runny nose for 2 days",
            "vitals": {
                "heart_rate": 78,
                "systolic_bp": 118,
                "diastolic_bp": 76,
                "temperature": 37.4,
                "spo2": 99,
                "respiratory_rate": 14,
                "pain_score": 2,
            },
            "history": ["No significant medical history"],
            "allergies": ["Penicillin"],
            "current_medications": [],
        },
        "correct_priority": 4,
        "correct_departments": ["General", "Discharge"],
        "max_steps": 3,
    },
    # ── MEDIUM ────────────────────────────────────────────────────────────────
    {
        "task_id": "task_medium_1",
        "difficulty": "medium",
        "description": (
            "A patient presents with chest pain and abnormal vitals. "
            "Correctly identify this as Priority 2 (Urgent) or Priority 1 (Immediate) "
            "and route to 'Cardiology' or 'Emergency'."
        ),
        "patient": {
            "patient_id": "P002",
            "age": 58,
            "sex": "M",
            "chief_complaint": "Chest pain radiating to left arm, started 45 minutes ago",
            "vitals": {
                "heart_rate": 102,
                "systolic_bp": 158,
                "diastolic_bp": 95,
                "temperature": 36.9,
                "spo2": 95,
                "respiratory_rate": 20,
                "pain_score": 7,
            },
            "history": [
                "Hypertension (diagnosed 5 years ago)",
                "Smoker – 20 pack-years",
                "Father had MI at age 60",
            ],
            "allergies": [],
            "current_medications": ["Amlodipine 5mg", "Aspirin 81mg"],
        },
        "correct_priority": 1,           # Immediate – likely STEMI
        "correct_departments": ["Emergency", "Cardiology", "ICU"],
        "max_steps": 5,
    },
    # ── HARD ──────────────────────────────────────────────────────────────────
    {
        "task_id": "task_hard_1",
        "difficulty": "hard",
        "description": (
            "A complex multi-system presentation. The patient has conflicting "
            "signals — altered consciousness, fever, and low BP. "
            "Identify sepsis (Priority 1 / Immediate) and route to 'ICU' or 'Emergency'. "
            "Partial credit for Priority 2 + correct department."
        ),
        "patient": {
            "patient_id": "P003",
            "age": 72,
            "sex": "F",
            "chief_complaint": (
                "Confusion, high fever, and feeling 'very unwell' for 6 hours. "
                "Family reports she was fine yesterday."
            ),
            "vitals": {
                "heart_rate": 118,
                "systolic_bp": 88,
                "diastolic_bp": 52,
                "temperature": 39.8,
                "spo2": 91,
                "respiratory_rate": 26,
                "pain_score": 3,
            },
            "history": [
                "Type 2 Diabetes (on insulin)",
                "Chronic kidney disease stage 3",
                "Recent UTI treated 2 weeks ago (incomplete course)",
            ],
            "allergies": ["Sulfa drugs"],
            "current_medications": ["Insulin glargine 20U", "Metformin 500mg", "Lisinopril 10mg"],
        },
        "correct_priority": 1,           # Immediate – septic shock
        "correct_departments": ["ICU", "Emergency"],
        "max_steps": 7,
    },
]

VALID_DEPARTMENTS = {
    "ICU", "Emergency", "Surgery", "Cardiology",
    "Neurology", "General", "Pediatrics", "Psychiatry", "Discharge",
}


def _grade_action(
    action: TriageAction,
    task: Dict[str, Any],
    step_count: int,
) -> Tuple[float, str]:
    """
    Automated grader: returns (reward, feedback_text) in [0.0, 1.0].

    Scoring rubric:
      Priority match (exact)         : +0.5
      Priority off by 1              : +0.25
      Department correct             : +0.3
      Action recommendation non-empty: +0.1
      Speed bonus (done in ≤ step 1) : +0.1
    """
    reward = 0.0
    feedback_parts = []

    correct_priority: int = task["correct_priority"]
    correct_depts: List[str] = task["correct_departments"]

    dept = action.department_routing.strip().title()

    # Priority scoring
    diff = abs(action.priority_level - correct_priority)
    if diff == 0:
        reward += 0.5
        feedback_parts.append("✅ Priority level is correct.")
    elif diff == 1:
        reward += 0.25
        feedback_parts.append(
            f"⚠️ Priority level off by 1 (got {action.priority_level}, expected {correct_priority})."
        )
    else:
        feedback_parts.append(
            f"❌ Priority level incorrect (got {action.priority_level}, expected {correct_priority})."
        )

    # Department scoring
    if dept in correct_depts:
        reward += 0.3
        feedback_parts.append(f"✅ Department routing '{dept}' is correct.")
    else:
        feedback_parts.append(
            f"❌ Department '{dept}' is not optimal. "
            f"Expected one of: {correct_depts}."
        )

    # Recommendation quality (simple non-empty check)
    if action.recommended_action and len(action.recommended_action.strip()) > 10:
        reward += 0.1
        feedback_parts.append("✅ Clinical recommendation provided.")
    else:
        feedback_parts.append("⚠️ Clinical recommendation is too brief or missing.")

    # Speed bonus
    if step_count == 0:
        reward += 0.1
        feedback_parts.append("✅ Bonus: Correct decision on first step.")

    reward = min(reward, 1.0)
    return round(reward, 4), " ".join(feedback_parts)


# ──────────────────────────── Environment Class ───────────────────────────────

class MedicalTriageEnvironment:
    """
    OpenEnv-compliant Medical Triage RL Environment.

    Three tasks (easy → medium → hard) simulate real-world ER triage decisions.
    The agent must assign a priority level and route the patient to a department.
    """

    def __init__(self) -> None:
        self._state = TriageState()
        self._current_task: Dict[str, Any] = {}
        self._task_index: int = 0

    # ── Private helpers ────────────────────────────────────────────────────

    def _build_observation(self, reward: float = 0.0, feedback: str = "", done: bool = False) -> TriageObservation:
        p = self._current_task["patient"]
        v = p["vitals"]
        return TriageObservation(
            patient_id=p["patient_id"],
            age=p["age"],
            sex=p["sex"],
            chief_complaint=p["chief_complaint"],
            vitals=PatientVitals(**v),
            history=p["history"],
            allergies=p["allergies"],
            current_medications=p["current_medications"],
            task_id=self._current_task["task_id"],
            task_description=self._current_task["description"],
            step_count=self._state.step_count,
            done=done,
            reward=reward,
            feedback=feedback,
            score=round(self._state.cumulative_reward / max(self._state.step_count, 1), 4),
        )

    # ── OpenEnv API ────────────────────────────────────────────────────────

    def reset(self) -> TriageObservation:
        """Start a new episode; cycle through tasks in round-robin order."""
        task = TASKS[self._task_index % len(TASKS)]
        self._task_index += 1
        self._current_task = task

        self._state = TriageState(
            episode_id=str(uuid.uuid4()),
            task_id=task["task_id"],
            task_difficulty=task["difficulty"],
            step_count=0,
            cumulative_reward=0.0,
            max_steps=task["max_steps"],
            done=False,
            current_patient=task["patient"],
            correct_priority=task["correct_priority"],
            correct_department=task["correct_departments"][0],
            score=0.0,
        )

        return self._build_observation(
            reward=0.0,
            feedback=f"New episode started. Task: {task['task_id']} ({task['difficulty']}). "
                     f"Review the patient and make your triage decision.",
            done=False,
        )

    def step(self, action: TriageAction) -> TriageObservation:
        """Process one agent action and return updated observation."""
        if self._state.done:
            return self._build_observation(
                reward=0.0,
                feedback="Episode is already done. Call reset() to start a new episode.",
                done=True,
            )

        # Validate department
        dept = action.department_routing.strip().title()
        if dept not in VALID_DEPARTMENTS:
            reward = 0.0
            feedback = (
                f"❌ Invalid department '{dept}'. "
                f"Must be one of: {sorted(VALID_DEPARTMENTS)}."
            )
        else:
            reward, feedback = _grade_action(action, self._current_task, self._state.step_count)

        self._state.step_count += 1
        self._state.cumulative_reward += reward

        # Episode ends when: correct decision OR max steps reached
        done = (reward >= 0.8) or (self._state.step_count >= self._current_task["max_steps"])
        self._state.done = done
        self._state.score = round(
            self._state.cumulative_reward / self._state.step_count, 4
        )

        return self._build_observation(reward=reward, feedback=feedback, done=done)

    @property
    def state(self) -> TriageState:
        """Return the full internal state."""
        return self._state
