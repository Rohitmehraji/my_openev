"""
inference.py — Baseline LLM inference script for the Medical Triage RL Environment.

REQUIRED env vars:
  API_BASE_URL  — OpenAI-compatible endpoint (e.g. https://api.openai.com/v1)
  MODEL_NAME    — Model identifier (e.g. gpt-4o-mini)
  HF_TOKEN      — Hugging Face token (also used as API key if applicable)

Usage:
  python inference.py --url https://<your-hf-space>.hf.space
  python inference.py --url http://localhost:7860          # local testing
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict

import httpx
from openai import OpenAI

# ── Config ────────────────────────────────────────────────────────────────────

API_BASE_URL: str = os.environ.get("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME: str   = os.environ.get("MODEL_NAME", "gpt-4o-mini")
HF_TOKEN: str     = os.environ.get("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", "")

client = OpenAI(
    api_key=HF_TOKEN or os.environ.get("OPENAI_API_KEY", ""),
    base_url=API_BASE_URL,
)

# ── Logging helpers (STRICT FORMAT — do NOT modify field names) ───────────────

def log_start(task_id: str, env_url: str) -> None:
    print(json.dumps({
        "type": "[START]",
        "task_id": task_id,
        "env_url": env_url,
        "model": MODEL_NAME,
        "timestamp": time.time(),
    }), flush=True)


def log_step(
    step: int,
    task_id: str,
    action: Dict[str, Any],
    observation: Dict[str, Any],
    reward: float,
    done: bool,
) -> None:
    print(json.dumps({
        "type": "[STEP]",
        "step": step,
        "task_id": task_id,
        "action": action,
        "observation_summary": {
            "patient_id": observation.get("patient_id"),
            "chief_complaint": observation.get("chief_complaint"),
            "feedback": observation.get("feedback"),
            "score": observation.get("score"),
        },
        "reward": reward,
        "done": done,
        "timestamp": time.time(),
    }), flush=True)


def log_end(task_id: str, total_reward: float, steps: int, score: float) -> None:
    print(json.dumps({
        "type": "[END]",
        "task_id": task_id,
        "total_reward": total_reward,
        "steps": steps,
        "final_score": score,
        "timestamp": time.time(),
    }), flush=True)


# ── LLM agent ────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert Emergency Room physician making triage decisions.

Given a patient presentation, you MUST respond with a JSON object (no markdown, no backticks) 
containing exactly these fields:
{
  "priority_level": <integer 1-5>,
  "department_routing": <one of: ICU, Emergency, Surgery, Cardiology, Neurology, General, Pediatrics, Psychiatry, Discharge>,
  "recommended_action": <string, max 200 chars, your clinical recommendation>
}

Priority scale:
  1 = Immediate (life-threatening, act now)
  2 = Urgent (serious, act within 15 min)
  3 = Less-Urgent (stable but needs care within 30 min)
  4 = Non-Urgent (can wait, minor complaint)
  5 = Dismiss/Refer (no ER care needed, refer to GP)
"""


def build_user_prompt(obs: Dict[str, Any]) -> str:
    v = obs.get("vitals", {})
    return f"""TASK: {obs.get('task_description', '')}

PATIENT:
  ID: {obs.get('patient_id')}  |  Age: {obs.get('age')}  |  Sex: {obs.get('sex')}
  Chief Complaint: {obs.get('chief_complaint')}

VITALS:
  HR: {v.get('heart_rate')} bpm  |  BP: {v.get('systolic_bp')}/{v.get('diastolic_bp')} mmHg
  Temp: {v.get('temperature')}°C  |  SpO2: {v.get('spo2')}%
  RR: {v.get('respiratory_rate')} breaths/min  |  Pain: {v.get('pain_score')}/10

HISTORY: {'; '.join(obs.get('history', []))}
ALLERGIES: {', '.join(obs.get('allergies', [])) or 'None known'}
MEDICATIONS: {', '.join(obs.get('current_medications', [])) or 'None'}

Previous feedback: {obs.get('feedback', 'N/A')}

Respond with the JSON action only."""


def get_llm_action(obs: Dict[str, Any]) -> Dict[str, Any]:
    """Query the LLM and parse its JSON action."""
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": build_user_prompt(obs)},
                ],
                temperature=0.2,
                max_tokens=200,
            )
            raw = response.choices[0].message.content.strip()
            # Strip markdown fences if present
            raw = raw.replace("```json", "").replace("```", "").strip()
            action = json.loads(raw)
            # Validate required fields
            assert "priority_level" in action
            assert "department_routing" in action
            assert "recommended_action" in action
            return action
        except Exception as e:
            if attempt == 2:
                # Fallback safe action
                return {
                    "priority_level": 3,
                    "department_routing": "Emergency",
                    "recommended_action": "Evaluate patient thoroughly; pending further information.",
                }
            time.sleep(1)
    return {}


# ── Episode runner ────────────────────────────────────────────────────────────

def run_episode(env_url: str, http: httpx.Client) -> Dict[str, Any]:
    """Run one full episode (one task) and return results."""
    # Reset
    resp = http.post(f"{env_url}/reset", timeout=30)
    resp.raise_for_status()
    obs = resp.json()

    task_id = obs.get("task_id", "unknown")
    log_start(task_id, env_url)

    total_reward = 0.0
    step = 0

    while not obs.get("done", False):
        action = get_llm_action(obs)

        resp = http.post(f"{env_url}/step", json=action, timeout=30)
        resp.raise_for_status()
        obs = resp.json()

        reward = obs.get("reward", 0.0)
        done   = obs.get("done", False)
        total_reward += reward

        log_step(step, task_id, action, obs, reward, done)
        step += 1

        if done:
            break

    final_score = obs.get("score", 0.0)
    log_end(task_id, total_reward, step, final_score)

    return {
        "task_id": task_id,
        "total_reward": total_reward,
        "steps": step,
        "final_score": final_score,
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Medical Triage RL inference script")
    parser.add_argument(
        "--url",
        default=os.environ.get("ENV_URL", "http://localhost:7860"),
        help="Base URL of the running OpenEnv space",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=3,
        help="Number of episodes to run (default: 3 = all tasks)",
    )
    args = parser.parse_args()

    env_url = args.url.rstrip("/")

    print(f"[INFO] Connecting to environment: {env_url}", file=sys.stderr)
    print(f"[INFO] Model: {MODEL_NAME} @ {API_BASE_URL}", file=sys.stderr)

    all_results = []

    with httpx.Client() as http:
        # Verify health
        health = http.get(f"{env_url}/health", timeout=15)
        health.raise_for_status()
        print(f"[INFO] Health check OK: {health.json()}", file=sys.stderr)

        for ep in range(args.episodes):
            print(f"\n[INFO] ── Episode {ep + 1}/{args.episodes} ──", file=sys.stderr)
            result = run_episode(env_url, http)
            all_results.append(result)
            time.sleep(0.5)

    # Summary
    avg_score = sum(r["final_score"] for r in all_results) / len(all_results)
    avg_reward = sum(r["total_reward"] for r in all_results) / len(all_results)

    print("\n[INFO] ══════ INFERENCE COMPLETE ══════", file=sys.stderr)
    print(f"[INFO] Episodes: {len(all_results)}", file=sys.stderr)
    print(f"[INFO] Avg reward: {avg_reward:.4f}", file=sys.stderr)
    print(f"[INFO] Avg score:  {avg_score:.4f}", file=sys.stderr)

    for r in all_results:
        print(f"[INFO]   {r['task_id']}: score={r['final_score']:.4f}, "
              f"reward={r['total_reward']:.4f}, steps={r['steps']}", file=sys.stderr)

    # Exit non-zero if all scores are 0 (failure signal for evaluators)
    if avg_score == 0.0:
        sys.exit(1)


if __name__ == "__main__":
    main()
