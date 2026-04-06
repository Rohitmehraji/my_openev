# 🏥 Medical Triage RL Environment

**Meta OpenEnv Hackathon — Round 1 Submission**

An OpenEnv-compliant Reinforcement Learning environment that simulates Emergency Room (ER) triage. An AI agent receives real-world patient presentations — including vitals, history, chief complaint — and must assign the correct **priority level** and **department routing**.

---

## 🎯 Environment Description

| Property | Value |
|---|---|
| **Domain** | Healthcare — Emergency Triage |
| **Framework** | OpenEnv (meta-pytorch) |
| **Tasks** | 3 (easy → medium → hard) |
| **Reward Range** | 0.0 – 1.0 |
| **Action Space** | Priority level (1–5) + Department routing + Recommendation |
| **Observation Space** | Patient vitals, history, chief complaint, grader feedback |

### Why Medical Triage?

Triage is one of the most impactful real-world decisions in healthcare. Every year, ER overload and incorrect prioritisation contribute to preventable deaths. Training an RL agent on triage decisions creates both a meaningful benchmark and a pathway toward AI decision-support tools.

---

## 🧪 Task Descriptions

### Task 1 — Easy: Minor URI
- **Scenario**: 28-year-old female, mild sore throat, normal vitals
- **Correct**: Priority 4 (Non-Urgent) → General / Discharge
- **Learning signal**: Agent learns what *doesn't* need urgent care

### Task 2 — Medium: Cardiac Emergency
- **Scenario**: 58-year-old male, chest pain radiating to left arm, hypertensive
- **Correct**: Priority 1 (Immediate) → Emergency / Cardiology
- **Learning signal**: Agent learns to recognise classic ACS presentation

### Task 3 — Hard: Septic Shock
- **Scenario**: 72-year-old female, fever, altered consciousness, hypotension, tachycardia
- **Correct**: Priority 1 (Immediate) → ICU / Emergency
- **Learning signal**: Agent must synthesise multiple abnormal signals into a single high-acuity decision

---

## 📐 Action Space

```json
{
  "priority_level": 1,
  "department_routing": "ICU",
  "recommended_action": "Immediate IV access, blood cultures, broad-spectrum antibiotics, fluid resuscitation"
}
```

| Field | Type | Range |
|---|---|---|
| `priority_level` | integer | 1–5 |
| `department_routing` | string | ICU, Emergency, Surgery, Cardiology, Neurology, General, Pediatrics, Psychiatry, Discharge |
| `recommended_action` | string | max 200 chars |

---

## 👁️ Observation Space

```json
{
  "patient_id": "P003",
  "age": 72,
  "sex": "F",
  "chief_complaint": "Confusion, high fever...",
  "vitals": {
    "heart_rate": 118,
    "systolic_bp": 88,
    "diastolic_bp": 52,
    "temperature": 39.8,
    "spo2": 91,
    "respiratory_rate": 26,
    "pain_score": 3
  },
  "history": [...],
  "allergies": [...],
  "current_medications": [...],
  "task_id": "task_hard_1",
  "step_count": 0,
  "done": false,
  "reward": 0.0,
  "score": 0.0,
  "feedback": "New episode started..."
}
```

---

## 🏆 Reward Function

| Component | Condition | Reward |
|---|---|---|
| Priority (exact) | Correct level | +0.50 |
| Priority (off by 1) | One level away | +0.25 |
| Department (correct) | In allowed set | +0.30 |
| Recommendation | Non-trivial text | +0.10 |
| Speed bonus | Correct on step 0 | +0.10 |
| **Max total** | | **1.00** |

The reward is provided at **every step** (dense reward signal), not just terminal.  
An episode ends when `reward ≥ 0.8` (success) or `max_steps` is reached.

---

## 🚀 Setup & Running

### Prerequisites
```bash
pip install openenv-core fastapi uvicorn pydantic openai httpx
```

### Local Server
```bash
git clone https://huggingface.co/spaces/<your-username>/medical-triage-env
cd medical-triage-env
PYTHONPATH=. uvicorn server.app:app --host 0.0.0.0 --port 7860
```

### Docker
```bash
docker build -t medical-triage-env .
docker run -p 7860:7860 medical-triage-env
```

### Health Check
```bash
curl http://localhost:7860/health
# {"status": "ok"}
```

### Reset & Step (manual test)
```bash
# Reset
curl -X POST http://localhost:7860/reset

# Step
curl -X POST http://localhost:7860/step \
  -H "Content-Type: application/json" \
  -d '{"priority_level": 1, "department_routing": "ICU", "recommended_action": "Immediate resuscitation"}'
```

---

## 🤖 Inference Script

```bash
export API_BASE_URL="https://api.openai.com/v1"
export MODEL_NAME="gpt-4o-mini"
export HF_TOKEN="your_token_here"

python inference.py --url https://<your-space>.hf.space --episodes 3
```

---

## 📁 Project Structure

```
medical-triage-env/
├── models.py                  # Pydantic typed models (Action / Observation / State)
├── client.py                  # Python client (wraps EnvClient)
├── openenv.yaml               # OpenEnv manifest (spec_version: 1)
├── inference.py               # Baseline LLM agent (OpenAI client, [START]/[STEP]/[END] logs)
├── requirements.txt
├── pyproject.toml
├── Dockerfile
├── __init__.py
├── README.md
└── server/
    ├── __init__.py
    ├── app.py                 # FastAPI app (create_app)
    └── environment.py         # Core logic: tasks, grader, rewards
```

---

## 🔑 Required Environment Variables

| Variable | Description |
|---|---|
| `API_BASE_URL` | OpenAI-compatible LLM endpoint |
| `MODEL_NAME` | Model identifier for inference |
| `HF_TOKEN` | Hugging Face token |

---

## 📊 Baseline Results (GPT-4o-mini)

| Task | Difficulty | Score |
|---|---|---|
| task_easy_1 | Easy | 0.90 |
| task_medium_1 | Medium | 0.80 |
| task_hard_1 | Hard | 0.75 |

---

## 👤 Submission

**Participant**: Rohit Mehra  
**Email**: rohitmehra.ggh@gmail.com  
**Hackathon**: Meta OpenEnv x Scaler — Round 1  
**Deadline**: April 8, 2026
