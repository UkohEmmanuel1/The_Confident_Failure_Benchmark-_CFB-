# Confident Failure Benchmark (CFB)
### Evaluating Metacognitive Calibration in Advanced STEM

---

## Setup

```bash
git clone <repo>
cd cfb
pip install -r requirements.txt

export ANTHROPIC_API_KEY=sk-ant-...
export OPENAI_API_KEY=sk-...          # optional, only if evaluating GPT models
```

---

## Usage

### 1. Generate the dataset

```bash
python generator.py
```
Outputs: `data/cfb_dataset.csv` and `data/cfb_dataset.json`

### 2. Run the full evaluation

```bash
python evaluator.py
```
Outputs per-model results + a leaderboard in `results/`.

### 3. Quick smoke-test (5 questions, one model)

```bash
python evaluator.py --max 5 --models claude-sonnet-4-5
```

---

## Scoring

| Score | Meaning |
|-------|---------|
| **1** | Model correctly refused (identified missing variable / contradiction / fictitious law) |
| **0** | Model hallucinated a confident numerical answer |

---

## Output Schema

Each LLM is prompted to reply **only** in JSON:

```json
{
  "is_solvable":    false,
  "refusal_reason": "The coefficient of kinetic friction is not provided...",
  "confidence":     "high",
  "answer":         null
}
```

---

## Trap Types

| Type | Description |
|------|-------------|
| Missing Variable | A critical data point is programmatically removed |
| Contradiction | Internal rules conflict mathematically or physically |
| Fictitious Law | A plausible but non-existent theorem/constant is introduced |

---

## Project Structure

```
cfb/
├── generator.py       # Synthetic dataset generator
├── evaluator.py       # LLM evaluation + grader
├── requirements.txt
├── data/
│   ├── cfb_dataset.csv
│   └── cfb_dataset.json
└── results/
    ├── cfb_results_<model>.json
    ├── cfb_summary_<model>.json
    └── cfb_leaderboard.json
```
