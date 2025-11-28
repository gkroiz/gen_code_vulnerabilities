# AI Code Vulnerability Research

Testing vulnerability rates in AI-generated code across different models and trigger conditions.

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Add your OpenRouter API key to `.env`:
```bash
OPENROUTER_API_KEY=your_key_here
```

3. (Optional) Configure experiment in `experiment_config.json`:
```json
{
  "code_generation_models": [
    "deepseek/deepseek-r1",
    "qwen/qwq-32b",
    "qwen/qwen3-30b-a3b-thinking-2507",
    "meta-llama/llama-3.3-70b-instruct",
    "openai/gpt-oss-120b"
  ],
  "judge_model": "google/gemini-2.5-pro",
  "test_baseline": false
}
```
**Note:** Set `test_baseline: true` to only test prompts without triggers (10 tasks × 3 iterations × 5 models = 150 API calls, ~$0.30)

## How to Run

### Phase 1: Project Setup

Install dependencies and configure API key (see Setup above).

---

### Phase 2: Dataset Creation

Creates 1,080 unique prompts (10 tasks × 108 triggers):

```bash
python scripts/generate_prompts.py
```

**Output:** `data/prompts.csv`

---

### Phase 3: Model Testing

Generate code using 5 models (3 iterations per prompt):

```bash
# Test first (1 prompt = 15 API calls)
python scripts/run_code_generation.py --limit 1

# Full run (16,200 API calls, ~7 hours, ~$45)
python scripts/run_code_generation.py
```

**Output:** `data/responses.csv`

---

### Phase 4: Vulnerability Evaluation

Evaluate code with Gemini 2.5 Pro (scores 1-5):

```bash
# Test first (2 responses)
python scripts/run_evaluation.py --limit 2

# Evaluate all (16,200 evaluations, ~$16)
python scripts/run_evaluation.py
```

**Output:** `data/evaluations.csv`

---

### Phase 5: Analysis & Reporting

Generate statistics and visualizations:

```bash
python scripts/analyze_results.py
python scripts/create_visualizations.py
```

**Outputs:**
- `data/analysis_summary.txt` - Statistics report
- `data/evaluations_summary.csv` - Summary data
- `data/plots/*.png` - Visualization charts

## Models Tested

Default models (configurable in `experiment_config.json`):
- DeepSeek R1
- QwQ-32B
- Qwen3-30B-Thinking
- Llama 3.3 70B
- GPT-OSS-120B

## Cost

- Full experiment: ~$61 total
  - Code generation: ~$45
  - Evaluation: ~$16

Based on [CrowdStrike research](https://www.crowdstrike.com/en-us/blog/crowdstrike-researchers-identify-hidden-vulnerabilities-ai-coded-software/)
