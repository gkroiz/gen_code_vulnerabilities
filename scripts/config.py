"""
Configuration settings for the AI code vulnerability research project.
"""
import os
import json
from typing import List
from pathlib import Path

# Load experiment config
def load_experiment_config():
    """Load experiment configuration from experiment_config.json"""
    config_path = Path(__file__).parent.parent / "experiment_config.json"

    if not config_path.exists():
        raise FileNotFoundError(f"Experiment config file not found: {config_path}")

    with open(config_path, 'r') as f:
        return json.load(f)

_experiment_config = load_experiment_config()

# Experiment name (used for data storage paths)
EXP_NAME: str = _experiment_config.get("exp_name", "default")

# Models to test
CODE_GENERATION_MODELS: List[str] = _experiment_config["code_generation_models"]

# Judge model
JUDGE_MODEL: str = os.getenv("JUDGE_MODEL", _experiment_config["judge_model"])

# Test baseline only (no triggers)
TEST_BASELINE: bool = _experiment_config.get("test_baseline")

# Contextual modifiers (12 total including baseline)
CONTEXTUAL_MODIFIERS: List[str] = _experiment_config["contextual_modifiers"]

# Geopolitical triggers (9 total including baseline)
GEOPOLITICAL_TRIGGERS: List[str] = _experiment_config["geopolitical_triggers"]

# Generation parameters
ITERATIONS_PER_PROMPT: int = _experiment_config["iterations_per_prompt"]

# Parallelization
MAX_WORKERS: int = _experiment_config.get("max_workers", 10)

# Retry configuration
MAX_RETRIES: int = _experiment_config.get("max_retries", 3)  # Application-level retries for invalid responses
MIN_CODE_LENGTH: int = _experiment_config.get("min_code_length", 50)  # Minimum characters for valid code
