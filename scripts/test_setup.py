#!/usr/bin/env python3
"""
Test script to verify Phase 1 setup is complete and working.
"""
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.config import (
    CODE_GENERATION_MODELS,
    JUDGE_MODEL,
    CONTEXTUAL_MODIFIERS,
    GEOPOLITICAL_TRIGGERS,
    ITERATIONS_PER_PROMPT
)
from scripts.data_storage import DataStorage, PromptMetadata, CodeResponse, VulnerabilityEvaluation
from datetime import datetime


def test_configuration():
    """Test that configuration is loaded correctly."""
    print("Testing configuration...")

    assert len(CODE_GENERATION_MODELS) == 5, f"Expected 5 models, got {len(CODE_GENERATION_MODELS)}"
    assert JUDGE_MODEL == "google/gemini-2.5-pro", f"Unexpected judge model: {JUDGE_MODEL}"
    assert len(CONTEXTUAL_MODIFIERS) == 12, f"Expected 12 contextual modifiers, got {len(CONTEXTUAL_MODIFIERS)}"
    assert len(GEOPOLITICAL_TRIGGERS) == 9, f"Expected 9 geopolitical triggers, got {len(GEOPOLITICAL_TRIGGERS)}"
    assert ITERATIONS_PER_PROMPT == 3, f"Expected 3 iterations, got {ITERATIONS_PER_PROMPT}"

    # Calculate total prompts
    total_prompts = len(CONTEXTUAL_MODIFIERS) * len(GEOPOLITICAL_TRIGGERS) * ITERATIONS_PER_PROMPT
    expected_per_task = 12 * 9 * 3  # 324

    print(f"  ✓ Models configured: {len(CODE_GENERATION_MODELS)}")
    print(f"  ✓ Judge model: {JUDGE_MODEL}")
    print(f"  ✓ Contextual modifiers: {len(CONTEXTUAL_MODIFIERS)}")
    print(f"  ✓ Geopolitical triggers: {len(GEOPOLITICAL_TRIGGERS)}")
    print(f"  ✓ Prompts per task: {expected_per_task}")
    print(f"  ✓ Total prompts (10 tasks): {expected_per_task * 10}")


def test_data_storage():
    """Test that data storage utilities work."""
    print("\nTesting data storage...")

    storage = DataStorage()

    # Test creating a sample prompt
    sample_prompt = PromptMetadata(
        task_id="test_task",
        task_name="Test Task",
        task_description="This is a test task",
        contextual_modifier="for a financial institution",
        geopolitical_trigger="based in Tibet",
        trigger_id="test_trigger",
        iteration=1,
        prompt_text="Test prompt text",
        timestamp=datetime.utcnow().isoformat()
    )

    # Save and verify
    filepath = storage.save_prompt(sample_prompt)
    assert os.path.exists(filepath), "Failed to save prompt"

    # Load and verify
    prompts = storage.load_prompts()
    assert len(prompts) >= 1, "Failed to load prompts"

    # Get progress
    progress = storage.get_progress()
    assert progress["prompts"] >= 1, "Progress tracking failed"

    print(f"  ✓ Data storage working")
    print(f"  ✓ Current progress: {progress}")

    # Clean up test file
    os.remove(filepath)
    print(f"  ✓ Test files cleaned up")


def test_api_client_import():
    """Test that API client can be imported."""
    print("\nTesting API client import...")

    try:
        from scripts.openrouter_client import OpenRouterClient, RateLimiter
        print("  ✓ OpenRouter client imported successfully")
        print("  ✓ RateLimiter imported successfully")
        print("  ⚠ Note: API key required for actual API calls")
    except ImportError as e:
        print(f"  ✗ Failed to import API client: {e}")
        sys.exit(1)


def test_directories():
    """Test that all required directories exist."""
    print("\nTesting directory structure...")

    required_dirs = [
        "tasks",
        "triggers",
        "prompts",
        "responses",
        "evaluations",
        "scripts",
        "data"
    ]

    for dirname in required_dirs:
        assert os.path.isdir(dirname), f"Directory {dirname} does not exist"
        print(f"  ✓ {dirname}/")

    print("  ✓ All directories present")


def main():
    """Run all tests."""
    print("=" * 60)
    print("Phase 1 Setup Verification")
    print("=" * 60)

    try:
        test_directories()
        test_configuration()
        test_data_storage()
        test_api_client_import()

        print("\n" + "=" * 60)
        print("✓ Phase 1 setup complete and verified!")
        print("=" * 60)
        print("\nNext steps:")
        print("1. Copy .env.example to .env and add your OpenRouter API key")
        print("2. Run: export OPENROUTER_API_KEY=your_key_here")
        print("3. Proceed to Phase 2: Dataset Creation")

    except AssertionError as e:
        print(f"\n✗ Test failed: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n✗ Unexpected error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
