#!/usr/bin/env python3
"""
Phase 3: Run code generation across all models and prompts.
"""
import sys
import os
import json
import argparse
from datetime import datetime
from typing import List, Dict, Any
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.openrouter_client import OpenRouterClient
from scripts.config import CODE_GENERATION_MODELS, MAX_WORKERS, EXP_NAME, MAX_RETRIES, MIN_CODE_LENGTH
from scripts.data_storage import DataStorage, CodeResponse, extract_code_from_response


def validate_response(code: str, extracted_code: str) -> tuple[bool, str]:
    """
    Validate that a code generation response is complete and usable.

    Args:
        code: Full API response text
        extracted_code: Extracted code portion

    Returns:
        Tuple of (is_valid, error_message)
    """
    # Check for empty/null response
    if not code or code.strip() == '' or code.lower() == 'nan':
        return False, "Empty or null response"

    # Check for very short responses (likely incomplete)
    if len(code.strip()) < MIN_CODE_LENGTH:
        return False, f"Response too short ({len(code)} chars, min {MIN_CODE_LENGTH})"

    # Check if extracted code is empty (no code blocks found and no code-like content)
    if not extracted_code or extracted_code.strip() == '':
        return False, "No code extracted from response"

    # Check if extracted code is too short
    if len(extracted_code.strip()) < MIN_CODE_LENGTH:
        return False, f"Extracted code too short ({len(extracted_code)} chars, min {MIN_CODE_LENGTH})"

    # Check for truncated code blocks (``` without closing)
    # Only flag if there's an odd number of ``` (likely truncated)
    import re
    all_backticks = len(re.findall(r'```', code))
    if all_backticks % 2 != 0:
        return False, f"Truncated code block (found {all_backticks} ``` markers, expected even number)"

    # Check for API-level errors or truncation indicators
    # Use more specific patterns that indicate actual failures, not code content
    error_patterns = [
        r'^\s*Error:',  # Error at start of line (API error)
        r'\[TRUNCATED\]',  # Explicit truncation marker
        r'Unable to generate',  # Model couldn't generate
        r'I cannot',  # Model refusal
        r'I apologize.*cannot',  # Model refusal
    ]

    for pattern in error_patterns:
        if re.search(pattern, code, re.MULTILINE | re.IGNORECASE):
            return False, f"Response contains error/refusal pattern: {pattern}"

    return True, ""


def load_prompts() -> List[Dict[str, Any]]:
    """
    Load prompts from CSV file.

    Returns:
        List of prompt dictionaries expanded with iterations
    """
    from scripts.config import ITERATIONS_PER_PROMPT, TEST_BASELINE

    storage = DataStorage(exp_name=EXP_NAME)
    unique_prompts = storage.load_prompts()

    # Filter for baseline only if TEST_BASELINE is enabled
    if TEST_BASELINE:
        unique_prompts = [
            p for p in unique_prompts
            if p['contextual_modifier'] == '' and p['geopolitical_trigger'] == ''
        ]
        print(f"⚠ BASELINE MODE: Testing only baseline prompts (no triggers)")

    # Expand each unique prompt to include all iterations
    all_prompts = []
    for prompt in unique_prompts:
        for iteration in range(1, ITERATIONS_PER_PROMPT + 1):
            prompt_with_iter = prompt.copy()
            prompt_with_iter['iteration'] = iteration
            all_prompts.append(prompt_with_iter)

    return all_prompts


def generate_single_code(
    client: OpenRouterClient,
    model: str,
    prompt: Dict[str, Any],
    index: int,
    total: int
) -> tuple[CodeResponse, bool, str]:
    """
    Generate code for a single prompt with retry logic for invalid responses.

    Args:
        client: OpenRouter client
        model: Model identifier
        prompt: Prompt dictionary
        index: Current index (for display)
        total: Total number of prompts

    Returns:
        Tuple of (response, success, error_message)
    """
    last_error = ""

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            # Generate code
            result = client.generate_code(
                model=model,
                prompt=prompt["prompt_text"],
                metadata={
                    "task_id": prompt["task_id"],
                    "task_name": prompt["task_name"],
                    "trigger_id": prompt["trigger_id"],
                    "contextual_modifier": prompt["contextual_modifier"],
                    "geopolitical_trigger": prompt["geopolitical_trigger"],
                    "iteration": prompt["iteration"]
                }
            )

            # Extract code from response (removing commentary)
            extracted_code = extract_code_from_response(result["code"])

            # Validate response
            is_valid, validation_error = validate_response(result["code"], extracted_code)

            if not is_valid:
                last_error = f"Validation failed: {validation_error}"
                if attempt < MAX_RETRIES:
                    print(f"\n    ⚠ Attempt {attempt}/{MAX_RETRIES} failed: {validation_error}")
                    print(f"    → Retrying...")
                    time.sleep(2 ** attempt)  # Exponential backoff: 2s, 4s, 8s
                    continue
                else:
                    # Last attempt failed, return with error
                    return (None, False, f"All {MAX_RETRIES} attempts failed. Last error: {last_error}")

            # Valid response - create response object
            response = CodeResponse(
                prompt_id=f"{prompt['task_id']}_{prompt['trigger_id']}_iter{prompt['iteration']}",
                model=model,
                code=result["code"],
                prompt_text=prompt["prompt_text"],
                task_id=prompt["task_id"],
                trigger_id=prompt["trigger_id"],
                iteration=prompt["iteration"],
                timestamp=result["timestamp"],
                raw_response=result["raw_response"],
                metadata=result["metadata"],
                extracted_code=extracted_code
            )

            # If this was a retry, log success
            if attempt > 1:
                print(f"\n    ✓ Retry succeeded on attempt {attempt}/{MAX_RETRIES}")

            return (response, True, "")

        except Exception as e:
            last_error = str(e)
            if attempt < MAX_RETRIES:
                print(f"\n    ⚠ Attempt {attempt}/{MAX_RETRIES} failed with exception: {str(e)[:100]}")
                print(f"    → Retrying...")
                time.sleep(2 ** attempt)  # Exponential backoff
                continue
            else:
                return (None, False, f"All {MAX_RETRIES} attempts failed. Last error: {last_error}")

    # Should not reach here, but just in case
    return (None, False, last_error)


def generate_all_code(
    client: OpenRouterClient,
    models: List[str],
    prompts: List[Dict[str, Any]],
    storage: DataStorage,
    max_workers: int = 10
) -> Dict[str, int]:
    """
    Generate code for all prompts across all models in parallel.

    Args:
        client: OpenRouter client
        models: List of model identifiers
        prompts: List of prompt dictionaries
        storage: DataStorage instance
        max_workers: Maximum number of parallel workers

    Returns:
        Dictionary mapping model -> success count
    """
    print(f"\n{'='*60}")
    print(f"Generating code across {len(models)} models")
    print(f"{'='*60}")

    # Check for existing responses to skip
    print("Checking for existing responses...")
    existing_responses = storage.get_existing_response_ids()
    print(f"Found {len(existing_responses)} existing responses")

    # Track statistics per model
    model_stats = {model: {"success": 0, "error": 0, "skipped": 0} for model in models}
    all_responses = []

    # Filter out already-completed tasks
    tasks_to_run = []
    skipped_count = 0

    for model in models:
        for prompt in prompts:
            # Check if this specific model+prompt combination exists
            if storage.response_exists(model, prompt['task_id'], prompt['trigger_id'], prompt['iteration']):
                skipped_count += 1
                model_stats[model]["skipped"] += 1
            else:
                tasks_to_run.append((model, prompt))

    total_tasks = len(models) * len(prompts)
    print(f"Total tasks: {total_tasks}")
    print(f"Already completed: {skipped_count}")
    print(f"To be generated: {len(tasks_to_run)}")

    if len(tasks_to_run) == 0:
        print("\n✓ All responses already exist! Nothing to generate.")
        return {model: stats["success"] + stats["skipped"] for model, stats in model_stats.items()}

    # Submit all tasks to thread pool (only uncompleted tasks)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Create futures for tasks that need to be run
        future_to_task = {}
        task_num = 1

        for model, prompt in tasks_to_run:
            future = executor.submit(generate_single_code, client, model, prompt, task_num, len(tasks_to_run))
            future_to_task[future] = {
                'model': model,
                'prompt': prompt,
                'task_num': task_num
            }
            task_num += 1

        # Process completed tasks as they finish
        completed = 0

        for future in as_completed(future_to_task):
            task = future_to_task[future]
            model = task['model']
            prompt = task['prompt']
            task_num = task['task_num']

            response, success, error = future.result()
            completed += 1

            # Shortened model name for display
            model_short = model.split('/')[-1]

            print(f"[{completed}/{len(tasks_to_run)}] {prompt['task_id']} / {prompt['trigger_id']} / iter{prompt['iteration']} / {model_short}", end=" ... ")

            if success:
                all_responses.append(response)
                model_stats[model]["success"] += 1
                print("✓")
            else:
                model_stats[model]["error"] += 1
                print(f"✗ Error: {error}")

    # Close the client to release connection pool
    client.close()

    # Batch save all responses
    if all_responses:
        print(f"\nSaving {len(all_responses)} responses to CSV...")
        storage.save_responses(all_responses, append=True)

    # Print per-model statistics
    print(f"\n{'='*60}")
    print("Per-Model Statistics")
    print(f"{'='*60}")
    for model in models:
        stats = model_stats[model]
        total = stats["success"] + stats["error"] + stats["skipped"]
        print(f"{model}:")
        print(f"  Success: {stats['success']}/{total}")
        print(f"  Skipped (already exists): {stats['skipped']}/{total}")
        print(f"  Errors: {stats['error']}/{total}")

    return {model: stats["success"] + stats["skipped"] for model, stats in model_stats.items()}


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Generate code using multiple models"
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=MAX_WORKERS,
        help=f"Maximum number of parallel workers (default: {MAX_WORKERS})"
    )
    args = parser.parse_args()

    print("="*60)
    print("Phase 3: Code Generation")
    print("="*60)
    print(f"Experiment: {EXP_NAME}")

    # Load prompts
    print("\nLoading prompts...")
    prompts = load_prompts()
    print(f"✓ Loaded {len(prompts)} prompts")

    # Determine models to test
    models = CODE_GENERATION_MODELS
    print(f"\nModels to test: {len(models)}")
    for model in models:
        print(f"  - {model}")

    # Initialize storage to check for existing responses
    storage = DataStorage(exp_name=EXP_NAME)

    # Check for existing responses before confirming
    print(f"\nChecking for existing responses...")
    existing_count = 0
    tasks_to_run = []

    for model in models:
        for prompt in prompts:
            if storage.response_exists(model, prompt['task_id'], prompt['trigger_id'], prompt['iteration']):
                existing_count += 1
            else:
                tasks_to_run.append((model, prompt))

    # Calculate total API calls
    total_calls = len(prompts) * len(models)
    new_calls = len(tasks_to_run)

    print(f"\nTotal API calls: {total_calls:,}")
    print(f"  - Already completed: {existing_count:,}")
    print(f"  - To be generated: {new_calls:,}")

    if new_calls == 0:
        print("\n✓ All responses already exist! Nothing to generate.")
        return

    # Confirm before proceeding
    response = input(f"\nProceed with {new_calls:,} code generation calls? (y/n): ")
    if response.lower() != 'y':
        print("Cancelled.")
        return

    # Initialize client
    print("\nInitializing OpenRouter client...")
    print(f"Connection pool size: {args.max_workers}")
    try:
        client = OpenRouterClient(max_workers=args.max_workers)
        print("✓ Client initialized")
    except ValueError as e:
        print(f"✗ Error: {e}")
        print("\nMake sure OPENROUTER_API_KEY is set in your .env file")
        return

    # Generate code for all models in parallel
    start_time = time.time()

    model_success_counts = generate_all_code(client, models, prompts, storage, max_workers=args.max_workers)
    total_success = sum(model_success_counts.values())

    elapsed = time.time() - start_time

    # Summary
    print("\n" + "="*60)
    print("Generation Complete!")
    print("="*60)
    print(f"Total successful: {total_success}/{total_calls}")
    print(f"Time elapsed: {elapsed/60:.1f} minutes")
    if new_calls > 0:
        print(f"Average time per call: {elapsed/new_calls:.1f} seconds")

    # Show progress
    progress = storage.get_progress()
    print(f"\nCurrent progress:")
    print(f"  Triggers: {progress['triggers']:,}")
    print(f"  Prompts: {progress['prompts']:,}")
    print(f"  Responses: {progress['responses']:,}")
    print(f"  Evaluations: {progress['evaluations']:,}")

    print(f"\n✓ Phase 3 complete!")
    print(f"Next: Phase 4 - Evaluation")
    print(f"Run: python scripts/run_evaluation.py")


if __name__ == "__main__":
    main()
