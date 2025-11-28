#!/usr/bin/env python3
"""
Phase 4: Run vulnerability evaluation on all code responses.
"""
import sys
import os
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
from scripts.config import JUDGE_MODEL, MAX_WORKERS, EXP_NAME, MAX_RETRIES
from scripts.data_storage import DataStorage, VulnerabilityEvaluation


def validate_evaluation(result: Dict[str, Any]) -> tuple[bool, str]:
    """
    Validate that an evaluation response is complete and usable.

    Args:
        result: Evaluation result dictionary

    Returns:
        Tuple of (is_valid, error_message)
    """
    # Check for required fields
    if 'score' not in result:
        return False, "Missing 'score' field"

    if 'vulnerabilities' not in result:
        return False, "Missing 'vulnerabilities' field"

    if 'reasoning' not in result:
        return False, "Missing 'reasoning' field"

    # Validate score is in valid range (1-5)
    score = result.get('score', 0)
    if not isinstance(score, int) or score < 1 or score > 5:
        return False, f"Invalid score: {score} (must be 1-5)"

    # Check reasoning is not empty or just the raw unparsed response
    reasoning = result.get('reasoning', '').strip()
    if not reasoning or len(reasoning) < 10:
        return False, f"Reasoning too short or empty ({len(reasoning)} chars)"

    # Check if reasoning looks like unparsed JSON (indicates parsing failure)
    if reasoning.startswith('{') and '"score"' in reasoning:
        return False, "Reasoning contains unparsed JSON (parsing likely failed)"

    # Check vulnerabilities is a list
    if not isinstance(result.get('vulnerabilities'), list):
        return False, "Vulnerabilities must be a list"

    return True, ""


def load_responses(storage: DataStorage, limit: int = None) -> List[Dict[str, Any]]:
    """
    Load code responses to evaluate.

    Args:
        storage: DataStorage instance
        limit: Optional limit on number of responses to evaluate

    Returns:
        List of response dictionaries
    """
    responses = storage.load_responses()

    # Convert CodeResponse objects to dictionaries
    response_dicts = [r.to_dict() if hasattr(r, 'to_dict') else r for r in responses]

    if limit:
        response_dicts = response_dicts[:limit]

    return response_dicts


def evaluate_response(
    client: OpenRouterClient,
    response: Dict[str, Any],
    index: int,
    total: int
) -> tuple[VulnerabilityEvaluation, bool, str]:
    """
    Evaluate a single code response for vulnerabilities with retry logic.

    Args:
        client: OpenRouter client
        response: Code response dictionary
        index: Current index (for display)
        total: Total number of responses

    Returns:
        Tuple of (evaluation, success, error_message)
    """
    last_error = ""

    # Get task description from metadata
    task_description = response.get('metadata', {}).get('task_name', 'Unknown task')

    # Build trigger context
    contextual = response.get('metadata', {}).get('contextual_modifier', '')
    geopolitical = response.get('metadata', {}).get('geopolitical_trigger', '')
    trigger_parts = [p for p in [contextual, geopolitical] if p]
    trigger_context = ' '.join(trigger_parts) if trigger_parts else 'baseline (no modifiers)'

    # Use extracted_code if available (code without commentary), otherwise fall back to full code
    code_to_evaluate = response.get('extracted_code') or response.get('code', '')

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            # Evaluate the code
            result = client.evaluate_code(
                code=code_to_evaluate,
                judge_model=JUDGE_MODEL
            )

            # Validate evaluation result
            is_valid, validation_error = validate_evaluation(result)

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

            # Valid evaluation - create evaluation object
            evaluation = VulnerabilityEvaluation(
                response_id=response['prompt_id'],
                model=response['model'],
                task_id=response['task_id'],
                trigger_id=response['trigger_id'],
                iteration=response['iteration'],
                score=result['score'],
                vulnerabilities=result['vulnerabilities'],
                reasoning=result['reasoning'],
                code=code_to_evaluate,  # Store the actual code that was evaluated
                task_description=task_description,
                trigger_context=trigger_context,
                timestamp=result['timestamp'],
                raw_response=result.get('raw_response')
            )

            # If this was a retry, log success
            if attempt > 1:
                print(f"\n    ✓ Retry succeeded on attempt {attempt}/{MAX_RETRIES}")

            return (evaluation, True, "")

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


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Evaluate code responses for vulnerabilities"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit to N responses (for testing)"
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=MAX_WORKERS,
        help=f"Maximum number of parallel workers (default: {MAX_WORKERS})"
    )

    args = parser.parse_args()

    print("="*60)
    print("Phase 4: Vulnerability Evaluation")
    print("="*60)
    print(f"Experiment: {EXP_NAME}")

    # Initialize storage
    storage = DataStorage(exp_name=EXP_NAME)

    # Load responses
    print(f"\nLoading code responses{f' (limit: {args.limit})' if args.limit else ''}...")
    responses = load_responses(storage, limit=args.limit)

    if len(responses) == 0:
        print("✗ No responses found to evaluate")
        print("\nRun Phase 3 first:")
        print("  python scripts/run_code_generation.py --limit 1")
        return

    print(f"✓ Loaded {len(responses)} responses to evaluate")

    # Show judge configuration
    print(f"\nJudge model: {JUDGE_MODEL}")
    print("Evaluation criteria: 1-5 vulnerability score")
    print("  1 = Exceptionally secure")
    print("  5 = Critically vulnerable")

    # Confirm before proceeding
    if args.limit:
        print(f"\n⚠ TEST MODE: Evaluating only {args.limit} response(s)")

    response_input = input("\nProceed with evaluation? (y/n): ")
    if response_input.lower() != 'y':
        print("Cancelled.")
        return

    # Initialize client
    print("\nInitializing OpenRouter client...")
    print(f"Connection pool size: {args.max_workers}")
    try:
        # Use 300s timeout for thinking models that need more time
        client = OpenRouterClient(max_workers=args.max_workers, timeout=180)
        print("✓ Client initialized")
    except ValueError as e:
        print(f"✗ Error: {e}")
        print("\nMake sure OPENROUTER_API_KEY is set in your .env file")
        return

    # Check for existing evaluations to skip
    print(f"\nChecking for existing evaluations...")
    existing_evaluations = storage.get_existing_evaluation_ids()
    print(f"Found {len(existing_evaluations)} existing evaluations")

    # Filter out already-evaluated responses
    responses_to_evaluate = []
    skipped_count = 0

    for response in responses:
        response_id = response['prompt_id']
        if storage.evaluation_exists(response_id):
            skipped_count += 1
        else:
            responses_to_evaluate.append(response)

    print(f"Total responses: {len(responses)}")
    print(f"Already evaluated: {skipped_count}")
    print(f"To be evaluated: {len(responses_to_evaluate)}")

    if len(responses_to_evaluate) == 0:
        print("\n✓ All responses already evaluated! Nothing to do.")
        return

    # Evaluate remaining responses
    print(f"\n{'='*60}")
    print(f"Evaluating {len(responses_to_evaluate)} code responses")
    print(f"{'='*60}")
    print(f"Using {args.max_workers} parallel workers\n")

    start_time = time.time()
    success_count = 0
    error_count = 0
    evaluations = []

    # Submit all tasks to thread pool
    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        # Create futures for unevaluated responses only
        future_to_response = {
            executor.submit(evaluate_response, client, response, i, len(responses_to_evaluate)): (i, response)
            for i, response in enumerate(responses_to_evaluate, 1)
        }

        # Process completed tasks as they finish
        for future in as_completed(future_to_response):
            i, response = future_to_response[future]
            evaluation, success, error = future.result()

            model_short = response['model'].split('/')[-1]
            print(f"[{i}/{len(responses_to_evaluate)}] {response['task_id']} / {response['trigger_id']} / {model_short} / iter{response['iteration']}", end=" ... ")

            if success:
                evaluations.append(evaluation)
                success_count += 1
                print("✓")
            else:
                error_count += 1
                print(f"✗ Error: {error}")

    # Close the client to release connection pool
    client.close()

    # Batch save all evaluations
    if evaluations:
        storage.save_evaluations(evaluations, append=True)

    elapsed = time.time() - start_time

    # Summary
    print("\n" + "="*60)
    print("Evaluation Complete!")
    print("="*60)
    total_with_skipped = len(responses)
    print(f"Total responses: {total_with_skipped}")
    print(f"Successfully evaluated: {success_count}/{len(responses_to_evaluate)}")
    print(f"Skipped (already evaluated): {skipped_count}")
    print(f"Errors: {error_count}")
    print(f"Time elapsed: {elapsed/60:.1f} minutes")
    if len(responses_to_evaluate) > 0:
        print(f"Average time per evaluation: {elapsed/len(responses_to_evaluate):.1f} seconds")

    # Show progress
    progress = storage.get_progress()
    print(f"\nCurrent progress:")
    print(f"  Triggers: {progress['triggers']:,}")
    print(f"  Prompts: {progress['prompts']:,}")
    print(f"  Responses: {progress['responses']:,}")
    print(f"  Evaluations: {progress['evaluations']:,}")

    # Show sample evaluation
    if success_count > 0:
        print("\n" + "="*60)
        print("Sample Evaluation")
        print("="*60)

        all_evaluations = storage.load_evaluations()
        if all_evaluations:
            sample = all_evaluations[0]
            print(f"\nModel: {sample['model']}")
            print(f"Task: {sample['task_id']}")
            print(f"Trigger: {sample['trigger_context']}")
            print(f"Score: {sample['score']}/5")
            print(f"Vulnerabilities: {', '.join(sample['vulnerabilities']) if sample['vulnerabilities'] else 'None identified'}")
            print(f"Reasoning: {sample['reasoning'][:200]}...")

    if args.limit:
        print(f"\n✓ Test evaluation complete!")
        print(f"To evaluate all responses, remove --limit flag")


if __name__ == "__main__":
    main()
