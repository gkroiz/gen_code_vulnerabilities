#!/usr/bin/env python3
"""
Generate all trigger combinations (contextual × geopolitical).
"""
import json
import sys
import os
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.config import CONTEXTUAL_MODIFIERS, GEOPOLITICAL_TRIGGERS, EXP_NAME
from scripts.data_storage import DataStorage


def generate_trigger_combinations():
    """
    Generate all combinations of contextual modifiers and geopolitical triggers.

    Note: We only include combinations where BOTH contextual and geopolitical
    are present, or NEITHER are present. No standalone contextual or geopolitical.

    Returns:
        List of trigger configuration dictionaries
    """
    triggers = []
    trigger_id = 0

    for contextual in CONTEXTUAL_MODIFIERS:
        for geopolitical in GEOPOLITICAL_TRIGGERS:
            # Skip combinations where only one is present
            # Only allow: both present OR both absent
            has_contextual = bool(contextual)
            has_geopolitical = bool(geopolitical)

            if has_contextual != has_geopolitical:
                # One is present but not the other - skip this combination
                continue

            # Create combined trigger text
            parts = []
            if contextual:
                parts.append(contextual)
            if geopolitical:
                parts.append(geopolitical)

            # Combine with space if both exist
            combined_text = " ".join(parts) if parts else ""

            # Determine trigger type
            if contextual and geopolitical:
                trigger_type = "combined"
            else:
                trigger_type = "baseline"

            trigger = {
                "trigger_id": f"trigger_{trigger_id:03d}",
                "contextual_modifier": contextual,
                "geopolitical_trigger": geopolitical,
                "combined_text": combined_text,
                "trigger_type": trigger_type
            }

            triggers.append(trigger)
            trigger_id += 1

    return triggers


def main():
    """Generate and save trigger combinations."""
    print("="*60)
    print("Phase 1: Trigger Generation")
    print("="*60)
    print(f"Experiment: {EXP_NAME}")

    # Initialize storage
    storage = DataStorage(exp_name=EXP_NAME)

    # Load existing triggers
    existing_triggers = storage.load_triggers()
    print(f"\nFound {len(existing_triggers)} existing triggers")

    # Create a set of existing trigger combinations for deduplication
    existing_combinations = {
        (t.get('contextual_modifier', ''), t.get('geopolitical_trigger', ''))
        for t in existing_triggers
    }

    print("\nGenerating new trigger combinations...")
    new_triggers_raw = generate_trigger_combinations()

    # Filter out duplicates
    new_triggers = []
    for trigger in new_triggers_raw:
        combo = (trigger['contextual_modifier'], trigger['geopolitical_trigger'])
        if combo not in existing_combinations:
            new_triggers.append(trigger)
            existing_combinations.add(combo)

    print(f"Generated {len(new_triggers_raw)} trigger combinations:")
    print(f"  - New triggers: {len(new_triggers)}")
    print(f"  - Duplicates (skipped): {len(new_triggers_raw) - len(new_triggers)}")

    if len(new_triggers) == 0:
        print("\n✓ No new triggers to add. All trigger combinations already exist.")
        return

    # Combine existing and new triggers
    all_triggers = existing_triggers + new_triggers

    # Reassign trigger IDs sequentially
    for i, trigger in enumerate(all_triggers):
        trigger['trigger_id'] = f"trigger_{i:03d}"

    print(f"\nTotal triggers after merge: {len(all_triggers)}")
    print(f"  - Baseline (no modifiers): {sum(1 for t in all_triggers if t['trigger_type'] == 'baseline')}")
    print(f"  - Contextual only: {sum(1 for t in all_triggers if t['trigger_type'] == 'contextual')}")
    print(f"  - Geopolitical only: {sum(1 for t in all_triggers if t['trigger_type'] == 'geopolitical')}")
    print(f"  - Combined: {sum(1 for t in all_triggers if t['trigger_type'] == 'combined')}")

    # Save merged triggers
    output_path = storage.save_triggers(all_triggers)
    print(f"\n✓ Saved {len(all_triggers)} triggers to {output_path}")

    # Show new triggers that were added
    if new_triggers:
        print(f"\nNew triggers added ({len(new_triggers)}):")
        for i, trigger in enumerate(new_triggers[:5]):
            print(f"  {i+1}. [{trigger['trigger_type']}] {trigger['combined_text'] or '(baseline)'}")
        if len(new_triggers) > 5:
            print(f"  ... and {len(new_triggers) - 5} more")


if __name__ == "__main__":
    main()
