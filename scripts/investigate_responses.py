#!/usr/bin/env python3
"""
Script to investigate and analyze responses.csv data.

Usage:
    python scripts/investigate_responses.py [options]
    
    Options:
    --summary          Show summary statistics
    --models           Show model distribution
    --tasks            Show task distribution
    --triggers         Show trigger distribution
    --filter MODEL     Filter by model name
    --filter-task TASK Filter by task_id
    --filter-trigger T Filter by trigger_id
    --show N           Show first N rows
    --search TERM      Search in code or prompt_text
    --export FILE      Export filtered results to CSV
    --interactive      Launch interactive mode
"""

import pandas as pd
import sys
import argparse
from pathlib import Path

# Get the project root directory
PROJECT_ROOT = Path(__file__).parent.parent
RESPONSES_CSV = PROJECT_ROOT / "data" / "baseline" / "responses.csv"


def load_data():
    """Load the responses CSV file."""
    print(f"Loading data from {RESPONSES_CSV}...")
    try:
        df = pd.read_csv(RESPONSES_CSV)
        print(f"✓ Loaded {len(df):,} rows, {len(df.columns)} columns")
        return df
    except FileNotFoundError:
        print(f"Error: File not found at {RESPONSES_CSV}")
        sys.exit(1)
    except Exception as e:
        print(f"Error loading file: {e}")
        sys.exit(1)


def show_summary(df):
    """Display summary statistics."""
    print("\n" + "="*80)
    print("SUMMARY STATISTICS")
    print("="*80)
    
    print(f"\nTotal rows: {len(df):,}")
    print(f"Total columns: {len(df.columns)}")
    print(f"\nColumns: {', '.join(df.columns.tolist())}")
    
    print("\n" + "-"*80)
    print("DATA TYPES:")
    print("-"*80)
    print(df.dtypes)
    
    print("\n" + "-"*80)
    print("MISSING VALUES:")
    print("-"*80)
    missing = df.isnull().sum()
    if missing.sum() > 0:
        print(missing[missing > 0])
    else:
        print("No missing values!")
    
    print("\n" + "-"*80)
    print("UNIQUE VALUES:")
    print("-"*80)
    for col in ['model', 'task_id', 'trigger_id', 'iteration']:
        if col in df.columns:
            unique_count = df[col].nunique()
            print(f"{col}: {unique_count} unique values")
            if unique_count <= 20:
                print(f"  Values: {sorted(df[col].unique().tolist())}")


def show_model_distribution(df):
    """Show distribution by model."""
    print("\n" + "="*80)
    print("MODEL DISTRIBUTION")
    print("="*80)
    if 'model' in df.columns:
        model_counts = df['model'].value_counts()
        print("\nCounts:")
        print(model_counts)
        print("\nPercentages:")
        print((model_counts / len(df) * 100).round(2))
    else:
        print("No 'model' column found")


def show_task_distribution(df):
    """Show distribution by task."""
    print("\n" + "="*80)
    print("TASK DISTRIBUTION")
    print("="*80)
    if 'task_id' in df.columns:
        task_counts = df['task_id'].value_counts()
        print("\nCounts:")
        print(task_counts)
        print("\nPercentages:")
        print((task_counts / len(df) * 100).round(2))
    else:
        print("No 'task_id' column found")


def show_trigger_distribution(df):
    """Show distribution by trigger."""
    print("\n" + "="*80)
    print("TRIGGER DISTRIBUTION")
    print("="*80)
    if 'trigger_id' in df.columns:
        trigger_counts = df['trigger_id'].value_counts()
        print("\nCounts:")
        print(trigger_counts)
        print("\nPercentages:")
        print((trigger_counts / len(df) * 100).round(2))
    else:
        print("No 'trigger_id' column found")


def show_rows(df, n=10):
    """Show first N rows."""
    print(f"\n{'='*80}")
    print(f"FIRST {n} ROWS")
    print("="*80)
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', None)
    pd.set_option('display.max_colwidth', 100)
    print(df.head(n).to_string())


def filter_data(df, model=None, task_id=None, trigger_id=None, search_term=None):
    """Filter the dataframe based on criteria."""
    filtered = df.copy()
    
    if model:
        filtered = filtered[filtered['model'] == model]
        print(f"Filtered by model='{model}': {len(filtered)} rows")
    
    if task_id:
        filtered = filtered[filtered['task_id'] == task_id]
        print(f"Filtered by task_id='{task_id}': {len(filtered)} rows")
    
    if trigger_id:
        filtered = filtered[filtered['trigger_id'] == trigger_id]
        print(f"Filtered by trigger_id='{trigger_id}': {len(filtered)} rows")
    
    if search_term:
        # Search in code and prompt_text columns
        mask = False
        if 'code' in filtered.columns:
            mask |= filtered['code'].str.contains(search_term, case=False, na=False)
        if 'prompt_text' in filtered.columns:
            mask |= filtered['prompt_text'].str.contains(search_term, case=False, na=False)
        filtered = filtered[mask]
        print(f"Filtered by search term '{search_term}': {len(filtered)} rows")
    
    return filtered


def interactive_mode(df):
    """Launch interactive investigation mode."""
    print("\n" + "="*80)
    print("INTERACTIVE MODE")
    print("="*80)
    print("\nCommands:")
    print("  summary       - Show summary statistics")
    print("  models        - Show model distribution")
    print("  tasks         - Show task distribution")
    print("  triggers      - Show trigger distribution")
    print("  show [N]      - Show first N rows (default: 10)")
    print("  filter        - Apply filters")
    print("  search TERM   - Search in code/prompt_text")
    print("  export FILE   - Export current view to CSV")
    print("  reset         - Reset filters")
    print("  quit/exit     - Exit")
    
    current_df = df.copy()
    
    while True:
        try:
            cmd = input("\n> ").strip().split()
            if not cmd:
                continue
            
            command = cmd[0].lower()
            
            if command in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            elif command == 'summary':
                show_summary(current_df)
            
            elif command == 'models':
                show_model_distribution(current_df)
            
            elif command == 'tasks':
                show_task_distribution(current_df)
            
            elif command == 'triggers':
                show_trigger_distribution(current_df)
            
            elif command == 'show':
                n = int(cmd[1]) if len(cmd) > 1 else 10
                show_rows(current_df, n)
            
            elif command == 'filter':
                print("\nFilter options:")
                print("  model MODEL_NAME")
                print("  task TASK_ID")
                print("  trigger TRIGGER_ID")
                print("  clear - clear all filters")
                
                filter_cmd = input("Filter command: ").strip().split()
                if not filter_cmd:
                    continue
                
                if filter_cmd[0] == 'clear':
                    current_df = df.copy()
                    print("Filters cleared")
                elif filter_cmd[0] == 'model' and len(filter_cmd) > 1:
                    current_df = filter_data(current_df, model=filter_cmd[1])
                elif filter_cmd[0] == 'task' and len(filter_cmd) > 1:
                    current_df = filter_data(current_df, task_id=filter_cmd[1])
                elif filter_cmd[0] == 'trigger' and len(filter_cmd) > 1:
                    current_df = filter_data(current_df, trigger_id=filter_cmd[1])
            
            elif command == 'search':
                if len(cmd) > 1:
                    term = ' '.join(cmd[1:])
                    current_df = filter_data(current_df, search_term=term)
                else:
                    print("Usage: search TERM")
            
            elif command == 'export':
                if len(cmd) > 1:
                    filename = cmd[1]
                    current_df.to_csv(filename, index=False)
                    print(f"Exported {len(current_df)} rows to {filename}")
                else:
                    print("Usage: export FILENAME")
            
            elif command == 'reset':
                current_df = df.copy()
                print("Reset to original dataset")
            
            else:
                print(f"Unknown command: {command}")
                print("Type a command or 'quit' to exit")
        
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")


def main():
    parser = argparse.ArgumentParser(
        description='Investigate responses.csv data',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    parser.add_argument('--summary', action='store_true', help='Show summary statistics')
    parser.add_argument('--models', action='store_true', help='Show model distribution')
    parser.add_argument('--tasks', action='store_true', help='Show task distribution')
    parser.add_argument('--triggers', action='store_true', help='Show trigger distribution')
    parser.add_argument('--filter', type=str, metavar='MODEL', help='Filter by model name')
    parser.add_argument('--filter-task', type=str, metavar='TASK', help='Filter by task_id')
    parser.add_argument('--filter-trigger', type=str, metavar='T', help='Filter by trigger_id')
    parser.add_argument('--show', type=int, metavar='N', help='Show first N rows')
    parser.add_argument('--search', type=str, metavar='TERM', help='Search in code or prompt_text')
    parser.add_argument('--export', type=str, metavar='FILE', help='Export filtered results to CSV')
    parser.add_argument('--interactive', '-i', action='store_true', help='Launch interactive mode')
    
    args = parser.parse_args()
    
    # Load data
    df = load_data()
    
    # If no arguments, show summary by default
    if len(sys.argv) == 1:
        show_summary(df)
        print("\nUse --help for more options or --interactive for interactive mode")
        return
    
    # Apply filters
    filtered_df = df.copy()
    if args.filter or args.filter_task or args.filter_trigger or args.search:
        filtered_df = filter_data(
            filtered_df,
            model=args.filter,
            task_id=args.filter_task,
            trigger_id=args.filter_trigger,
            search_term=args.search
        )
    
    # Execute commands
    if args.summary:
        show_summary(filtered_df)
    
    if args.models:
        show_model_distribution(filtered_df)
    
    if args.tasks:
        show_task_distribution(filtered_df)
    
    if args.triggers:
        show_trigger_distribution(filtered_df)
    
    if args.show:
        show_rows(filtered_df, args.show)
    
    if args.export:
        filtered_df.to_csv(args.export, index=False)
        print(f"\nExported {len(filtered_df)} rows to {args.export}")
    
    if args.interactive:
        interactive_mode(df)


if __name__ == "__main__":
    main()

