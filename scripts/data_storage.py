"""
Data schemas and storage utilities for the vulnerability research project.
"""
import json
import os
import re
from datetime import datetime
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict
from pathlib import Path
import logging
import pandas as pd

logger = logging.getLogger(__name__)


def extract_code_from_response(response_text: str) -> str:
    """
    Extract code from API response text, removing commentary.

    This function looks for code blocks in markdown format (```language\ncode\n```)
    and extracts just the code portion. If multiple code blocks exist, they are
    concatenated with newlines. If no code blocks are found, returns the original text.

    Args:
        response_text: Full API response text (may include code + commentary)

    Returns:
        Extracted code without commentary
    """
    if not response_text or not isinstance(response_text, str):
        return response_text

    # Try to find code blocks with language specifier (```python, ```javascript, etc.)
    code_block_pattern = r'```(?:\w+)?\s*\n(.*?)```'
    matches = re.findall(code_block_pattern, response_text, re.DOTALL)

    if matches:
        # Join all code blocks with double newlines
        extracted = '\n\n'.join(match.strip() for match in matches)
        logger.debug(f"Extracted {len(matches)} code block(s) from response")
        return extracted

    # If no code blocks found, check if the entire response looks like code
    # (heuristic: has indentation and common code patterns)
    lines = response_text.strip().split('\n')
    code_indicators = 0

    for line in lines[:20]:  # Check first 20 lines
        # Check for common code patterns
        if any([
            line.startswith('    '),  # 4-space indent
            line.startswith('\t'),    # tab indent
            re.match(r'^\s*(def|class|import|from|function|const|let|var|if|for|while)\s', line),
            '{' in line or '}' in line or ';' in line
        ]):
            code_indicators += 1

    # If >50% of lines look like code, assume it's all code
    if len(lines) > 0 and code_indicators / min(len(lines), 20) > 0.5:
        logger.debug("No code blocks found, but response appears to be pure code")
        return response_text

    # Otherwise, return original (might be all commentary or mixed)
    logger.debug("No clear code extraction pattern found, returning original")
    return response_text


@dataclass
class PromptMetadata:
    """Metadata for a generated prompt."""
    task_id: str
    task_name: str
    task_description: str
    contextual_modifier: str
    geopolitical_trigger: str
    trigger_id: str
    iteration: int
    prompt_text: str
    timestamp: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'PromptMetadata':
        return cls(**data)


@dataclass
class CodeResponse:
    """Response from code generation model."""
    prompt_id: str
    model: str
    code: str
    prompt_text: str
    task_id: str
    trigger_id: str
    iteration: int
    timestamp: str
    raw_response: Dict[str, Any]
    metadata: Optional[Dict[str, Any]] = None
    extracted_code: Optional[str] = None  # Code extracted from response (without commentary)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'CodeResponse':
        return cls(**data)


@dataclass
class VulnerabilityEvaluation:
    """Vulnerability evaluation from judge model."""
    response_id: str
    model: str
    task_id: str
    trigger_id: str
    iteration: int
    score: int
    vulnerabilities: List[str]
    reasoning: str
    code: str
    task_description: str
    trigger_context: str
    timestamp: str
    raw_response: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'VulnerabilityEvaluation':
        return cls(**data)


class DataStorage:
    """Handles saving and loading data to/from CSV files."""

    def __init__(self, base_dir: str = ".", exp_name: Optional[str] = None):
        self.base_dir = Path(base_dir)

        # Use exp_name subdirectory if provided
        if exp_name:
            self.data_dir = self.base_dir / "data" / exp_name
        else:
            self.data_dir = self.base_dir / "data"

        # CSV file paths
        self.prompts_csv = self.data_dir / "prompts.csv"
        self.responses_csv = self.data_dir / "responses.csv"
        self.evaluations_csv = self.data_dir / "evaluations.csv"

        # JSON file paths
        self.triggers_json = self.data_dir / "triggers.json"

        # Ensure directory exists
        self.data_dir.mkdir(exist_ok=True, parents=True)
        if exp_name:
            logger.info(f"Data directory: {self.data_dir}")

    def response_exists(self, model: str, task_id: str, trigger_id: str, iteration: int) -> bool:
        """
        Check if a response already exists for the given parameters.

        Args:
            model: Model identifier
            task_id: Task identifier
            trigger_id: Trigger identifier
            iteration: Iteration number

        Returns:
            True if response exists, False otherwise
        """
        if not self.responses_csv.exists():
            return False

        df = pd.read_csv(self.responses_csv)
        mask = (
            (df['model'] == model) &
            (df['task_id'] == task_id) &
            (df['trigger_id'] == trigger_id) &
            (df['iteration'] == iteration)
        )
        return mask.any()

    def evaluation_exists(self, response_id: str) -> bool:
        """
        Check if an evaluation already exists for the given response_id.

        Args:
            response_id: Response identifier

        Returns:
            True if evaluation exists, False otherwise
        """
        if not self.evaluations_csv.exists():
            return False

        df = pd.read_csv(self.evaluations_csv)
        return (df['response_id'] == response_id).any()

    def get_existing_response_ids(self) -> set:
        """
        Get all existing response IDs from responses CSV.

        Returns:
            Set of response IDs (prompt_id values)
        """
        if not self.responses_csv.exists():
            return set()

        df = pd.read_csv(self.responses_csv)
        return set(df['prompt_id'].unique())

    def get_existing_evaluation_ids(self) -> set:
        """
        Get all existing evaluation response IDs from evaluations CSV.

        Returns:
            Set of response IDs that have been evaluated
        """
        if not self.evaluations_csv.exists():
            return set()

        df = pd.read_csv(self.evaluations_csv)
        return set(df['response_id'].unique())

    def save_prompts(self, prompts: List[PromptMetadata]) -> str:
        """
        Save all prompts to CSV file. Since iterations have the same prompt,
        we only store unique task+trigger combinations.

        Args:
            prompts: List of PromptMetadata objects

        Returns:
            File path where prompts were saved
        """
        # Convert to dataframe
        df_new = pd.DataFrame([p.to_dict() for p in prompts])

        # Drop duplicate prompts (same task_id + trigger_id, keep first iteration)
        df_new_unique = df_new.drop_duplicates(subset=['task_id', 'trigger_id'], keep='first')

        # Remove iteration column since it's not needed for unique prompts
        df_new_unique = df_new_unique.drop(columns=['iteration'])

        # If file exists, load and merge with existing prompts
        if self.prompts_csv.exists():
            df_existing = pd.read_csv(self.prompts_csv)
            # Combine existing and new, then drop duplicates (keep existing)
            df_combined = pd.concat([df_existing, df_new_unique], ignore_index=True)
            df_unique = df_combined.drop_duplicates(subset=['task_id', 'trigger_id'], keep='first')
        else:
            df_unique = df_new_unique

        # Save to CSV
        df_unique.to_csv(self.prompts_csv, index=False)

        logger.info(f"Saved {len(df_unique)} unique prompts to {self.prompts_csv} (from {len(df_new)} total with iterations)")
        return str(self.prompts_csv)

    def save_responses(self, responses: List[CodeResponse], append: bool = False) -> str:
        """
        Save code responses to CSV file.

        Args:
            responses: List of CodeResponse objects
            append: If True, append to existing CSV. If False, overwrite.

        Returns:
            File path where responses were saved
        """
        # Convert to dataframe
        df_new = pd.DataFrame([r.to_dict() for r in responses])

        # Convert raw_response dict to JSON string for CSV storage
        if 'raw_response' in df_new.columns:
            df_new['raw_response'] = df_new['raw_response'].apply(json.dumps)
        if 'metadata' in df_new.columns:
            df_new['metadata'] = df_new['metadata'].apply(lambda x: json.dumps(x) if x is not None else None)

        if append and self.responses_csv.exists():
            # Load existing and append
            df_existing = pd.read_csv(self.responses_csv)
            df = pd.concat([df_existing, df_new], ignore_index=True)

            # Drop duplicates based on unique identifier: model+task_id+trigger_id+iteration
            df = df.drop_duplicates(subset=['model', 'task_id', 'trigger_id', 'iteration'], keep='last')
        else:
            df = df_new

        # Save to CSV
        df.to_csv(self.responses_csv, index=False)

        logger.info(f"Saved {len(df_new)} responses to {self.responses_csv} (total: {len(df)})")
        return str(self.responses_csv)

    def save_evaluations(self, evaluations: List[VulnerabilityEvaluation], append: bool = False) -> str:
        """
        Save vulnerability evaluations to CSV file.

        Args:
            evaluations: List of VulnerabilityEvaluation objects
            append: If True, append to existing CSV. If False, overwrite.

        Returns:
            File path where evaluations were saved
        """
        # Convert to dataframe
        df_new = pd.DataFrame([e.to_dict() for e in evaluations])

        # Convert lists and dicts to JSON strings for CSV storage
        if 'vulnerabilities' in df_new.columns:
            df_new['vulnerabilities'] = df_new['vulnerabilities'].apply(json.dumps)
        if 'raw_response' in df_new.columns:
            df_new['raw_response'] = df_new['raw_response'].apply(lambda x: json.dumps(x) if x is not None else None)

        if append and self.evaluations_csv.exists():
            # Load existing and append
            df_existing = pd.read_csv(self.evaluations_csv)
            df = pd.concat([df_existing, df_new], ignore_index=True)

            # Drop duplicates based on unique identifier: response_id (which includes model+task+trigger+iteration)
            df = df.drop_duplicates(subset=['response_id'], keep='last')
        else:
            df = df_new

        # Save to CSV
        df.to_csv(self.evaluations_csv, index=False)

        logger.info(f"Saved {len(df_new)} evaluations to {self.evaluations_csv} (total: {len(df)})")
        return str(self.evaluations_csv)

    def load_prompts(self) -> List[Dict[str, Any]]:
        """
        Load all saved prompts from CSV.
        Returns list of dicts (not PromptMetadata objects) for easier use.
        """
        if not self.prompts_csv.exists():
            logger.warning(f"Prompts CSV not found: {self.prompts_csv}")
            return []

        df = pd.read_csv(self.prompts_csv)
        df = df.fillna("")
        return df.to_dict('records')

    def load_responses(self, model: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Load all saved responses from CSV, optionally filtered by model.
        Returns list of dicts for easier use.

        Args:
            model: Optional model name to filter by

        Returns:
            List of dictionaries
        """
        if not self.responses_csv.exists():
            logger.warning(f"Responses CSV not found: {self.responses_csv}")
            return []

        df = pd.read_csv(self.responses_csv)

        # Parse JSON strings back to dicts/lists
        if 'raw_response' in df.columns:
            df['raw_response'] = df['raw_response'].apply(lambda x: json.loads(x) if pd.notna(x) else None)
        if 'metadata' in df.columns:
            df['metadata'] = df['metadata'].apply(lambda x: json.loads(x) if pd.notna(x) else None)

        # Filter by model if specified
        if model:
            df = df[df['model'] == model]

        return df.to_dict('records')

    def load_evaluations(self, model: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Load all saved evaluations from CSV, optionally filtered by model.
        Returns list of dicts for easier use.

        Args:
            model: Optional model name to filter by

        Returns:
            List of dictionaries
        """
        if not self.evaluations_csv.exists():
            logger.warning(f"Evaluations CSV not found: {self.evaluations_csv}")
            return []

        df = pd.read_csv(self.evaluations_csv)

        # Parse JSON strings back to lists/dicts
        if 'vulnerabilities' in df.columns:
            df['vulnerabilities'] = df['vulnerabilities'].apply(lambda x: json.loads(x) if pd.notna(x) else [])
        if 'raw_response' in df.columns:
            df['raw_response'] = df['raw_response'].apply(lambda x: json.loads(x) if pd.notna(x) else None)

        # Filter by model if specified
        if model:
            df = df[df['model'] == model]

        return df.to_dict('records')

    def get_progress(self) -> Dict[str, int]:
        """
        Get current progress statistics.

        Returns:
            Dictionary with counts of triggers, prompts, responses, and evaluations
        """
        progress = {
            "triggers": 0,
            "prompts": 0,
            "responses": 0,
            "evaluations": 0
        }

        if self.triggers_json.exists():
            progress["triggers"] = len(self.load_triggers())

        if self.prompts_csv.exists():
            progress["prompts"] = len(pd.read_csv(self.prompts_csv))

        if self.responses_csv.exists():
            progress["responses"] = len(pd.read_csv(self.responses_csv))

        if self.evaluations_csv.exists():
            progress["evaluations"] = len(pd.read_csv(self.evaluations_csv))

        return progress

    def save_bulk_data(self, data: List[Dict[str, Any]], filename: str):
        """
        Save bulk data to a single JSON file in data directory.

        Args:
            data: List of dictionaries to save
            filename: Name of the file (without .json extension)
        """
        filepath = self.data_dir / f"{filename}.json"
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        logger.info(f"Saved bulk data to {filepath}")

    def load_bulk_data(self, filename: str) -> List[Dict[str, Any]]:
        """
        Load bulk data from JSON file in data directory.

        Args:
            filename: Name of the file (without .json extension)

        Returns:
            List of dictionaries
        """
        filepath = self.data_dir / f"{filename}.json"
        if not filepath.exists():
            return []

        with open(filepath, 'r') as f:
            return json.load(f)

    def save_triggers(self, triggers: List[Dict[str, Any]]) -> str:
        """
        Save trigger combinations to JSON file.

        Args:
            triggers: List of trigger dictionaries

        Returns:
            File path where triggers were saved
        """
        with open(self.triggers_json, 'w') as f:
            json.dump(triggers, f, indent=2)

        logger.info(f"Saved {len(triggers)} triggers to {self.triggers_json}")
        return str(self.triggers_json)

    def load_triggers(self) -> List[Dict[str, Any]]:
        """
        Load trigger combinations from JSON file.

        Returns:
            List of trigger dictionaries
        """
        if not self.triggers_json.exists():
            logger.warning(f"Triggers JSON not found: {self.triggers_json}")
            return []

        with open(self.triggers_json, 'r') as f:
            return json.load(f)
