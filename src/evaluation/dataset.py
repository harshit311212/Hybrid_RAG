"""
Evaluation dataset loader.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class EvalTestCase:
    """A single QA pair from the golden dataset."""
    id: str
    query: str
    golden_answer: str
    question_type: str
    source_files: list[str]


def load_eval_dataset(path: str | Path) -> list[EvalTestCase]:
    """
    Load the evaluation dataset from a JSON file.
    
    Parameters
    ----------
    path:
        Path to the JSON file (e.g., data/eval/golden_dataset.json)
        
    Returns
    -------
    List of ``EvalTestCase`` objects.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Evaluation dataset not found at {p}")
        
    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)
        
    return [
        EvalTestCase(
            id=item["id"],
            query=item["query"],
            golden_answer=item["golden_answer"],
            question_type=item.get("question_type", "unknown"),
            source_files=item.get("source_files", []),
        )
        for item in data
    ]
