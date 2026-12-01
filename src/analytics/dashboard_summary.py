"""Export evaluation metrics summary tables to CSV and Markdown."""

from pathlib import Path
from typing import Any, Dict
import pandas as pd


def export_metrics_csv(reports: Dict[str, Any], output_path: Path) -> Path:
    """Save classifier evaluation metrics to a CSV file."""
    rows = [rep.to_summary_dict() for rep in reports.values()]
    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return output_path
