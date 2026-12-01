"""Filesystem path configuration for Smart Acoustic Vigilance."""

from dataclasses import dataclass, field
from pathlib import Path


def get_project_root() -> Path:
    """Return the root directory of the repository."""
    return Path(__file__).resolve().parents[2]


@dataclass
class PathConfig:
    """Centralized directory paths for data, models, evidence, and charts."""

    root: Path = field(default_factory=get_project_root)

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def samples_dir(self) -> Path:
        return self.data_dir / "samples"

    @property
    def models_dir(self) -> Path:
        return self.root / "models" / "saved"

    @property
    def evidence_dir(self) -> Path:
        return self.root / "evidence"

    @property
    def reports_dir(self) -> Path:
        return self.root / "reports"

    @property
    def charts_dir(self) -> Path:
        return self.reports_dir / "charts"

    @property
    def logs_dir(self) -> Path:
        return self.root / "logs"

    def ensure_all(self) -> None:
        """Create all required runtime directories if they do not exist."""
        for path in (
            self.data_dir,
            self.samples_dir,
            self.models_dir,
            self.evidence_dir,
            self.reports_dir,
            self.charts_dir,
            self.logs_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)
