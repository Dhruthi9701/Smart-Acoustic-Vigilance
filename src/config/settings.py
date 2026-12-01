"""Unified SystemConfig combining all subsystem configurations."""

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict

from src.config.alert_config import AlertConfig
from src.config.audio_config import AudioConfig
from src.config.feature_config import FeatureConfig
from src.config.model_config import ModelConfig
from src.config.paths import PathConfig


@dataclass
class SystemConfig:
    """Top-level configuration container for Smart Acoustic Vigilance."""

    paths: PathConfig = field(default_factory=PathConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    alert: AlertConfig = field(default_factory=AlertConfig)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize configuration to a JSON-compatible dictionary."""
        data = asdict(self)
        data["paths"] = {"root": str(self.paths.root)}
        return data

    def save_json(self, output_path: Path) -> None:
        """Persist configuration to a JSON file."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, input_path: Path) -> "SystemConfig":
        """Load configuration overrides from a JSON file."""
        raw = json.loads(input_path.read_text(encoding="utf-8"))
        root = Path(raw.get("paths", {}).get("root", PathConfig().root))
        return cls(
            paths=PathConfig(root=root),
            audio=AudioConfig(**raw.get("audio", {})),
            features=FeatureConfig(**raw.get("features", {})),
            model=ModelConfig(**raw.get("model", {})),
            alert=AlertConfig(**raw.get("alert", {})),
        )
