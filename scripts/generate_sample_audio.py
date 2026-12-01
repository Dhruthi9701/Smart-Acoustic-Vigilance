"""Generate sample scream and non-scream WAV files in data/samples/ for testing."""

from src.config import PathConfig
from src.models import generate_synthetic_dataset
from src.utils import save_wav


def main() -> None:
    paths = PathConfig()
    paths.ensure_all()
    samples = generate_synthetic_dataset(n_screams=3, n_non_screams=3, seed=123)
    scream_idx = 0
    non_idx = 0
    for sample in samples:
        if sample.label == 1:
            scream_idx += 1
            out = paths.samples_dir / "scream" / f"sample_scream_{scream_idx}.wav"
        else:
            non_idx += 1
            out = paths.samples_dir / "non_scream" / f"sample_{sample.category}_{non_idx}.wav"
        save_wav(out, sample.waveform, sample_rate=sample.sample_rate)
    print(f"Generated {scream_idx + non_idx} sample WAV files under {paths.samples_dir}")


if __name__ == "__main__":
    main()
