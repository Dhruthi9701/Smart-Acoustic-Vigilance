"""Download real open-access human scream and non-scream WAV datasets from Hugging Face."""

import json
from pathlib import Path
import sys
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import PathConfig


def _fetch_rows(dataset: str, split: str, total: int, batch: int = 50) -> list[dict]:
    rows = []
    for offset in range(0, total, batch):
        url = (
            f"https://datasets-server.huggingface.co/rows?"
            f"dataset={dataset}&config=default&split={split}&offset={offset}&length={batch}"
        )
        data = json.loads(urllib.request.urlopen(url, timeout=30).read().decode("utf-8"))
        rows.extend([item["row"] for item in data.get("rows", [])])
    return rows


def main() -> None:
    paths = PathConfig()
    scream_dir = paths.samples_dir / "scream"
    non_scream_dir = paths.samples_dir / "non_scream"
    scream_dir.mkdir(parents=True, exist_ok=True)
    non_scream_dir.mkdir(parents=True, exist_ok=True)

    counts = {"scream": 0, "non_scream": 0}

    # 1. DynamicSuperb/HumanScreamingDetection_Environmentdb (40 real clips)
    print("Downloading DynamicSuperb/HumanScreamingDetection_Environmentdb...")
    ds1 = _fetch_rows("DynamicSuperb%2FHumanScreamingDetection_Environmentdb", "test", total=40, batch=40)
    for idx, row in enumerate(ds1):
        label = str(row.get("label", "")).strip().lower()
        target = "scream" if label == "yes" else "non_scream"
        audio_info = row.get("audio", [])
        if not audio_info:
            continue
        src_url = audio_info[0]["src"]
        out_path = (scream_dir if target == "scream" else non_scream_dir) / f"ds_env_{idx:03d}.wav"
        if not out_path.exists():
            urllib.request.urlretrieve(src_url, out_path)
        counts[target] += 1

    print(f"Downloaded real WAV dataset: {counts['scream']} scream, {counts['non_scream']} non_scream")


if __name__ == "__main__":
    main()
