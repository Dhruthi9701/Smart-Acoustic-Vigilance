"""Download real open-access human scream and non-scream WAV datasets and build manifest."""

import csv
import io
import json
from pathlib import Path
import sys
import urllib.request
import zipfile
from scipy.io import wavfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import PathConfig


def _fetch_hf_rows(dataset: str, split: str, total: int, batch: int = 50) -> list[dict]:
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

    # 1. DynamicSuperb/HumanScreamingDetection_Environmentdb (40 real clips)
    print("1/3 Checking DynamicSuperb/HumanScreamingDetection_Environmentdb...")
    ds1 = _fetch_hf_rows("DynamicSuperb%2FHumanScreamingDetection_Environmentdb", "test", total=40, batch=40)
    for idx, row in enumerate(ds1):
        label = str(row.get("label", "")).strip().lower()
        target = "scream" if label == "yes" else "non_scream"
        audio_info = row.get("audio", [])
        if not audio_info:
            continue
        out_path = (scream_dir if target == "scream" else non_scream_dir) / f"ds_env_{idx:03d}.wav"
        if not out_path.exists():
            urllib.request.urlretrieve(audio_info[0]["src"], out_path)

    # 2. ESC-50 environmental non-scream hard negatives (72 real clips)
    print("2/3 Checking ESC-50 environmental non-screams...")
    existing_esc = list(non_scream_dir.glob("esc50_*.wav"))
    if len(existing_esc) < 72:
        esc_url = "https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip"
        raw = urllib.request.urlopen(esc_url, timeout=60).read()
        zf = zipfile.ZipFile(io.BytesIO(raw))
        meta_bytes = zf.read("ESC-50-master/meta/esc50.csv").decode("utf-8")
        target_cats = {
            "crying_baby", "laughing", "siren", "car_horn",
            "engine", "rain", "clapping", "coughing", "footsteps",
        }
        counts = {c: 0 for c in target_cats}
        for row in csv.DictReader(io.StringIO(meta_bytes)):
            cat = row["category"]
            if cat in target_cats and counts[cat] < 8:
                fname = row["filename"]
                (non_scream_dir / f"esc50_{cat}_{fname}").write_bytes(
                    zf.read(f"ESC-50-master/audio/{fname}")
                )
                counts[cat] += 1

    # 3. Varun-310/SCREAM (72 Freesound real screams + 71 real non-screams)
    print("3/3 Downloading Varun-310/SCREAM (Freesound & Speech WAVs)...")
    scream_repo_url = "https://github.com/Varun-310/SCREAM/archive/refs/heads/main.zip"
    raw_s = urllib.request.urlopen(scream_repo_url, timeout=60).read()
    zf_s = zipfile.ZipFile(io.BytesIO(raw_s))
    for member in zf_s.namelist():
        if not member.endswith(".wav"):
            continue
        lower = member.lower()
        fname = Path(member).name
        if "/positive/" in lower:
            out_path = scream_dir / f"fs_pos_{fname}"
            if not out_path.exists():
                out_path.write_bytes(zf_s.read(member))
        elif "/negative/" in lower:
            out_path = non_scream_dir / f"fs_neg_{fname}"
            if not out_path.exists():
                out_path.write_bytes(zf_s.read(member))

    # Build dataset_manifest.csv
    manifest_path = paths.data_dir / "dataset_manifest.csv"
    rows_out = []
    for folder, label_str, label_int in (("scream", "scream", 1), ("non_scream", "non_scream", 0)):
        for wav_p in sorted((paths.samples_dir / folder).glob("*.wav")):
            try:
                sr, data = wavfile.read(str(wav_p))
                dur = round(len(data) / float(sr), 3)
            except Exception:
                sr, dur = 0, 0.0
            name = wav_p.name
            if name.startswith("ds_env_"):
                source, cat = "DynamicSuperb", label_str
            elif name.startswith("esc50_"):
                source = "ESC-50"
                parts = name.split("_")
                cat = "_".join(parts[1:-1]) if len(parts) > 2 else "environmental"
            else:
                source = "Freesound/SCREAM"
                cat = "scream" if label_int == 1 else "speech_or_laughter"
            rows_out.append({
                "filename": name,
                "label": label_str,
                "label_id": label_int,
                "source": source,
                "category": cat,
                "sample_rate": sr,
                "duration_sec": dur,
            })

    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["filename", "label", "label_id", "source", "category", "sample_rate", "duration_sec"],
        )
        writer.writeheader()
        writer.writerows(rows_out)

    n_sc = sum(1 for r in rows_out if r["label_id"] == 1)
    n_ns = sum(1 for r in rows_out if r["label_id"] == 0)
    print(f"Manifest saved: {manifest_path} | Total={len(rows_out)} ({n_sc} scream, {n_ns} non_scream)")


if __name__ == "__main__":
    main()
