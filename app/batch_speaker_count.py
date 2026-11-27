from pathlib import Path
from app.diarization import SpeakerDiarizer
import csv

DATASET = Path(r".\data\dataset\SLR162\audio-for-forensic-and-multi-speaker-separation")
OUTPUT = Path(r".\data\processed\dataset_test\speaker_count_report.csv")

audio_files = sorted(DATASET.glob("audio_*.wav"))

print("=" * 60)
print("       SLR162 BATCH SPEAKER COUNT TEST")
print("=" * 60)
print(f"Audio files found: {len(audio_files)}")
print()

if len(audio_files) == 0:
    raise RuntimeError("No audio_*.wav files found in the SLR162 dataset folder.")

diarizer = SpeakerDiarizer()
results = []

for index, audio in enumerate(audio_files, 1):
    print(f"[{index}/{len(audio_files)}] Testing {audio.name} ...")

    try:
        segments = diarizer.diarize(audio)

        speakers = sorted(
            set(segment["speaker"] for segment in segments)
        )

        count = len(speakers)

        print(f"       -> {count} speakers")

        results.append({
            "file": audio.name,
            "speakers": count,
            "status": "OK"
        })

    except Exception as exc:
        print(f"       -> ERROR: {exc}")

        results.append({
            "file": audio.name,
            "speakers": "",
            "status": f"ERROR: {exc}"
        })

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["file", "speakers", "status"]
    )
    writer.writeheader()
    writer.writerows(results)

print()
print("=" * 60)
print("             FINAL RESULT")
print("=" * 60)

for result in results:
    print(
        f"{result['file']:15} -> "
        f"{result['speakers']} speakers"
    )

print()
print(f"Report saved to: {OUTPUT}")
print("=" * 60)
