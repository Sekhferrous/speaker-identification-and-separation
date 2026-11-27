from pathlib import Path
from app.diarization import SpeakerDiarizer

CHUNKS = Path(r".\data\processed\new2_test\chunks")

files = sorted(CHUNKS.glob("chunk_*.wav"))

print("=" * 60)
print("CHUNK-BY-CHUNK SPEAKER ANALYSIS")
print("=" * 60)
print("Chunks found:", len(files))
print()

diarizer = SpeakerDiarizer()

all_speakers = set()

for i, audio in enumerate(files, 1):

    try:
        segments = diarizer.diarize(audio)

        speakers = sorted(
            set(x["speaker"] for x in segments)
        )

        print(
            f"[{i:02d}/{len(files)}] "
            f"{audio.name} -> "
            f"{len(speakers)} speaker(s): "
            f"{', '.join(speakers) if speakers else 'NONE'}"
        )

        all_speakers.update(speakers)

    except Exception as exc:
        print(
            f"[{i:02d}/{len(files)}] "
            f"{audio.name} -> ERROR: {exc}"
        )

print()
print("=" * 60)
print("FINAL CHUNK ANALYSIS")
print("=" * 60)
print("Unique speaker labels detected:", len(all_speakers))
print("Labels:", sorted(all_speakers))
print("=" * 60)
