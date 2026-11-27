from pathlib import Path
from app.diarization import SpeakerDiarizer

audio = Path(r".\data\processed\new_test\input_16k.wav")

print("=" * 60)
print("NEW AUDIO SPEAKER DETECTION")
print("=" * 60)
print("Audio:", audio)

diarizer = SpeakerDiarizer()

print()
print("Analyzing...")
segments = diarizer.diarize(audio)

speakers = sorted(set(x["speaker"] for x in segments))

print()
print("=" * 60)
print("RESULT")
print("=" * 60)
print("Speakers detected:", len(speakers))
print()

for x in segments:
    print(
        f"{x['start']:.2f}s -> "
        f"{x['end']:.2f}s : "
        f"{x['speaker']}"
    )

print("=" * 60)
