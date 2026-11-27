from pathlib import Path
import json

from app.diarization import SpeakerDiarizer


AUDIO_FILE = Path(
    "data/processed/cleaned/cleaned_audio.wav"
)

OUTPUT_FILE = Path(
    "data/processed/vad/diarization_result.json"
)


def main():

    print("=" * 60)
    print("             SPEAKER DIARIZATION")
    print("=" * 60)

    if not AUDIO_FILE.exists():
        raise FileNotFoundError(
            f"Audio not found: {AUDIO_FILE}"
        )

    print(f"Audio: {AUDIO_FILE}")
    print()
    print("Loading pyannote diarization model...")

    diarizer = SpeakerDiarizer()

    print("Model loaded.")
    print()
    print("Analyzing speakers...")
    print()

    segments = diarizer.diarize(
        AUDIO_FILE
    )

    if not segments:
        print("No speaker segments detected.")
        return

    speakers = sorted(
        {
            segment["speaker"]
            for segment in segments
        }
    )

    print("=" * 60)
    print("DIARIZATION RESULT")
    print("=" * 60)

    print(
        f"Speakers detected: {len(speakers)}"
    )

    print()

    for index, segment in enumerate(
        segments,
        start=1,
    ):

        print(
            f"{index:02d}. "
            f"{segment['start']:.3f}s → "
            f"{segment['end']:.3f}s   "
            f"{segment['speaker']}"
        )

    # Save result
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    result = {
        "audio": str(AUDIO_FILE),
        "speakers": speakers,
        "segments": segments,
    }

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            result,
            file,
            indent=4
        )

    print()
    print("=" * 60)
    print("RESULT SAVED")
    print("=" * 60)
    print(
        f"File: {OUTPUT_FILE}"
    )


if __name__ == "__main__":
    main()