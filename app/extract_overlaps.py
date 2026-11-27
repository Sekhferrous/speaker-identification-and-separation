from pathlib import Path
import json
import subprocess


AUDIO_FILE = Path("data/processed/cleaned/cleaned_audio.wav")
OVERLAP_FILE = Path("data/processed/overlap/actual_overlaps.json")
OUTPUT_DIR = Path("data/processed/overlap/clips")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def extract_audio(input_file, output_file, start, end):
    duration = end - start

    command = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-ss",
        str(start),
        "-i",
        str(input_file),
        "-t",
        str(duration),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(output_file),
    ]

    subprocess.run(
        command,
        check=True,
    )


def main():
    print("=" * 50)
    print("       EXTRACT OVERLAP AUDIO")
    print("=" * 50)

    if not AUDIO_FILE.exists():
        raise FileNotFoundError(
            f"Audio not found: {AUDIO_FILE}"
        )

    if not OVERLAP_FILE.exists():
        raise FileNotFoundError(
            f"Overlap file not found: {OVERLAP_FILE}"
        )

    with open(
        OVERLAP_FILE,
        "r",
        encoding="utf-8"
    ) as f:
        data = json.load(f)

    overlaps = data["overlaps"]

    print(f"Overlap regions found: {len(overlaps)}")

    for index, overlap in enumerate(
        overlaps,
        start=1
    ):
        start = overlap["start"]
        end = overlap["end"]

        output_file = (
            OUTPUT_DIR /
            f"overlap_{index:03d}.wav"
        )

        print(
            f"{index}. "
            f"{start:.3f}s → {end:.3f}s"
        )

        extract_audio(
            AUDIO_FILE,
            output_file,
            start,
            end
        )

        print(f"   Saved: {output_file}")

    print("-" * 50)
    print("All overlap clips created.")
    print("=" * 50)


if __name__ == "__main__":
    main()