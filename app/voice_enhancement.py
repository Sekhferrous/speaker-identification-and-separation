from pathlib import Path
import subprocess
import sys


BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_DIR = BASE_DIR / "data" / "processed" / "final"
OUTPUT_DIR = BASE_DIR / "data" / "processed" / "enhanced"

SAMPLE_RATE = 16000


def run_ffmpeg(input_file: Path, output_file: Path):
    """
    Apply voice-focused audio enhancement.

    This stage:
    - converts to mono 16 kHz
    - removes DC offset
    - applies high-pass filtering
    - applies low-pass filtering
    - reduces steady background noise
    - applies gentle compression
    - normalizes voice level
    """

    output_file.parent.mkdir(parents=True, exist_ok=True)

    audio_filter = (
        "highpass=f=70,"
        "lowpass=f=7500,"
        "afftdn=nr=12:nf=-38,"
        "acompressor="
        "threshold=-24dB:"
        "ratio=3:"
        "attack=20:"
        "release=250:"
        "makeup=3,"
        "loudnorm=I=-16:TP=-1.5:LRA=7"
    )

    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_file),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-af",
        audio_filter,
        "-c:a",
        "pcm_s16le",
        str(output_file),
    ]

    print()
    print("=" * 60)
    print("VOICE ENHANCEMENT")
    print("=" * 60)
    print(f"Input : {input_file}")
    print(f"Output: {output_file}")
    print("-" * 60)

    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    if result.returncode != 0:
        print(result.stdout)
        raise RuntimeError("FFmpeg voice enhancement failed.")

    print("Enhancement completed successfully.")


def main():
    print("=" * 60)
    print("       SPEAKER VOICE ENHANCEMENT")
    print("=" * 60)

    if not INPUT_DIR.exists():
        print(f"ERROR: Input directory not found: {INPUT_DIR}")
        sys.exit(1)

    files = [
        INPUT_DIR / "speaker_1_final.wav",
        INPUT_DIR / "speaker_2_final.wav",
    ]

    found = False

    for input_file in files:
        if not input_file.exists():
            print(f"WARNING: Missing file: {input_file}")
            continue

        found = True

        output_file = OUTPUT_DIR / input_file.name

        run_ffmpeg(
            input_file,
            output_file,
        )

    if not found:
        print("ERROR: No final speaker audio files found.")
        sys.exit(1)

    print()
    print("=" * 60)
    print("ENHANCEMENT COMPLETE")
    print("=" * 60)
    print(f"Output directory:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()