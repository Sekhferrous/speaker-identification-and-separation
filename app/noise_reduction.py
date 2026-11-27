from pathlib import Path
import subprocess


SEPARATED_DIR = Path("data/processed/separated")
CLEANED_DIR = Path("data/processed/cleaned_speakers")

CLEANED_DIR.mkdir(
    parents=True,
    exist_ok=True
)


def reduce_noise(input_file, output_file):
    """
    Reduce background noise using FFmpeg.
    """

    print(f"Processing: {input_file.name}")

    command = [
        "ffmpeg",
        "-y",
        "-v",
        "error",

        "-i",
        str(input_file),

        # Audio noise reduction
        "-af",
        "afftdn=nr=18:nf=-35",

        # Output format
        "-ar",
        "16000",
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",

        str(output_file),
    ]

    subprocess.run(
        command,
        check=True
    )

    print(
        f"Clean audio created: {output_file}"
    )


def main():

    print("=" * 45)
    print("        SPEAKER NOISE REDUCTION")
    print("=" * 45)

    speaker_files = sorted(
        SEPARATED_DIR.glob("speaker_*.wav")
    )

    if not speaker_files:
        raise FileNotFoundError(
            "No speaker audio found in "
            f"{SEPARATED_DIR}"
        )

    print(
        f"Speaker files found: "
        f"{len(speaker_files)}"
    )

    print("-" * 45)

    for speaker_file in speaker_files:

        output_file = (
            CLEANED_DIR /
            f"{speaker_file.stem}_clean.wav"
        )

        reduce_noise(
            speaker_file,
            output_file
        )

        print()

    print("=" * 45)
    print("        NOISE REDUCTION COMPLETE")
    print("=" * 45)

    print(
        f"Output folder: {CLEANED_DIR}"
    )


if __name__ == "__main__":
    main()