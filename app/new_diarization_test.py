from pathlib import Path
import subprocess
import torch

from pyannote.audio import Pipeline

from app.config import HF_TOKEN


# ============================================================
# NEW PYANNOTE DIARIZATION MODEL TEST
# ============================================================

INPUT_FILE = Path(
    r".\data\raw\WhatsApp Audio 2026-10-06 at 3.04.25 PM.mp3"
)

MODEL = "pyannote/speaker-diarization-community-1"


def convert_to_wav(input_file):
    output_file = Path(
        r".\data\processed\new_diarization_test\input_16k.wav"
    )

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print("Converting audio to 16 kHz mono WAV...")

    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_file),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-sample_fmt",
        "s16",
        str(output_file),
    ]

    subprocess.run(
        command,
        check=True,
    )

    print(f"Converted: {output_file}")

    return output_file


def main():

    print("=" * 70)
    print("        NEW PYANNOTE DIARIZATION MODEL TEST")
    print("=" * 70)

    print()
    print(f"Input : {INPUT_FILE}")
    print(f"Model : {MODEL}")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input audio not found:\n{INPUT_FILE}"
        )

    if not HF_TOKEN:
        raise RuntimeError(
            "HF_TOKEN is missing from .env"
        )

    # --------------------------------------------------------
    # Convert audio
    # --------------------------------------------------------

    wav_file = convert_to_wav(INPUT_FILE)

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    print()
    print("Loading new Pyannote model...")
    print("This may take some time on first run.")

    pipeline = Pipeline.from_pretrained(
        MODEL,
        token=HF_TOKEN,
    )

    if pipeline is None:
        raise RuntimeError(
            "Could not load Pyannote Community-1 model."
        )

    if torch.cuda.is_available():
        pipeline.to(torch.device("cuda"))
        print("Using CUDA GPU")
    else:
        print("Using CPU")

    print("Model loaded successfully.")

    # --------------------------------------------------------
    # Run diarization
    # --------------------------------------------------------

    print()
    print("Running diarization...")
    print()

    result = pipeline(
        str(wav_file)
    )

    annotation = getattr(
        result,
        "speaker_diarization",
        result,
    )

    # --------------------------------------------------------
    # Collect speaker information
    # --------------------------------------------------------

    segments = []

    for turn, _, speaker in annotation.itertracks(
        yield_label=True
    ):

        start = float(turn.start)
        end = float(turn.end)

        if end <= start:
            continue

        segments.append(
            {
                "start": start,
                "end": end,
                "duration": end - start,
                "speaker": str(speaker),
            }
        )

    speakers = sorted(
        set(
            segment["speaker"]
            for segment in segments
        )
    )

    # --------------------------------------------------------
    # Print result
    # --------------------------------------------------------

    print("=" * 70)
    print("                    RESULT")
    print("=" * 70)

    print()
    print(f"Total segments : {len(segments)}")
    print(f"Speakers found : {len(speakers)}")

    print()
    print("Speaker list:")

    for speaker in speakers:
        print(f"  {speaker}")

    print()
    print("-" * 70)
    print("TIMELINE")
    print("-" * 70)

    for index, segment in enumerate(
        segments,
        start=1,
    ):

        print(
            f"{index:03d} | "
            f"{segment['start']:8.3f}s -> "
            f"{segment['end']:8.3f}s | "
            f"{segment['duration']:6.3f}s | "
            f"{segment['speaker']}"
        )

    # --------------------------------------------------------
    # Save CSV
    # --------------------------------------------------------

    import csv

    output_csv = Path(
        r".\data\processed\new_diarization_test"
        r"\whatsapp_diarization.csv"
    )

    with output_csv.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        writer = csv.writer(file)

        writer.writerow(
            [
                "start_seconds",
                "end_seconds",
                "duration_seconds",
                "speaker",
            ]
        )

        for segment in segments:

            writer.writerow(
                [
                    f"{segment['start']:.3f}",
                    f"{segment['end']:.3f}",
                    f"{segment['duration']:.3f}",
                    segment["speaker"],
                ]
            )

    print()
    print("=" * 70)
    print("TEST COMPLETE")
    print("=" * 70)

    print()
    print(f"Detected speakers : {len(speakers)}")
    print(f"CSV saved         : {output_csv}")

    print()
    print("EXPECTED:")
    print("Actual speakers   : 3")

    if len(speakers) == 3:
        print()
        print(">>> SUCCESS: Model detected exactly 3 speakers.")
    else:
        print()
        print(
            f">>> REVIEW: Model detected {len(speakers)} "
            f"instead of expected 3."
        )

    print("=" * 70)


if __name__ == "__main__":
    main()