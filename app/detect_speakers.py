
import argparse
from pathlib import Path

from app.config import RAW_DIR
from app.pipeline import run_pipeline


def main():
    parser = argparse.ArgumentParser(
        description="Estimate the number of speakers in an audio file."
    )
    parser.add_argument(
        "audio",
        nargs="?",
        default=str(RAW_DIR / "input.wav"),
        help="Path to an audio file (default: data/raw/input.wav)",
    )
    args = parser.parse_args()

    audio_path = Path(args.audio)

    if not audio_path.is_absolute():
        audio_path = Path.cwd() / audio_path

    result = run_pipeline(audio_path)

    print("\n========== SPEAKER IDENTIFICATION ==========")
    print("Input:", result["input_file"])
    print("Diarization segments:", result["diarization_segment_count"])
    print("Embedded segments:", result["embedded_segment_count"])
    print("Estimated speakers:", result["estimated_speaker_count"])
    print("Overlapping regions:", len(result["overlaps"]))
    print("Results saved to: results/speaker_results.json")
    print("============================================\n")


if __name__ == "__main__":
    main()