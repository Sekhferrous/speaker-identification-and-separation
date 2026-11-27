from pathlib import Path
import csv
import numpy as np
import soundfile as sf

from app.speaker_encoder import load_audio


# ============================================================
# CONFIG
# ============================================================

INPUT_AUDIO = Path(
    r".\data\raw\new(2).mp3"
)

OUTPUT_DIR = Path(
    r".\data\processed\millisecond_test"
)

SAMPLE_RATE = 16000

# 20 milliseconds
WINDOW_MS = 20

# 10 milliseconds hop
HOP_MS = 10


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("       MILLISECOND VOICE TEST")
    print("=" * 60)

    if not INPUT_AUDIO.exists():
        raise FileNotFoundError(
            f"Audio not found: {INPUT_AUDIO}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print(f"Input audio: {INPUT_AUDIO.name}")
    print(f"Window: {WINDOW_MS} ms")
    print(f"Hop: {HOP_MS} ms")
    print(f"Sample rate: {SAMPLE_RATE} Hz")

    # --------------------------------------------------------
    # LOAD AUDIO
    # --------------------------------------------------------

    print()
    print("Loading audio...")

    waveform = load_audio(
        INPUT_AUDIO
    )

    audio = waveform.squeeze().numpy()

    total_samples = len(audio)

    duration = (
        total_samples / SAMPLE_RATE
    )

    print(
        f"Duration: {duration:.3f} seconds"
    )

    # --------------------------------------------------------
    # CONVERT MS TO SAMPLES
    # --------------------------------------------------------

    window_samples = int(
        SAMPLE_RATE
        * WINDOW_MS
        / 1000
    )

    hop_samples = int(
        SAMPLE_RATE
        * HOP_MS
        / 1000
    )

    print()
    print(
        f"Window samples: {window_samples}"
    )

    print(
        f"Hop samples: {hop_samples}"
    )

    # --------------------------------------------------------
    # CREATE CSV
    # --------------------------------------------------------

    csv_file = (
        OUTPUT_DIR
        / "millisecond_analysis.csv"
    )

    rows = []

    # --------------------------------------------------------
    # CREATE WINDOWS
    # --------------------------------------------------------

    start = 0
    index = 0

    print()
    print(
        "Creating small voice windows..."
    )

    while (
        start + window_samples
        <= total_samples
    ):

        end = (
            start + window_samples
        )

        chunk = audio[
            start:end
        ]

        start_time = (
            start / SAMPLE_RATE
        )

        end_time = (
            end / SAMPLE_RATE
        )

        # ----------------------------------------------------
        # SIGNAL MEASUREMENTS
        # ----------------------------------------------------

        rms = float(
            np.sqrt(
                np.mean(
                    chunk ** 2
                )
            )
        )

        peak = float(
            np.max(
                np.abs(chunk)
            )
        )

        zero_crossings = int(
            np.sum(
                np.diff(
                    np.signbit(chunk)
                )
            )
        )

        # ----------------------------------------------------
        # SIMPLE ACTIVITY CHECK
        # ----------------------------------------------------

        if rms < 0.005:
            activity = "SILENCE"
        elif rms < 0.02:
            activity = "LOW"
        else:
            activity = "VOICE"

        rows.append(
            {
                "index": index,
                "start_ms": round(
                    start_time * 1000,
                    3,
                ),
                "end_ms": round(
                    end_time * 1000,
                    3,
                ),
                "duration_ms": WINDOW_MS,
                "rms": rms,
                "peak": peak,
                "zero_crossings": zero_crossings,
                "activity": activity,
            }
        )

        # ----------------------------------------------------
        # SAVE EVERY 100th WINDOW
        # ----------------------------------------------------

        if index % 100 == 0:

            chunk_file = (
                OUTPUT_DIR
                / f"chunk_{index:06d}.wav"
            )

            sf.write(
                chunk_file,
                chunk,
                SAMPLE_RATE,
            )

        index += 1

        start += hop_samples

    # --------------------------------------------------------
    # SAVE CSV
    # --------------------------------------------------------

    with open(
        csv_file,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "index",
                "start_ms",
                "end_ms",
                "duration_ms",
                "rms",
                "peak",
                "zero_crossings",
                "activity",
            ],
        )

        writer.writeheader()

        writer.writerows(
            rows
        )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    total_windows = len(rows)

    voice_windows = sum(
        1
        for row in rows
        if row["activity"] == "VOICE"
    )

    low_windows = sum(
        1
        for row in rows
        if row["activity"] == "LOW"
    )

    silence_windows = sum(
        1
        for row in rows
        if row["activity"] == "SILENCE"
    )

    print()
    print("=" * 60)
    print("              TEST RESULT")
    print("=" * 60)

    print(
        f"Total windows : {total_windows}"
    )

    print(
        f"Voice windows : {voice_windows}"
    )

    print(
        f"Low windows   : {low_windows}"
    )

    print(
        f"Silence       : {silence_windows}"
    )

    print()
    print(
        f"Analysis CSV:"
    )

    print(
        csv_file
    )

    print("=" * 60)


if __name__ == "__main__":
    main()