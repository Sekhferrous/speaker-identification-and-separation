from pathlib import Path
import csv
import subprocess

import torch


# ============================================================
# CONFIGURATION
# ============================================================

RAW_DIR = Path(r".\data\raw")

OUTPUT_DIR = Path(
    r".\data\processed\fine_voice_analysis"
)

REPORT_DIR = OUTPUT_DIR / "reports"
REGION_DIR = OUTPUT_DIR / "voice_regions"

SAMPLE_RATE = 16000

# Fine resolution:
WINDOW_MS = 20
HOP_MS = 10

WINDOW_SAMPLES = int(
    SAMPLE_RATE * WINDOW_MS / 1000
)

HOP_SAMPLES = int(
    SAMPLE_RATE * HOP_MS / 1000
)

# Activity thresholds
MIN_RMS = 0.008
MIN_PEAK = 0.05

# Minimum continuous voice duration
MIN_REGION_MS = 100


# ============================================================
# FIND AUDIO FILES
# ============================================================

def find_audio_files():

    extensions = [
        "*.wav",
        "*.mp3",
        "*.m4a",
        "*.flac",
        "*.ogg",
    ]

    files = []

    for extension in extensions:

        files.extend(
            RAW_DIR.glob(extension)
        )

    return sorted(files)


# ============================================================
# LOAD AUDIO USING FFMPEG
# ============================================================

def load_audio(audio_file):

    command = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(audio_file),
        "-f",
        "f32le",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "pipe:1",
    ]

    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )

    audio_bytes = result.stdout

    waveform = torch.frombuffer(
        audio_bytes,
        dtype=torch.float32,
    ).clone()

    return waveform


# ============================================================
# CALCULATE 20 MS FEATURES
# ============================================================

def analyze_frame(frame):

    rms = torch.sqrt(
        torch.mean(frame ** 2)
        + 1e-9
    ).item()

    peak = torch.max(
        torch.abs(frame)
    ).item()

    centered = (
        frame - torch.mean(frame)
    )

    zero_crossings = (
        (
            centered[:-1]
            * centered[1:]
        )
        < 0
    ).sum().item()

    return (
        rms,
        peak,
        zero_crossings,
    )


# ============================================================
# CLASSIFY FRAME
# ============================================================

def classify_frame(
    rms,
    peak,
):

    if (
        rms >= MIN_RMS
        or peak >= MIN_PEAK
    ):

        return "VOICE"

    return "SILENCE"


# ============================================================
# MERGE CONTINUOUS VOICE FRAMES
# ============================================================

def build_voice_regions(
    frames
):

    regions = []

    current_start = None
    current_end = None

    for frame in frames:

        start = frame["start"]
        end = frame["end"]
        label = frame["label"]

        if label == "VOICE":

            if current_start is None:

                current_start = start

            current_end = end

        else:

            if (
                current_start
                is not None
            ):

                duration_ms = (
                    current_end
                    - current_start
                ) * 1000

                if (
                    duration_ms
                    >= MIN_REGION_MS
                ):

                    regions.append(
                        {
                            "start":
                                current_start,
                            "end":
                                current_end,
                            "duration_ms":
                                duration_ms,
                        }
                    )

                current_start = None
                current_end = None

    # Handle final region

    if (
        current_start
        is not None
    ):

        duration_ms = (
            current_end
            - current_start
        ) * 1000

        if (
            duration_ms
            >= MIN_REGION_MS
        ):

            regions.append(
                {
                    "start":
                        current_start,
                    "end":
                        current_end,
                    "duration_ms":
                        duration_ms,
                }
            )

    return regions


# ============================================================
# SAVE FRAME REPORT
# ============================================================

def save_frame_report(
    frames,
    output_file,
):

    fieldnames = [
        "start_ms",
        "end_ms",
        "rms",
        "peak",
        "zero_crossings",
        "label",
    ]

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for frame in frames:

            writer.writerow(
                {
                    "start_ms":
                        round(
                            frame["start"]
                            * 1000,
                            3,
                        ),
                    "end_ms":
                        round(
                            frame["end"]
                            * 1000,
                            3,
                        ),
                    "rms":
                        round(
                            frame["rms"],
                            6,
                        ),
                    "peak":
                        round(
                            frame["peak"],
                            6,
                        ),
                    "zero_crossings":
                        frame[
                            "zero_crossings"
                        ],
                    "label":
                        frame["label"],
                }
            )


# ============================================================
# SAVE REGION REPORT
# ============================================================

def save_region_report(
    regions,
    output_file,
):

    fieldnames = [
        "region",
        "start_ms",
        "end_ms",
        "duration_ms",
    ]

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for index, region in enumerate(
            regions,
            1,
        ):

            writer.writerow(
                {
                    "region":
                        f"region_{index:04d}",
                    "start_ms":
                        round(
                            region["start"]
                            * 1000,
                            3,
                        ),
                    "end_ms":
                        round(
                            region["end"]
                            * 1000,
                            3,
                        ),
                    "duration_ms":
                        round(
                            region[
                                "duration_ms"
                            ],
                            3,
                        ),
                }
            )


# ============================================================
# PROCESS ONE FILE
# ============================================================

def process_file(
    audio_file,
):

    print()
    print("=" * 70)

    print(
        f"FILE: {audio_file.name}"
    )

    print("=" * 70)

    print(
        "Loading audio..."
    )

    waveform = load_audio(
        audio_file
    )

    total_samples = waveform.numel()

    duration = (
        total_samples
        / SAMPLE_RATE
    )

    print(
        f"Duration: "
        f"{duration:.3f} sec"
    )

    print(
        f"Frame size: "
        f"{WINDOW_MS} ms"
    )

    print(
        f"Hop size: "
        f"{HOP_MS} ms"
    )

    total_frames = 0

    voice_frames = 0
    silence_frames = 0

    frames = []

    position = 0

    print()
    print(
        "Scanning audio..."
    )

    while (
        position
        + WINDOW_SAMPLES
        <= total_samples
    ):

        frame = waveform[
            position:
            position + WINDOW_SAMPLES
        ]

        rms, peak, zero_crossings = (
            analyze_frame(frame)
        )

        label = classify_frame(
            rms,
            peak,
        )

        start = (
            position
            / SAMPLE_RATE
        )

        end = (
            position
            + WINDOW_SAMPLES
        ) / SAMPLE_RATE

        frames.append(
            {
                "start": start,
                "end": end,
                "rms": rms,
                "peak": peak,
                "zero_crossings":
                    zero_crossings,
                "label": label,
            }
        )

        total_frames += 1

        if label == "VOICE":

            voice_frames += 1

        else:

            silence_frames += 1

        position += HOP_SAMPLES

    # --------------------------------------------------------
    # BUILD CONTINUOUS VOICE REGIONS
    # --------------------------------------------------------

    regions = build_voice_regions(
        frames
    )

    # --------------------------------------------------------
    # OUTPUT FILES
    # --------------------------------------------------------

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REGION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    frame_report = (
        REPORT_DIR
        / f"{audio_file.stem}_20ms_frames.csv"
    )

    region_report = (
        REPORT_DIR
        / f"{audio_file.stem}_voice_regions.csv"
    )

    save_frame_report(
        frames,
        frame_report,
    )

    save_region_report(
        regions,
        region_report,
    )

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    voice_percentage = 0.0

    if total_frames > 0:

        voice_percentage = (
            voice_frames
            / total_frames
            * 100
        )

    print()
    print(
        "ANALYSIS RESULT"
    )

    print(
        f"Total 20 ms frames: "
        f"{total_frames}"
    )

    print(
        f"Voice frames: "
        f"{voice_frames}"
    )

    print(
        f"Silence frames: "
        f"{silence_frames}"
    )

    print(
        f"Voice activity: "
        f"{voice_percentage:.2f}%"
    )

    print(
        f"Continuous voice regions: "
        f"{len(regions)}"
    )

    print()
    print(
        f"Frame report: "
        f"{frame_report}"
    )

    print(
        f"Region report: "
        f"{region_report}"
    )

    return {
        "file":
            audio_file.name,
        "duration":
            round(
                duration,
                3,
            ),
        "frames":
            total_frames,
        "voice_frames":
            voice_frames,
        "silence_frames":
            silence_frames,
        "voice_percentage":
            round(
                voice_percentage,
                2,
            ),
        "voice_regions":
            len(regions),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)

    print(
        "       FINE VOICE ANALYSIS"
    )

    print("=" * 70)

    print()
    print(
        f"Resolution: "
        f"{WINDOW_MS} ms"
    )

    print(
        f"Hop: "
        f"{HOP_MS} ms"
    )

    audio_files = (
        find_audio_files()
    )

    print()
    print(
        f"Raw audio files found: "
        f"{len(audio_files)}"
    )

    if not audio_files:

        raise RuntimeError(
            "No audio files found."
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = []

    for index, audio_file in enumerate(
        audio_files,
        1,
    ):

        print()
        print("#" * 70)

        print(
            f"PROCESSING "
            f"{index}/{len(audio_files)}"
        )

        print("#" * 70)

        try:

            result = process_file(
                audio_file
            )

            results.append(
                result
            )

        except Exception as exc:

            print()
            print(
                f"ERROR: "
                f"{audio_file.name}"
            )

            print(exc)

            results.append(
                {
                    "file":
                        audio_file.name,
                    "duration":
                        "",
                    "frames":
                        "",
                    "voice_frames":
                        "",
                    "silence_frames":
                        "",
                    "voice_percentage":
                        "",
                    "voice_regions":
                        "",
                }
            )

    # --------------------------------------------------------
    # SUMMARY REPORT
    # --------------------------------------------------------

    summary_file = (
        OUTPUT_DIR
        / "fine_voice_summary.csv"
    )

    fieldnames = [
        "file",
        "duration",
        "frames",
        "voice_frames",
        "silence_frames",
        "voice_percentage",
        "voice_regions",
    ]

    with summary_file.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        writer.writerows(
            results
        )

    # --------------------------------------------------------
    # FINAL
    # --------------------------------------------------------

    print()
    print("=" * 70)

    print(
        "              FINAL SUMMARY"
    )

    print("=" * 70)

    for result in results:

        print()

        print(
            f"{result['file']}"
        )

        print(
            f"  Duration: "
            f"{result['duration']} sec"
        )

        print(
            f"  20 ms frames: "
            f"{result['frames']}"
        )

        print(
            f"  Voice frames: "
            f"{result['voice_frames']}"
        )

        print(
            f"  Voice regions: "
            f"{result['voice_regions']}"
        )

    print()
    print(
        f"Summary saved to:"
    )

    print(
        summary_file
    )

    print("=" * 70)


if __name__ == "__main__":

    main()