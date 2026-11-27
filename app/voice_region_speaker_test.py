from pathlib import Path
import csv
import json

import torch
import torch.nn.functional as F
from speechbrain.inference.speaker import EncoderClassifier


# ============================================================
# CONFIG
# ============================================================

RAW_DIR = Path(r".\data\raw")

ANALYSIS_DIR = Path(
    r".\data\processed\fine_voice_analysis"
)

REPORT_DIR = ANALYSIS_DIR / "speaker_test"

MODEL_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"

SAMPLE_RATE = 16000

# Minimum speech duration used for speaker embedding
MIN_SEGMENT_SEC = 1.0

# Similarity threshold
# Higher = stricter speaker matching
SIMILARITY_THRESHOLD = 0.72


# ============================================================
# AUDIO FILES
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
        files.extend(RAW_DIR.glob(extension))

    return sorted(files)


# ============================================================
# LOAD ECAPA
# ============================================================

def load_model():

    print()
    print("=" * 70)
    print("       LOADING ECAPA-TDNN SPEAKER MODEL")
    print("=" * 70)

    model = EncoderClassifier.from_hparams(
        source=MODEL_SOURCE,
        savedir="models/speaker_encoder",
        run_opts={"device": "cpu"},
    )

    print("ECAPA model loaded.")

    return model


# ============================================================
# LOAD REGION CSV
# ============================================================

def load_regions(audio_file):

    region_file = (
        ANALYSIS_DIR
        / "reports"
        / f"{audio_file.stem}_voice_regions.csv"
    )

    if not region_file.exists():
        raise FileNotFoundError(
            f"Region report not found: {region_file}"
        )

    regions = []

    with region_file.open(
        "r",
        encoding="utf-8",
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            start_ms = float(
                row["start_ms"]
            )

            end_ms = float(
                row["end_ms"]
            )

            duration_ms = float(
                row["duration_ms"]
            )

            regions.append(
                {
                    "region":
                        row["region"],
                    "start_ms":
                        start_ms,
                    "end_ms":
                        end_ms,
                    "duration_ms":
                        duration_ms,
                }
            )

    return regions


# ============================================================
# LOAD AUDIO THROUGH SPEECHBRAIN
# ============================================================

def load_audio(
    model,
    audio_file,
    start_sec,
    end_sec,
):

    import subprocess

    duration = end_sec - start_sec

    command = [
        "ffmpeg",
        "-v",
        "error",
        "-ss",
        str(start_sec),
        "-t",
        str(duration),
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

    waveform = waveform.unsqueeze(0)

    return waveform


# ============================================================
# CREATE EMBEDDING
# ============================================================

def create_embedding(
    model,
    audio_file,
    start_sec,
    end_sec,
):

    waveform = load_audio(
        model,
        audio_file,
        start_sec,
        end_sec,
    )

    if waveform.shape[1] < int(
        SAMPLE_RATE * MIN_SEGMENT_SEC
    ):
        return None

    with torch.no_grad():

        embedding = model.encode_batch(
            waveform
        )

    embedding = embedding.squeeze()

    embedding = F.normalize(
        embedding,
        p=2,
        dim=0,
    )

    return embedding.cpu()


# ============================================================
# FIND BEST EXISTING SPEAKER
# ============================================================

def find_best_speaker(
    embedding,
    speaker_profiles,
):

    if not speaker_profiles:
        return None, 0.0

    best_speaker = None
    best_similarity = -1.0

    for speaker_id, profile in (
        speaker_profiles.items()
    ):

        similarity = torch.dot(
            embedding,
            profile,
        ).item()

        if similarity > best_similarity:

            best_similarity = similarity
            best_speaker = speaker_id

    return (
        best_speaker,
        best_similarity,
    )


# ============================================================
# PROCESS ONE AUDIO
# ============================================================

def process_audio(
    model,
    audio_file,
):

    print()
    print("=" * 70)
    print(f"FILE: {audio_file.name}")
    print("=" * 70)

    regions = load_regions(
        audio_file
    )

    print(
        f"Voice regions found: "
        f"{len(regions)}"
    )

    speaker_profiles = {}

    assignments = []

    skipped = 0

    for index, region in enumerate(
        regions,
        1,
    ):

        start_sec = (
            region["start_ms"] / 1000
        )

        end_sec = (
            region["end_ms"] / 1000
        )

        duration = (
            end_sec - start_sec
        )

        print(
            f"[{index:03d}/{len(regions):03d}] "
            f"{start_sec:.3f}s - "
            f"{end_sec:.3f}s "
            f"({duration:.3f}s)",
            end="",
        )

        if duration < MIN_SEGMENT_SEC:

            print(
                " -> TOO SHORT"
            )

            skipped += 1

            continue

        try:

            embedding = create_embedding(
                model,
                audio_file,
                start_sec,
                end_sec,
            )

        except Exception as exc:

            print(
                f" -> ERROR: {exc}"
            )

            skipped += 1

            continue

        if embedding is None:

            print(
                " -> TOO SHORT"
            )

            skipped += 1

            continue

        # ----------------------------------------------------
        # Compare with existing speakers
        # ----------------------------------------------------

        best_speaker, similarity = (
            find_best_speaker(
                embedding,
                speaker_profiles,
            )
        )

        # ----------------------------------------------------
        # Create new speaker
        # ----------------------------------------------------

        if (
            best_speaker is None
            or similarity
            < SIMILARITY_THRESHOLD
        ):

            speaker_number = (
                len(speaker_profiles) + 1
            )

            speaker_id = (
                f"speaker_{speaker_number}"
            )

            speaker_profiles[
                speaker_id
            ] = embedding

            similarity = 1.0

            print(
                f" -> NEW {speaker_id}"
            )

        else:

            speaker_id = best_speaker

            # Update speaker profile
            old_profile = (
                speaker_profiles[
                    speaker_id
                ]
            )

            new_profile = (
                old_profile + embedding
            )

            new_profile = F.normalize(
                new_profile,
                p=2,
                dim=0,
            )

            speaker_profiles[
                speaker_id
            ] = new_profile

            print(
                f" -> {speaker_id} "
                f"(similarity={similarity:.4f})"
            )

        assignments.append(
            {
                "region":
                    region["region"],
                "start_ms":
                    region["start_ms"],
                "end_ms":
                    region["end_ms"],
                "duration_ms":
                    region["duration_ms"],
                "speaker":
                    speaker_id,
                "similarity":
                    round(
                        similarity,
                        4,
                    ),
            }
        )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv_file = (
        REPORT_DIR
        / f"{audio_file.stem}_speaker_regions.csv"
    )

    with csv_file.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        fieldnames = [
            "region",
            "start_ms",
            "end_ms",
            "duration_ms",
            "speaker",
            "similarity",
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        writer.writerows(
            assignments
        )

    # ========================================================
    # SUMMARY
    # ========================================================

    summary = {
        "file":
            audio_file.name,
        "voice_regions":
            len(regions),
        "analysed_regions":
            len(assignments),
        "skipped_regions":
            skipped,
        "estimated_speakers":
            len(speaker_profiles),
        "speakers":
            sorted(
                speaker_profiles.keys()
            ),
    }

    json_file = (
        REPORT_DIR
        / f"{audio_file.stem}_speaker_summary.json"
    )

    with json_file.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
        )

    print()
    print(
        f"Estimated speakers: "
        f"{len(speaker_profiles)}"
    )

    print(
        f"Analysed regions: "
        f"{len(assignments)}"
    )

    print(
        f"Skipped regions: "
        f"{skipped}"
    )

    print(
        f"Region report: "
        f"{csv_file}"
    )

    print(
        f"Summary: "
        f"{json_file}"
    )

    return summary


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("       VOICE REGION SPEAKER TEST")
    print("=" * 70)

    print()
    print(
        f"Similarity threshold: "
        f"{SIMILARITY_THRESHOLD}"
    )

    audio_files = find_audio_files()

    print()
    print(
        f"Raw audio files found: "
        f"{len(audio_files)}"
    )

    if not audio_files:

        raise RuntimeError(
            "No raw audio files found."
        )

    model = load_model()

    results = []

    for index, audio_file in enumerate(
        audio_files,
        1,
    ):

        print()
        print(
            f"PROCESSING "
            f"{index}/{len(audio_files)}"
        )

        try:

            result = process_audio(
                model,
                audio_file,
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

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print()
    print("=" * 70)
    print("              FINAL SPEAKER SUMMARY")
    print("=" * 70)

    for result in results:

        print()
        print(
            f"{result['file']}"
        )

        print(
            f"  Voice regions: "
            f"{result['voice_regions']}"
        )

        print(
            f"  Analysed: "
            f"{result['analysed_regions']}"
        )

        print(
            f"  Estimated speakers: "
            f"{result['estimated_speakers']}"
        )

        print(
            f"  Speakers: "
            f"{', '.join(result['speakers'])}"
        )

    print()
    print("=" * 70)


if __name__ == "__main__":
    main()