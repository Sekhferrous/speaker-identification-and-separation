from pathlib import Path
import json
import wave
import numpy as np


# ============================================================
# PATH CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = (
    BASE_DIR
    / "data"
    / "processed"
)

CLEANED_AUDIO = (
    PROCESSED_DIR
    / "cleaned"
    / "cleaned_audio.wav"
)

VAD_JSON = (
    PROCESSED_DIR
    / "vad"
    / "speech_regions.json"
)

CLUSTERS_JSON = (
    PROCESSED_DIR
    / "clusters"
    / "speaker_clusters.json"
)

OVERLAP_JSON = (
    PROCESSED_DIR
    / "overlap"
    / "actual_overlaps.json"
)

MATCHING_JSON = (
    PROCESSED_DIR
    / "overlap"
    / "matching"
    / "overlap_speaker_matching.json"
)

# IMPORTANT:
# SepFormer outputs were converted from 8000 Hz to 16000 Hz.
OVERLAP_SEPARATED_DIR = (
    PROCESSED_DIR
    / "overlap"
    / "separated_16k"
)

FINAL_DIR = (
    PROCESSED_DIR
    / "final"
)

SAMPLE_RATE = 16000


# ============================================================
# WAV LOAD
# ============================================================

def load_wav(path):

    path = Path(path)

    with wave.open(str(path), "rb") as wf:

        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        sample_rate = wf.getframerate()
        frame_count = wf.getnframes()

        if sample_rate != SAMPLE_RATE:
            raise ValueError(
                f"Expected {SAMPLE_RATE} Hz: "
                f"{path} "
                f"(found {sample_rate} Hz)"
            )

        if channels != 1:
            raise ValueError(
                f"Expected mono audio: "
                f"{path} "
                f"(found {channels} channels)"
            )

        if sample_width != 2:
            raise ValueError(
                f"Expected 16-bit PCM WAV: "
                f"{path}"
            )

        raw = wf.readframes(frame_count)

    audio = (
        np.frombuffer(
            raw,
            dtype=np.int16
        )
        .astype(np.float32)
        / 32768.0
    )

    return audio


# ============================================================
# WAV SAVE
# ============================================================

def save_wav(path, audio):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    audio = np.asarray(
        audio,
        dtype=np.float32
    )

    audio = np.clip(
        audio,
        -1.0,
        1.0
    )

    pcm = (
        audio * 32767.0
    ).astype(np.int16)

    with wave.open(str(path), "wb") as wf:

        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)

        wf.writeframes(
            pcm.tobytes()
        )


# ============================================================
# LOAD JSON
# ============================================================

def load_json(path):

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as f:

        return json.load(f)


# ============================================================
# CHECK OVERLAP
# ============================================================

def is_overlapping(
    start,
    end,
    overlap_start,
    overlap_end
):

    return (
        start < overlap_end
        and end > overlap_start
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("           FINAL SPEAKER RECONSTRUCTION")
    print("=" * 60)

    # ========================================================
    # ORIGINAL AUDIO
    # ========================================================

    print(
        "Loading original timeline audio..."
    )

    original_audio = load_wav(
        CLEANED_AUDIO
    )

    total_samples = len(
        original_audio
    )

    duration = (
        total_samples / SAMPLE_RATE
    )

    print(
        f"Original duration: "
        f"{duration:.3f} seconds"
    )

    print(
        f"Sample rate: "
        f"{SAMPLE_RATE} Hz"
    )

    # ========================================================
    # SPEAKER CLUSTERS
    # ========================================================

    print(
        "Loading speaker cluster information..."
    )

    cluster_data = load_json(
        CLUSTERS_JSON
    )

    speaker_segments = {
        "speaker_1": [],
        "speaker_2": []
    }

    for segment_id, info in cluster_data.items():

        speaker = info.get(
            "speaker"
        )

        segment_file = info.get(
            "segment"
        )

        if speaker not in speaker_segments:
            continue

        if not segment_file:
            continue

        wav_name = (
            Path(segment_file)
            .with_suffix(".wav")
            .name
        )

        speaker_segments[speaker].append(
            {
                "segment_id": int(
                    segment_id.split("_")[-1]
                ),
                "file": wav_name
            }
        )

    print(
        f"Speaker 1 segments: "
        f"{len(speaker_segments['speaker_1'])}"
    )

    print(
        f"Speaker 2 segments: "
        f"{len(speaker_segments['speaker_2'])}"
    )

    # ========================================================
    # VAD INFORMATION
    # ========================================================

    print(
        "Loading VAD information..."
    )

    vad_data = load_json(
        VAD_JSON
    )

    segment_times = {}

    # speech_regions.json is:
    #
    # [
    #   {
    #       "segment_id": 1,
    #       "start": 5.218,
    #       "end": 6.430
    #   }
    # ]

    if isinstance(vad_data, list):

        for item in vad_data:

            segment_id = item.get(
                "segment_id"
            )

            start = item.get(
                "start"
            )

            end = item.get(
                "end"
            )

            if (
                segment_id is None
                or start is None
                or end is None
            ):
                continue

            segment_times[
                int(segment_id)
            ] = (
                float(start),
                float(end)
            )

    print(
        f"Segment timestamps loaded: "
        f"{len(segment_times)}"
    )

    # ========================================================
    # OVERLAP INFORMATION
    # ========================================================

    print(
        "Loading overlap information..."
    )

    overlap_data = load_json(
        OVERLAP_JSON
    )

    overlap_regions = []

    # actual_overlaps.json is:
    #
    # {
    #     "audio": "...",
    #     "total_overlap_regions": 4,
    #     "overlaps": [...]
    # }

    overlaps_list = overlap_data.get(
        "overlaps",
        []
    )

    for item in overlaps_list:

        start = item.get(
            "start"
        )

        end = item.get(
            "end"
        )

        if start is None or end is None:
            continue

        overlap_regions.append(
            (
                float(start),
                float(end)
            )
        )

    print(
        f"Overlap regions loaded: "
        f"{len(overlap_regions)}"
    )

    # ========================================================
    # MATCHING INFORMATION
    # ========================================================

    print(
        "Loading overlap speaker matching..."
    )

    matching_data = load_json(
        MATCHING_JSON
    )

    print(
        f"Matching records loaded: "
        f"{len(matching_data)}"
    )

    # ========================================================
    # EMPTY SPEAKER TIMELINES
    # ========================================================

    speaker_audio = {

        "speaker_1":
            np.zeros(
                total_samples,
                dtype=np.float32
            ),

        "speaker_2":
            np.zeros(
                total_samples,
                dtype=np.float32
            )
    }

    # ========================================================
    # ADD NORMAL SPEAKER SEGMENTS
    # ========================================================

    print("-" * 60)
    print(
        "Adding normal speaker segments..."
    )

    normal_counts = {
        "speaker_1": 0,
        "speaker_2": 0
    }

    for speaker in (
        "speaker_1",
        "speaker_2"
    ):

        for item in speaker_segments[speaker]:

            segment_id = item[
                "segment_id"
            ]

            wav_name = item[
                "file"
            ]

            if segment_id not in segment_times:
                print(
                    f"WARNING: No VAD timestamp "
                    f"for segment {segment_id}"
                )
                continue

            start_sec, end_sec = (
                segment_times[segment_id]
            )

            # ------------------------------------------------
            # Skip segments that contain overlap
            # ------------------------------------------------

            overlap_found = False

            for (
                overlap_start,
                overlap_end
            ) in overlap_regions:

                if is_overlapping(
                    start_sec,
                    end_sec,
                    overlap_start,
                    overlap_end
                ):

                    overlap_found = True
                    break

            if overlap_found:

                print(
                    f"Skipping overlap segment: "
                    f"{wav_name}"
                )

                continue

            segment_path = (
                PROCESSED_DIR
                / "segments"
                / wav_name
            )

            if not segment_path.exists():

                print(
                    f"WARNING: Missing segment: "
                    f"{segment_path}"
                )

                continue

            audio = load_wav(
                segment_path
            )

            start_sample = int(
                start_sec
                * SAMPLE_RATE
            )

            end_sample = (
                start_sample
                + len(audio)
            )

            if start_sample < 0:
                start_sample = 0

            if end_sample > total_samples:
                end_sample = total_samples

            usable_length = (
                end_sample
                - start_sample
            )

            if usable_length <= 0:
                continue

            speaker_audio[speaker][
                start_sample:end_sample
            ] += audio[
                :usable_length
            ]

            normal_counts[speaker] += 1

    print(
        f"Speaker 1 normal segments added: "
        f"{normal_counts['speaker_1']}"
    )

    print(
        f"Speaker 2 normal segments added: "
        f"{normal_counts['speaker_2']}"
    )

    # ========================================================
    # ADD SEPARATED OVERLAP AUDIO
    # ========================================================

    print("-" * 60)
    print(
        "Adding separated overlap audio..."
    )

    reconstructed_overlaps = 0

    for index, (
        overlap_start,
        overlap_end
    ) in enumerate(
        overlap_regions,
        start=1
    ):

        overlap_name = (
            f"overlap_{index:03d}"
        )

        print()
        print(
            f"{overlap_name}: "
            f"{overlap_start:.3f} -> "
            f"{overlap_end:.3f} "
            f"("
            f"{overlap_end - overlap_start:.3f}s"
            f")"
        )

        record = matching_data.get(
            overlap_name
        )

        if record is None:

            print(
                f"WARNING: Matching record "
                f"not found for {overlap_name}"
            )

            continue

        sources = record.get(
            "sources",
            []
        )

        if not sources:

            print(
                f"WARNING: No separated sources "
                f"for {overlap_name}"
            )

            continue

        target_length = int(
            (
                overlap_end
                - overlap_start
            )
            * SAMPLE_RATE
        )

        for source in sources:

            source_file = source.get(
                "file"
            )

            matched_speaker = source.get(
                "matched_speaker"
            )

            if not source_file:
                continue

            if matched_speaker not in {
                "speaker_1",
                "speaker_2"
            }:

                print(
                    f"WARNING: Invalid speaker: "
                    f"{matched_speaker}"
                )

                continue

            source_path = (
                OVERLAP_SEPARATED_DIR
                / source_file
            )

            if not source_path.exists():

                print(
                    f"WARNING: Missing separated file: "
                    f"{source_path}"
                )

                continue

            print(
                f"  {source_file} "
                f"-> {matched_speaker}"
            )

            source_audio = load_wav(
                source_path
            )

            # ------------------------------------------------
            # Match exact overlap duration
            # ------------------------------------------------

            if len(source_audio) > target_length:

                source_audio = source_audio[
                    :target_length
                ]

            elif len(source_audio) < target_length:

                padded = np.zeros(
                    target_length,
                    dtype=np.float32
                )

                padded[
                    :len(source_audio)
                ] = source_audio

                source_audio = padded

            start_sample = int(
                overlap_start
                * SAMPLE_RATE
            )

            end_sample = (
                start_sample
                + len(source_audio)
            )

            if start_sample < 0:
                start_sample = 0

            if end_sample > total_samples:
                end_sample = total_samples

            usable_length = (
                end_sample
                - start_sample
            )

            if usable_length <= 0:
                continue

            speaker_audio[
                matched_speaker
            ][
                start_sample:end_sample
            ] += source_audio[
                :usable_length
            ]

        reconstructed_overlaps += 1

    print()
    print(
        f"Overlap regions reconstructed: "
        f"{reconstructed_overlaps}"
    )

    # ========================================================
    # NORMALIZE
    # ========================================================

    print("-" * 60)
    print(
        "Normalizing final speaker tracks..."
    )

    for speaker in (
        "speaker_1",
        "speaker_2"
    ):

        audio = speaker_audio[speaker]

        peak = np.max(
            np.abs(audio)
        )

        if peak > 0:

            audio = (
                audio / peak
            ) * 0.95

        speaker_audio[speaker] = audio

    # ========================================================
    # SAVE FINAL AUDIO
    # ========================================================

    FINAL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    speaker_1_path = (
        FINAL_DIR
        / "speaker_1_final.wav"
    )

    speaker_2_path = (
        FINAL_DIR
        / "speaker_2_final.wav"
    )

    save_wav(
        speaker_1_path,
        speaker_audio["speaker_1"]
    )

    save_wav(
        speaker_2_path,
        speaker_audio["speaker_2"]
    )

    # ========================================================
    # FINAL OUTPUT
    # ========================================================

    print("-" * 60)
    print(
        "FINAL AUDIO CREATED"
    )

    print()

    print(
        f"Speaker 1: "
        f"{speaker_1_path}"
    )

    print(
        f"Speaker 2: "
        f"{speaker_2_path}"
    )

    print()

    print(
        f"Duration: "
        f"{duration:.3f} seconds"
    )

    print("=" * 60)
    print(
        "          RECONSTRUCTION COMPLETE"
    )
    print("=" * 60)


# ============================================================
# PROGRAM START
# ============================================================

if __name__ == "__main__":
    main()
