
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from app.audio_utils import load_audio, extract_audio_segment, save_audio
from app.clustering import cluster_embeddings, count_clusters
from app.config import RESULTS_DIR, SEGMENTS_DIR, SEPARATED_DIR
from app.diarization import SpeakerDiarizer
from app.overlap_detection import find_overlaps
from app.speaker_encoder import SpeakerEncoder


def run_pipeline(audio_path):
    audio_path = Path(audio_path)
    audio, sample_rate = load_audio(audio_path)

    diarizer = SpeakerDiarizer()
    diarized_segments = diarizer.diarize(audio_path)

    encoder = SpeakerEncoder()
    usable_segments = []
    embeddings = []

    for index, segment in enumerate(diarized_segments):
        clip = extract_audio_segment(
            audio, segment["start"], segment["end"], sample_rate
        )

        if len(clip) < sample_rate:
            continue

        try:
            embedding = encoder.embed(clip)
        except (ValueError, RuntimeError) as exc:
            print(f"Skipping segment {index}: {exc}")
            continue

        usable_segments.append({
            **segment,
            "original_index": index,
        })
        embeddings.append(embedding)

        save_audio(
            SEGMENTS_DIR / f"segment_{index:04d}.wav",
            clip,
            sample_rate,
        )

    if not embeddings:
        raise RuntimeError(
            "No usable speech segments found. "
            "Try a longer or clearer audio recording."
        )

    labels = cluster_embeddings(embeddings, min_cluster_size=2)

    for segment, label in zip(usable_segments, labels):
        segment["cluster"] = int(label)

    # Save audio for each HDBSCAN cluster.
    grouped_audio = defaultdict(list)

    for segment in usable_segments:
        label = segment["cluster"]
        if label == -1:
            continue

        clip = extract_audio_segment(
            audio, segment["start"], segment["end"], sample_rate
        )
        if len(clip):
            grouped_audio[label].append(clip)

    for label, clips in grouped_audio.items():
        # Join segments in time order with short silence gaps.
        silence = np.zeros(int(0.25 * sample_rate), dtype=np.float32)
        joined = []

        for clip in clips:
            joined.append(clip)
            joined.append(silence)

        save_audio(
            SEPARATED_DIR / f"speaker_cluster_{label}.wav",
            np.concatenate(joined),
            sample_rate,
        )

    overlaps = find_overlaps(diarized_segments)
    cluster_count = count_clusters(labels)

    result = {
        "input_file": str(audio_path),
        "sample_rate": sample_rate,
        "diarization_segment_count": len(diarized_segments),
        "embedded_segment_count": len(usable_segments),
        "estimated_speaker_count": cluster_count,
        "overlaps": overlaps,
        "segments": usable_segments,
        "note": (
            "Speaker count is an estimate. HDBSCAN noise segments "
            "labelled -1 are not included in the count. Cluster WAVs "
            "join speech snippets and are not source-separated tracks."
        ),
    }

    output_path = RESULTS_DIR / "speaker_results.json"
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)

    return result