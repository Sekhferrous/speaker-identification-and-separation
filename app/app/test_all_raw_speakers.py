from pathlib import Path
import csv
import json

import numpy as np
import soundfile as sf
import torch
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

from app.speaker_encoder import load_audio, load_ecapa_model


RAW_DIR = Path(r".\data\raw")
OUTPUT_DIR = Path(r".\data\processed\raw_speaker_test")

WINDOW_SEC = 5
HOP_SEC = 1


def create_windows(audio_file, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)

    audio, sr = sf.read(audio_file)

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    window_samples = int(WINDOW_SEC * sr)
    hop_samples = int(HOP_SEC * sr)

    windows = []

    start = 0
    index = 0

    while start < len(audio):

        end = start + window_samples
        chunk = audio[start:end]

        if len(chunk) < int(2 * sr):
            break

        output_file = output_dir / (
            f"window_{index:03d}_"
            f"{start / sr:.1f}_"
            f"{min(end, len(audio)) / sr:.1f}.wav"
        )

        sf.write(output_file, chunk, sr)

        windows.append(output_file)

        index += 1
        start += hop_samples

    return windows


def estimate_speakers(embedding_files):

    vectors = []

    for file in embedding_files:

        embedding = torch.load(
            file,
            map_location="cpu",
            weights_only=True
        )

        embedding = embedding.float().numpy()
        embedding = embedding.reshape(-1)

        vectors.append(embedding)

    X = np.vstack(vectors)

    # L2 normalization
    norms = np.linalg.norm(
        X,
        axis=1,
        keepdims=True
    )

    X = X / np.maximum(norms, 1e-12)

    max_clusters = min(10, len(X) - 1)

    if max_clusters < 2:
        return 1, 0.0, [0] * len(X)

    results = []

    for n_clusters in range(2, max_clusters + 1):

        model = AgglomerativeClustering(
            n_clusters=n_clusters,
            metric="cosine",
            linkage="average"
        )

        labels = model.fit_predict(X)

        score = silhouette_score(
            X,
            labels,
            metric="cosine"
        )

        results.append(
            (
                n_clusters,
                float(score)
            )
        )

    best_clusters, best_score = max(
        results,
        key=lambda x: x[1]
    )

    final_model = AgglomerativeClustering(
        n_clusters=best_clusters,
        metric="cosine",
        linkage="average"
    )

    final_labels = final_model.fit_predict(X)

    return (
        best_clusters,
        best_score,
        final_labels
    )


def main():

    print("=" * 60)
    print("       AUTOMATIC RAW AUDIO SPEAKER COUNT TEST")
    print("=" * 60)

    audio_files = sorted(
        [
            *RAW_DIR.glob("*.wav"),
            *RAW_DIR.glob("*.mp3"),
            *RAW_DIR.glob("*.m4a"),
            *RAW_DIR.glob("*.flac"),
            *RAW_DIR.glob("*.ogg")
        ]
    )

    print(f"Audio files found: {len(audio_files)}")
    print()

    if not audio_files:
        print("No audio files found in data\\raw")
        return

    print("Loading ECAPA-TDNN model...")
    model = load_ecapa_model()

    results = []

    for file_index, audio_file in enumerate(
        audio_files,
        start=1
    ):

        print()
        print("=" * 60)
        print(
            f"[{file_index}/{len(audio_files)}] "
            f"{audio_file.name}"
        )
        print("=" * 60)

        try:

            test_dir = (
                OUTPUT_DIR /
                audio_file.stem
            )

            windows_dir = (
                test_dir /
                "windows_5s"
            )

            embeddings_dir = (
                test_dir /
                "embeddings_5s"
            )

            embeddings_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            # --------------------------------------------
            # Decode audio to 16 kHz mono
            # --------------------------------------------

            print("Decoding audio...")

            waveform = load_audio(audio_file)

            waveform = waveform.squeeze(0).numpy()

            sr = 16000

            temp_input = (
                test_dir /
                "input_16k.wav"
            )

            sf.write(
                temp_input,
                waveform,
                sr
            )

            # --------------------------------------------
            # Create overlapping 5-second windows
            # --------------------------------------------

            print("Creating 5-second windows...")

            windows = create_windows(
                temp_input,
                windows_dir
            )

            print(
                f"Windows created: {len(windows)}"
            )

            if len(windows) < 3:

                results.append({
                    "file": audio_file.name,
                    "speakers": "",
                    "silhouette": "",
                    "status": "NOT ENOUGH AUDIO"
                })

                continue

            # --------------------------------------------
            # Create ECAPA embeddings
            # --------------------------------------------

            print("Creating speaker embeddings...")

            embedding_files = []

            for index, window_file in enumerate(
                windows,
                start=1
            ):

                waveform = load_audio(
                    window_file
                )

                with torch.no_grad():

                    embedding = model.encode_batch(
                        waveform
                    )

                embedding = (
                    embedding
                    .squeeze()
                    .cpu()
                )

                output_file = (
                    embeddings_dir /
                    f"{window_file.stem}.pt"
                )

                torch.save(
                    embedding,
                    output_file
                )

                embedding_files.append(
                    output_file
                )

                print(
                    f"  [{index}/{len(windows)}] "
                    f"{window_file.name}"
                )

            # --------------------------------------------
            # Estimate number of speakers
            # --------------------------------------------

            print()
            print("Estimating speaker count...")

            speaker_count, silhouette, labels = (
                estimate_speakers(
                    embedding_files
                )
            )

            print()
            print(
                f"Estimated speakers: "
                f"{speaker_count}"
            )

            print(
                f"Silhouette score: "
                f"{silhouette:.4f}"
            )

            # --------------------------------------------
            # Save cluster information
            # --------------------------------------------

            cluster_records = []

            for embedding_file, label in zip(
                embedding_files,
                labels
            ):

                cluster_records.append({
                    "window": embedding_file.name,
                    "cluster": int(label)
                })

            cluster_file = (
                test_dir /
                "window_clusters.json"
            )

            with cluster_file.open(
                "w",
                encoding="utf-8"
            ) as f:

                json.dump(
                    cluster_records,
                    f,
                    indent=4
                )

            results.append({
                "file": audio_file.name,
                "speakers": speaker_count,
                "silhouette": round(
                    silhouette,
                    4
                ),
                "status": "OK"
            })

        except Exception as exc:

            print()
            print(
                f"ERROR: {exc}"
            )

            results.append({
                "file": audio_file.name,
                "speakers": "",
                "silhouette": "",
                "status": f"ERROR: {exc}"
            })

    # --------------------------------------------
    # Save final CSV report
    # --------------------------------------------

    report_file = (
        OUTPUT_DIR /
        "speaker_count_report.csv"
    )

    with report_file.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "file",
                "speakers",
                "silhouette",
                "status"
            ]
        )

        writer.writeheader()
        writer.writerows(results)

    # --------------------------------------------
    # Final result
    # --------------------------------------------

    print()
    print("=" * 60)
    print("                 FINAL RESULT")
    print("=" * 60)

    for result in results:

        print(
            f"{result['file']:45} "
            f"-> "
            f"{result['speakers']} speakers"
        )

    print()
    print(
        "Report saved to:"
    )

    print(report_file)

    print("=" * 60)


if __name__ == "__main__":
    main()