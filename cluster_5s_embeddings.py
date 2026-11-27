from pathlib import Path
import json

import numpy as np
import torch
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score


EMBEDDINGS = Path(
    r".\data\processed\new2_test\embeddings_5s"
)

OUTPUT = Path(
    r".\data\processed\new2_test\clustering"
)

OUTPUT.mkdir(parents=True, exist_ok=True)


files = sorted(
    EMBEDDINGS.glob("window_*.pt")
)

print("=" * 60)
print("GLOBAL SPEAKER EMBEDDING CLUSTERING")
print("=" * 60)
print(f"Embeddings found: {len(files)}")
print()

if not files:
    raise FileNotFoundError(
        f"No embeddings found in: {EMBEDDINGS}"
    )


vectors = []
names = []

for file in files:

    embedding = torch.load(
        file,
        map_location="cpu",
        weights_only=True
    )

    embedding = embedding.float().numpy()
    embedding = embedding.reshape(-1)

    vectors.append(embedding)
    names.append(file.name)


X = np.vstack(vectors)


# L2 normalization
norms = np.linalg.norm(
    X,
    axis=1,
    keepdims=True
)

X = X / np.maximum(
    norms,
    1e-12
)


print(f"Embedding matrix shape: {X.shape}")
print()


results = []

print("=" * 60)
print("TESTING CLUSTER COUNTS: 2 TO 10")
print("=" * 60)

for n_clusters in range(2, 11):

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

    results.append({
        "clusters": n_clusters,
        "silhouette": float(score)
    })

    print(
        f"{n_clusters} clusters -> "
        f"silhouette = {score:.4f}"
    )


best = max(
    results,
    key=lambda x: x["silhouette"]
)

best_n = best["clusters"]

print()
print("=" * 60)
print("BEST CLUSTER COUNT")
print("=" * 60)
print(
    f"Best estimated speaker count: {best_n}"
)
print(
    f"Best silhouette score: "
    f"{best['silhouette']:.4f}"
)
print("=" * 60)


final_model = AgglomerativeClustering(
    n_clusters=best_n,
    metric="cosine",
    linkage="average"
)

final_labels = final_model.fit_predict(X)


records = []

for name, label in zip(
    names,
    final_labels
):

    records.append({
        "window": name,
        "cluster": int(label)
    })


with (
    OUTPUT / "window_clusters.json"
).open(
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        records,
        f,
        indent=4
    )


with (
    OUTPUT / "cluster_summary.json"
).open(
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        {
            "embedding_count": len(files),
            "best_cluster_count": best_n,
            "best_silhouette": best["silhouette"],
            "tested_cluster_counts": results
        },
        f,
        indent=4
    )


print()
print("=" * 60)
print("WINDOW CLUSTER DISTRIBUTION")
print("=" * 60)

unique, counts = np.unique(
    final_labels,
    return_counts=True
)

for cluster, count in zip(
    unique,
    counts
):

    print(
        f"Cluster {cluster}: "
        f"{count} windows"
    )


print()
print("=" * 60)
print("CLUSTERING COMPLETE")
print("=" * 60)
print(
    f"Results saved to: {OUTPUT}"
)
print("=" * 60)
