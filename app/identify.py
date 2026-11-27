
import numpy as np

from app.config import SIMILARITY_THRESHOLD


def cosine_similarity(embedding1, embedding2):
    a = np.asarray(embedding1, dtype=np.float32).reshape(-1)
    b = np.asarray(embedding2, dtype=np.float32).reshape(-1)

    if a.shape != b.shape:
        raise ValueError("Embedding dimensions do not match.")

    denom = np.linalg.norm(a) * np.linalg.norm(b)

    if denom == 0:
        return 0.0

    return float(np.dot(a, b) / denom)


def identify_speaker(embedding, memory, threshold=None):
    """
    memory: dictionary of {speaker_name: embedding_list}.
    Returns (matched_name, similarity).
    """
    if threshold is None:
        threshold = SIMILARITY_THRESHOLD

    best_name = None
    best_score = -1.0

    for name, saved_embedding in memory.items():
        score = cosine_similarity(embedding, saved_embedding)

        if score > best_score:
            best_name = name
            best_score = score

    if best_name is not None and best_score >= threshold:
        return best_name, best_score

    return None, max(0.0, best_score)