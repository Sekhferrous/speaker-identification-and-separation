
import numpy as np

from app.audio_utils import extract_audio_segment
from app.clustering import count_clusters
from app.identify import cosine_similarity
from app.overlap_detection import find_overlaps


def test_extract_audio_segment():
    audio = np.arange(16000, dtype=np.float32)
    segment = extract_audio_segment(audio, 0.25, 0.50, 16000)
    assert len(segment) == 4000


def test_count_clusters_ignores_noise():
    assert count_clusters(np.array([0, 0, 1, 1, -1])) == 2


def test_cosine_similarity_identical_vectors():
    assert abs(cosine_similarity([1, 0], [1, 0]) - 1.0) < 1e-6


def test_overlap_detection():
    segments = [
        {"start": 0.0, "end": 2.0, "speaker": "A"},
        {"start": 1.0, "end": 3.0, "speaker": "B"},
    ]
    overlaps = find_overlaps(segments)
    assert len(overlaps) == 1
    assert overlaps[0]["start"] == 1.0
    assert overlaps[0]["end"] == 2.0