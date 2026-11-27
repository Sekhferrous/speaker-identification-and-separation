
import json
from pathlib import Path

from app.config import RESULTS_DIR
from app.overlap_detection import find_overlaps


def report_overlaps(segments, output_path=None):
    """Save overlap timestamps; does not separate audio sources."""
    overlaps = find_overlaps(segments)

    if output_path is None:
        output_path = RESULTS_DIR / "overlaps.json"

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(overlaps, file, indent=2)

    return overlaps