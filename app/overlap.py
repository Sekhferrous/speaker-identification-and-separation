
def find_overlaps(segments):
    """
    Find pairs of diarization segments that overlap in time.
    Each segment needs start, end, and speaker fields.
    """
    overlaps = []

    ordered = sorted(segments, key=lambda item: item["start"])

    for i, first in enumerate(ordered):
        for second in ordered[i + 1:]:
            if second["start"] >= first["end"]:
                break

            if first["speaker"] == second["speaker"]:
                continue

            start = max(first["start"], second["start"])
            end = min(first["end"], second["end"])

            if end > start:
                overlaps.append({
                    "start": start,
                    "end": end,
                    "speaker_a": first["speaker"],
                    "speaker_b": second["speaker"],
                })

    return overlaps