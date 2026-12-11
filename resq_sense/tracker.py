"""Lightweight IoU tracker (no dependencies). For ByteTrack / BoT-SORT see ResQSenseEngine.track."""

from __future__ import annotations

from collections.abc import Sequence


class SurvivorTracker:
    """Keeps a temporary ID per person across frames by box overlap.

    IDs are temporary tracking labels, not personal identities.
    """

    def __init__(self, iou_threshold: float = 0.3, max_disappeared: int = 10):
        if not 0 <= iou_threshold <= 1:
            raise ValueError("iou_threshold must be between 0 and 1")
        if max_disappeared < 0:
            raise ValueError("max_disappeared cannot be negative")
        self.iou_threshold = float(iou_threshold)
        self.max_disappeared = int(max_disappeared)
        self.next_id = 1
        self.tracks: dict[int, dict] = {}

    @staticmethod
    def _iou(a: Sequence[float], b: Sequence[float]) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        inter = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
        area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
        area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0

    def update(self, detections: list[dict]) -> list[dict]:
        detections = [dict(d) for d in detections]

        # Candidate (track, detection) pairs, best overlap first
        candidates = []
        for track_id, track in self.tracks.items():
            for index, detection in enumerate(detections):
                score = self._iou(track["box"], detection["box"])
                if score >= self.iou_threshold:
                    candidates.append((score, track_id, index))
        candidates.sort(reverse=True)

        matched_tracks: set[int] = set()
        matched_detections: set[int] = set()
        for _, track_id, index in candidates:
            if track_id in matched_tracks or index in matched_detections:
                continue
            detections[index]["tracker_id"] = track_id
            self.tracks[track_id] = {"box": detections[index]["box"], "disappeared": 0}
            matched_tracks.add(track_id)
            matched_detections.add(index)

        # New IDs for unmatched detections
        for index, detection in enumerate(detections):
            if index not in matched_detections:
                track_id = self.next_id
                self.next_id += 1
                detection["tracker_id"] = track_id
                self.tracks[track_id] = {"box": detection["box"], "disappeared": 0}
                matched_tracks.add(track_id)

        # Age and drop tracks not seen this frame
        for track_id in list(self.tracks):
            if track_id not in matched_tracks:
                self.tracks[track_id]["disappeared"] += 1
                if self.tracks[track_id]["disappeared"] > self.max_disappeared:
                    del self.tracks[track_id]

        return detections
