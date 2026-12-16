"""Small pure-Python summary of tracked objects."""


class TrackStats:
    """Track first/last appearance and detection-frame counts per group and ID."""

    def __init__(self) -> None:
        self._tracks: dict[tuple[str, int], dict[str, float | int | str]] = {}

    def update(self, detections, time_s: float) -> None:
        """Update stats from one frame's detections; ignore missing track IDs."""
        seen_this_update: set[tuple[str, int]] = set()
        for detection in detections:
            if detection.track_id is None:
                continue
            key = (detection.group, int(detection.track_id))
            if key not in self._tracks:
                self._tracks[key] = {
                    "group": detection.group,
                    "id": int(detection.track_id),
                    "first_seen": float(time_s),
                    "last_seen": float(time_s),
                    "frames_seen": 0,
                }
            record = self._tracks[key]
            record["last_seen"] = float(time_s)
            if key not in seen_this_update:
                record["frames_seen"] = int(record["frames_seen"]) + 1
                seen_this_update.add(key)

    def unique_counts(self) -> dict[str, int]:
        """Return the number of distinct track IDs observed in each group."""
        counts: dict[str, int] = {}
        for group, _track_id in self._tracks:
            counts[group] = counts.get(group, 0) + 1
        return counts

    def top_tracks(self, n: int = 5) -> list[dict[str, float | int | str]]:
        """Return up to n tracks, ordered by longest observed duration."""
        if n <= 0:
            return []
        tracks = []
        for record in self._tracks.values():
            first_seen = float(record["first_seen"])
            last_seen = float(record["last_seen"])
            tracks.append(
                {
                    "group": str(record["group"]),
                    "id": int(record["id"]),
                    "first_seen": first_seen,
                    "last_seen": last_seen,
                    "duration": last_seen - first_seen,
                    "frames_seen": int(record["frames_seen"]),
                }
            )
        return sorted(tracks, key=lambda track: (-float(track["duration"]), str(track["group"]), int(track["id"])))[:n]
