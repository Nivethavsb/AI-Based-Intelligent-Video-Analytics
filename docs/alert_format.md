# Alert record format (shared by alerts, storage and dashboard)

Fields of one alert:

| Field         | Type          | Example                                    | Note |
|---------------|---------------|--------------------------------------------|------|
| camera_name   | text          | "Border_Camera_01"                         | From --camera-name option |
| source        | text          | "data/sample_videos/night_bus_stop.mp4"    | Video file or stream name |
| video_time_s  | number        | 14.72                                      | Seconds in the video |
| created_at    | text          | "2026-12-17T10:15:30"                      | Real clock time when the alert was made |
| track_id      | integer/null  | 2                                          | |
| group         | text          | "person"                                   | person or vehicle |
| score         | integer       | 85                                         | 0 to 100 |
| level         | text          | "HIGH"                                     | Only "MEDIUM" or "HIGH" (LOW is never an alert) |
| rules         | list of text  | ["zone_intrusion", "night", "loitering"]   | |
| reasons       | list of text  | ["Person inside restricted zone 'X' (+40)"]| Same text as the rules module |
| box           | 4 integers    | [120, 80, 260, 400]                        | x1, y1, x2, y2 in pixels |
| snapshot_path | text          | "data/snapshots/alert_0001.jpg"            | Relative to the repo root, forward slashes |

Rules:
- The storage module adds its own integer id.
- Lists (rules, reasons, box) are saved as JSON text in SQLite.
- Snapshot images are NOT committed to GitHub.