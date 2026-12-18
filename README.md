# AI-Based Intelligent Video Analytics Platform for Border Surveillance

A prototype system that analyses CCTV video using AI and raises rule-based alerts for suspicious activity, using existing CCTV infrastructure (RTSP streams or recorded video files).

## Problem
Border areas have many CCTV cameras, but operators cannot watch all of them 24/7. Suspicious activity can be missed, and basic motion detection gives many false alarms.

## Proposed Solution
The system reads video, detects objects with YOLO, tracks them, checks border-specific rules (restricted zone intrusion, loitering, night-time movement), calculates a rule-based risk score, and creates alerts with snapshots. Alerts and history are stored in a database and shown on a dashboard. Final decisions stay with a human operator.

## Modules
| Module | Folder | Description |
|---|---|---|
| Video Input | `src/video_input` | Read a video file / RTSP stream and give frames with frame number and timestamp |
| Detection and Tracking | `src/detection` | Detect person, vehicle, animal using YOLO and track objects across frames with ByteTrack |
| Rules and Risk Score | `src/rules` | Zone intrusion, loitering, night-time rules and rule-based risk score |
| Alerts | `src/alerts` | Create alert with snapshot, time, camera name and reason |
| Dashboard | `src/dashboard` | Streamlit dashboard: live view, alerts, camera status |
| Storage and Reports | `src/storage` | Save alerts and history in SQLite, simple reports |

## Tech Stack
Python, OpenCV, NumPy, Ultralytics YOLO, Streamlit, SQLite

## Project Status
- [x] Video Input (tested on two sample videos)
- [x] Detection and Tracking (tested on sample videos; animal group and RTSP input not tested yet)
- [x] Rules and Risk Score (tested on one sample video; loiter radius is configurable)
- [x] Alerts (tested on one sample video; snapshots are saved locally)
- [x] Dashboard (alerts overview, filters, snapshots, camera summary from saved alerts, CSV download, JSONL import; live video not implemented).
- [x] Storage and Reports (command-line report and CSV export; dashboard report pending)

## Setup
```
pip install -r requirements.txt
```
The YOLO model file (`yolov8n.pt`) is downloaded automatically on the first run, so internet is needed once. Model files and videos are not stored in this repository.

## Run: video input demo
Put a video in `data/sample_videos/` and run this from the repository root:
```
python src\video_input\demo.py --source "data\sample_videos\your_video.mp4"
```
It prints FPS, width, height and total frames, and shows the video with frame number and time. Press `q` to quit.

## Run: detection and tracking demo
```
python src\detection\demo.py --source "data\sample_videos\your_video.mp4"
python src\detection\demo.py --source "data\sample_videos\your_video.mp4" --track
```
| Option | Meaning |
|---|---|
| `--source` | Path of the video file |
| `--conf` | Minimum confidence, default 0.4 |
| `--skip N` | Run detection on every Nth frame |
| `--track` | Turn on tracking (works best with `--skip 1` or `2`) |
| `--no-display` | Do not open a window, only print the summary |
| `--max-frames N` | Stop after N processed frames |

Detected objects are grouped as person, vehicle (car, motorcycle, bus, truck) and animal. The demo draws boxes and labels, and prints a summary at the end. With `--track` it also shows unique track IDs and the longest tracks.

## What has been tested
- Two sample videos from Pexels: a night bus-stop video and an aerial intersection video.
- Repeated runs on the same video gave the same detection counts.
- Options `--conf`, `--skip`, `--no-display`, `--max-frames` and the error message for a wrong video path were tested.
- In the night bus-stop video, the single person kept one track ID for about 14 seconds.
- Accuracy has not been measured.

## Known limitations
- Small or distant vehicles are sometimes missed.
- In the aerial video, small people were tracked as many short tracks.
- Track IDs can change when a video is processed with a different `--skip` value.
- Processing speed was about 7 to 13 frames per second on our laptop and changes with load.
- The animal group is implemented but not tested on a video with animals.

## Sample Videos
Sample videos are not stored in this repository because of their size. They were downloaded from Pexels (https://www.pexels.com) and are used only for testing.

