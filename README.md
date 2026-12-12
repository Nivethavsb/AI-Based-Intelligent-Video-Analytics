# AI-Based Intelligent Video Analytics Platform for Border Surveillance

A prototype system that analyses CCTV video using AI and raises rule-based alerts for suspicious activity, using existing CCTV infrastructure (RTSP streams or recorded video files).

## Problem
Border areas have many CCTV cameras, but operators cannot watch all of them 24/7. Suspicious activity can be missed, and basic motion detection gives many false alarms.

## Proposed Solution
The system reads video, detects objects with YOLO, tracks them, checks border-specific rules (restricted zone intrusion, loitering, night-time movement), calculates a rule-based risk score, and creates alerts with snapshots. Alerts and history are stored in a database and shown on a dashboard. Final decisions stay with a human operator.

## Modules
| Module | Folder | Description |
|---|---|---|
| Video Input | `src/video_input` | Read video file / RTSP stream and give frames with frame number and timestamp |
| Detection and Tracking | `src/detection` | Detect person, vehicle, animal using YOLO and track objects across frames |
| Rules and Risk Score | `src/rules` | Zone intrusion, loitering, night-time rules and rule-based risk score |
| Alerts | `src/alerts` | Create alert with snapshot, time, camera name and reason |
| Dashboard | `src/dashboard` | Streamlit dashboard: live view, alerts, camera status |
| Storage and Reports | `src/storage` | Save alerts and history in SQLite, simple reports |

## Tech Stack
Python, OpenCV, NumPy, Ultralytics YOLO, Streamlit, SQLite

## Project Status
- [x] Video Input (tested on two sample videos)
- [ ] Detection and Tracking
- [ ] Rules and Risk Score
- [ ] Alerts
- [ ] Dashboard
- [ ] Storage and Reports

## Setup
```
pip install -r requirements.txt
```

## Run the video_input demo
Put a video in `data/sample_videos/` and run this from the repository root:
```
python src\video_input\demo.py --source "data\sample_videos\your_video.mp4"
```
It prints FPS, width, height and total frames, and shows the video with frame number and time. Press `q` to quit.

## Sample Videos
Sample videos are not stored in this repository because of their size. They were downloaded from Pexels (https://www.pexels.com) and are used only for testing.
