"""YOLO based object detection, without tracking."""

from dataclasses import dataclass

from ultralytics import YOLO

MODEL_NAME = "yolov8n.pt"
DEFAULT_CONF = 0.4
GROUP_MAP = {
    "person": "person",
    "car": "vehicle",
    "motorcycle": "vehicle",
    "bus": "vehicle",
    "truck": "vehicle",
    "bird": "animal",
    "cat": "animal",
    "dog": "animal",
    "horse": "animal",
    "sheep": "animal",
    "cow": "animal",
    "elephant": "animal",
    "bear": "animal",
    "zebra": "animal",
    "giraffe": "animal",
}


@dataclass
class Detection:
    """One detected object and its box in source-frame pixel coordinates."""

    group: str
    class_name: str
    confidence: float
    box: tuple[int, int, int, int]
    track_id: int | None = None


class Detector:
    """Load YOLO once and detect mapped classes in each supplied frame."""

    def __init__(self, conf: float = DEFAULT_CONF) -> None:
        if not 0.0 <= conf <= 1.0:
            raise ValueError("Confidence must be between 0 and 1.")
        self.conf = conf
        try:
            self.model = YOLO(MODEL_NAME)
        except Exception as exc:
            raise RuntimeError(
                f"Could not load YOLO model '{MODEL_NAME}'. Check that ultralytics "
                f"is installed and that the model can be downloaded on first run. Details: {exc}"
            ) from exc

    def detect(self, frame) -> list[Detection]:
        """Detect supported objects in an image and clip boxes to its dimensions."""
        height, width = frame.shape[:2]
        results = self.model.predict(frame, conf=self.conf, verbose=False)
        detections: list[Detection] = []

        for result in results:
            if result.boxes is None:
                continue
            names = result.names
            for box_result in result.boxes:
                class_id = int(box_result.cls.item())
                class_name = str(names[class_id])
                group = GROUP_MAP.get(class_name)
                if group is None:
                    continue
                coords = box_result.xyxy[0].tolist()
                x1 = max(0, min(width, int(coords[0])))
                y1 = max(0, min(height, int(coords[1])))
                x2 = max(0, min(width, int(coords[2])))
                y2 = max(0, min(height, int(coords[3])))
                detections.append(
                    Detection(
                        group=group,
                        class_name=class_name,
                        confidence=float(box_result.conf.item()),
                        box=(x1, y1, x2, y2),
                        track_id=None,
                    )
                )
        return detections
