
from pathlib import Path

import cv2
import numpy as np
import torch

from ultralytics import YOLO



BASE_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = BASE_DIR / "models" / "best.pt"

CONFIDENCE_THRESHOLD = 0.50
IMAGE_SIZE = 1280
DEBUG_DIR = BASE_DIR.parent / "debug_predictions"

DEBUG_DIR.mkdir(parents=True, exist_ok=True)



class PlateDetector:

    def __init__(self):

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"YOLO model not found: {MODEL_PATH}"
            )

        self.device = (
            0 if torch.cuda.is_available() else "cpu"
        )

        print("\n" + "=" * 55)
        print("INITIALIZING YOLO NUMBER PLATE DETECTOR")
        print("=" * 55)

        print("Model:", MODEL_PATH)
        print("Device:", self.device)
        self.model = YOLO(str(MODEL_PATH))

        print("Model loaded successfully!")
        print("Model task:", self.model.task)
        print("Model classes:", self.model.names)

        print("=" * 55 + "\n")


    def detect(self, image_bytes: bytes):

        image_array = np.frombuffer(
            image_bytes,
            dtype=np.uint8
        )

        image = cv2.imdecode(
            image_array,
            cv2.IMREAD_COLOR
        )

        if image is None:
            raise ValueError("Invalid image received")

        height, width = image.shape[:2]

        print("\n" + "-" * 55)
        print("RUNNING YOLO INFERENCE")
        print("-" * 55)

        print(f"Image dimensions: {width} x {height}")

        debug_image = image.copy()

        results = self.model.predict(
            source=image,
            conf=CONFIDENCE_THRESHOLD,
            imgsz=IMAGE_SIZE,
            device=self.device,
            verbose=False
        )

        detections = []

        for result in results:

            if result.boxes is None:
                continue

            for box in result.boxes:

                # Class information.
                class_index = int(
                    box.cls[0].item()
                )

                class_name = str(
                    self.model.names[class_index]
                )

                confidence = float(
                    box.conf[0].item()
                )

                x1, y1, x2, y2 = (
                    box.xyxy[0].cpu().tolist()
                )

                x1 = max(0.0, min(float(width), x1))
                y1 = max(0.0, min(float(height), y1))
                x2 = max(0.0, min(float(width), x2))
                y2 = max(0.0, min(float(height), y2))

                if x2 <= x1 or y2 <= y1:
                    continue


                print(
                    f"\nDetection: {class_name}"
                )

                print(
                    f"Confidence: {confidence:.2%}"
                )

                print(
                    f"Pixel coordinates: "
                    f"({x1:.1f}, {y1:.1f}) "
                    f"to ({x2:.1f}, {y2:.1f})"
                )

                cv2.rectangle(
                    debug_image,
                    (int(x1), int(y1)),
                    (int(x2), int(y2)),
                    (0, 255, 0),
                    3
                )

                label = (
                    f"{class_name} {confidence:.1%}"
                )

                label_y = max(
                    25,
                    int(y1) - 10
                )

                cv2.putText(
                    debug_image,
                    label,
                    (int(x1), label_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                normalized_x1 = x1 / width
                normalized_y1 = y1 / height

                normalized_x2 = x2 / width
                normalized_y2 = y2 / height

                detections.append({

                    "class_index": class_index,

                    "class_name": class_name,

                    "confidence": confidence,

                    "x1": normalized_x1,
                    "y1": normalized_y1,

                    "x2": normalized_x2,
                    "y2": normalized_y2

                })

        debug_path = DEBUG_DIR / "latest_detection.jpg"

        success = cv2.imwrite(
            str(debug_path),
            debug_image
        )

        if not success:
            print("WARNING: Could not save debug image")

        print("\n" + "=" * 55)

        print(
            f"TOTAL DETECTIONS: {len(detections)}"
        )

        print(
            f"DEBUG IMAGE: {debug_path}"
        )

        print("=" * 55 + "\n")

        return detections

plate_detector = PlateDetector()

def detect_number_plates(image_bytes: bytes):

    return plate_detector.detect(image_bytes)
