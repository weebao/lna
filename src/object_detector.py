"""
MediaPipe Object Detection Module

Uses the efficientdet-lite0 model for real-time object detection with
bounding box visualization and logging.
"""

import logging
import os
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

logger = logging.getLogger("object-detector")

# Visualization constants
MARGIN = 10  # pixels
ROW_SIZE = 10  # pixels
FONT_SIZE = 1
FONT_THICKNESS = 2
TEXT_COLOR = (0, 255, 0)  # Green for better visibility
BOX_COLOR = (0, 255, 0)  # Green
BOX_THICKNESS = 3

# Get the model path relative to this file
MODEL_PATH = os.path.join(
    os.path.dirname(os.path.realpath(__file__)), "models", "efficientdet_lite0.tflite"
)


@dataclass
class Detection:
    """Represents a single object detection result."""

    label: str
    score: float
    x: int
    y: int
    width: int
    height: int

    def __str__(self) -> str:
        return (
            f"{self.label} ({self.score:.2f}) "
            f"bbox=[x:{self.x}, y:{self.y}, w:{self.width}, h:{self.height}]"
        )


class ObjectDetector:
    """MediaPipe object detector using efficientdet-lite0 model."""

    def __init__(self, score_threshold: float = 0.02):
        """
        Initialize the object detector.

        Args:
            score_threshold: Minimum confidence score for detections (0.0 to 1.0)
        """
        self.score_threshold = score_threshold
        base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
        options = vision.ObjectDetectorOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            score_threshold=score_threshold,
        )
        self._detector = vision.ObjectDetector.create_from_options(options)
        logger.info(f"ObjectDetector initialized with model: {MODEL_PATH}")

    def detect(
        self, frame: np.ndarray, timestamp_ms: int
    ) -> tuple[list[Detection], vision.ObjectDetectorResult]:
        """
        Detect objects in a frame.

        Args:
            frame: RGB image as numpy array (H, W, 3)
            timestamp_ms: Frame timestamp in milliseconds

        Returns:
            Tuple of (list of Detection objects, raw MediaPipe result)
        """
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
        result = self._detector.detect_for_video(mp_image, timestamp_ms)

        detections = []
        frame_height, frame_width = frame.shape[:2]
        frame_area = frame_height * frame_width
        
        for detection in result.detections:
            bbox = detection.bounding_box
            bbox_area = bbox.width * bbox.height
            
            # Filter: only keep if area is less than half of camera dimensions
            if bbox_area < (frame_area / 2):
                category = detection.categories[0]
                detections.append(
                    Detection(
                        label=category.category_name,
                        score=category.score,
                        x=bbox.origin_x,
                        y=bbox.origin_y,
                        width=bbox.width,
                        height=bbox.height,
                    )
                )

        return detections, result

    def visualize(self, image: np.ndarray, detections: list[Detection]) -> np.ndarray:
        """
        Draw bounding boxes and labels on the image.

        Args:
            image: RGB image as numpy array
            detections: List of Detection objects

        Returns:
            Annotated image
        """
        annotated = image.copy()

        for detection in detections:
            # Draw bounding box
            start_point = (detection.x, detection.y)
            end_point = (detection.x + detection.width, detection.y + detection.height)
            cv2.rectangle(annotated, start_point, end_point, BOX_COLOR, BOX_THICKNESS)

            # Draw label and score
            result_text = f"{detection.label} ({detection.score:.2f})"
            text_location = (MARGIN + detection.x, MARGIN + ROW_SIZE + detection.y)
            cv2.putText(
                annotated,
                result_text,
                text_location,
                cv2.FONT_HERSHEY_SIMPLEX,
                FONT_SIZE,
                TEXT_COLOR,
                FONT_THICKNESS,
            )

        return annotated

    def log_detections(self, detections: list[Detection]) -> None:
        """
        Log all detections to the logger.

        Args:
            detections: List of Detection objects
        """
        if not detections:
            return

        for detection in detections:
            logger.info(f"🎯 DETECTED: {detection}")

    def close(self) -> None:
        """Clean up resources."""
        self._detector.close()
        logger.info("ObjectDetector closed")
