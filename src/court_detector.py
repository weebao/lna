"""
Roboflow Basketball Court Keypoint Detection Module

Uses Roboflow's pre-trained YOLOv11 model for detecting basketball court keypoints
(lines, arcs, free-throw, three-point zone, etc.) and custom object detection.
"""

import logging
import os
from dataclasses import dataclass

import cv2
import numpy as np

logger = logging.getLogger("court-detector")


@dataclass
class CourtKeypoint:
    """Represents a detected keypoint on the basketball court."""

    name: str
    x: int
    y: int
    confidence: float

    def __str__(self) -> str:
        return f"{self.name} ({self.confidence:.0%}) at ({self.x}, {self.y})"


@dataclass
class DetectedObject:
    """Represents a detected object (player marker, ball, etc.)."""

    label: str
    confidence: float
    x: int
    y: int
    width: int
    height: int

    def __str__(self) -> str:
        return (
            f"{self.label} ({self.confidence:.0%}) "
            f"bbox=[x:{self.x}, y:{self.y}, w:{self.width}, h:{self.height}]"
        )


# Court keypoint names for basketball (typical configuration)
COURT_KEYPOINT_NAMES = [
    "center_circle_center",
    "center_circle_top",
    "center_circle_bottom",
    "left_free_throw_top",
    "left_free_throw_bottom",
    "left_three_point_left",
    "left_three_point_right",
    "left_basket",
    "right_free_throw_top",
    "right_free_throw_bottom",
    "right_three_point_left",
    "right_three_point_right",
    "right_basket",
    "court_top_left",
    "court_top_right",
    "court_bottom_left",
    "court_bottom_right",
    "half_court_left",
    "half_court_right",
]


class CourtKeypointDetector:
    """
    Basketball court keypoint detector using Roboflow Inference API.

    Detects court lines/keypoints and can also detect objects like player markers.
    """

    def __init__(
        self,
        api_key: str | None = None,
        court_model_id: str = "basketball-court-detection-2/1",
        object_model_id: str | None = None,
        confidence_threshold: float = 0.3,
    ):
        """
        Initialize the court keypoint detector.

        Args:
            api_key: Roboflow API key (or set ROBOFLOW_API_KEY env var)
            court_model_id: Roboflow model ID for court keypoint detection
            object_model_id: Optional model ID for object detection (player markers)
            confidence_threshold: Minimum confidence for detections
        """
        self.api_key = api_key or os.environ.get("ROBOFLOW_API_KEY")
        self.court_model_id = court_model_id
        self.object_model_id = object_model_id
        self.confidence_threshold = confidence_threshold

        self._client = None
        self._initialized = False

        if not self.api_key:
            logger.warning(
                "⚠️ ROBOFLOW_API_KEY not set. Court keypoint detection will be disabled. "
                "Set ROBOFLOW_API_KEY environment variable to enable."
            )
        else:
            self._initialize_client()

    def _initialize_client(self):
        """Initialize the Roboflow inference client."""
        try:
            from inference_sdk import InferenceHTTPClient

            self._client = InferenceHTTPClient(
                api_url="https://detect.roboflow.com",
                api_key=self.api_key,
            )
            self._initialized = True
            logger.info(
                f"✅ CourtKeypointDetector initialized with model: {self.court_model_id}"
            )
        except ImportError:
            logger.error(
                "❌ inference-sdk not installed. Run: pip install inference-sdk"
            )
        except Exception as e:
            logger.error(f"❌ Failed to initialize Roboflow client: {e}")

    def detect_court_keypoints(
        self, frame: np.ndarray
    ) -> tuple[list[CourtKeypoint], dict]:
        """
        Detect basketball court keypoints in a frame.

        Args:
            frame: RGB image as numpy array (H, W, 3)

        Returns:
            Tuple of (list of CourtKeypoint objects, raw API response)
        """
        if not self._initialized or not self._client:
            return [], {}

        try:
            # Convert numpy array to format Roboflow expects
            # Roboflow SDK can handle numpy arrays directly
            result = self._client.infer(frame, model_id=self.court_model_id)

            keypoints = []

            # Handle keypoint detection response
            if "predictions" in result:
                for pred in result["predictions"]:
                    # Keypoint detection format
                    if "keypoints" in pred:
                        for i, kp in enumerate(pred["keypoints"]):
                            name = (
                                COURT_KEYPOINT_NAMES[i]
                                if i < len(COURT_KEYPOINT_NAMES)
                                else f"keypoint_{i}"
                            )
                            keypoints.append(
                                CourtKeypoint(
                                    name=name,
                                    x=int(kp.get("x", 0)),
                                    y=int(kp.get("y", 0)),
                                    confidence=kp.get("confidence", 0.0),
                                )
                            )
                    # Also handle object detection format if present
                    elif "x" in pred and "y" in pred:
                        keypoints.append(
                            CourtKeypoint(
                                name=pred.get("class", "unknown"),
                                x=int(pred.get("x", 0)),
                                y=int(pred.get("y", 0)),
                                confidence=pred.get("confidence", 0.0),
                            )
                        )

            return keypoints, result

        except Exception as e:
            logger.error(f"❌ Court keypoint detection failed: {e}")
            return [], {}

    def detect_objects(self, frame: np.ndarray) -> tuple[list[DetectedObject], dict]:
        """
        Detect objects (player markers, ball, etc.) in a frame.

        Args:
            frame: RGB image as numpy array (H, W, 3)

        Returns:
            Tuple of (list of DetectedObject objects, raw API response)
        """
        if not self._initialized or not self._client or not self.object_model_id:
            return [], {}

        try:
            result = self._client.infer(frame, model_id=self.object_model_id)

            objects = []
            if "predictions" in result:
                for pred in result["predictions"]:
                    if pred.get("confidence", 0) >= self.confidence_threshold:
                        objects.append(
                            DetectedObject(
                                label=pred.get("class", "unknown"),
                                confidence=pred.get("confidence", 0.0),
                                x=int(pred.get("x", 0) - pred.get("width", 0) / 2),
                                y=int(pred.get("y", 0) - pred.get("height", 0) / 2),
                                width=int(pred.get("width", 0)),
                                height=int(pred.get("height", 0)),
                            )
                        )

            return objects, result

        except Exception as e:
            logger.error(f"❌ Object detection failed: {e}")
            return [], {}

    def visualize_keypoints(
        self,
        image: np.ndarray,
        keypoints: list[CourtKeypoint],
        draw_labels: bool = True,
    ) -> np.ndarray:
        """
        Draw keypoints on the image.

        Args:
            image: RGB image as numpy array
            keypoints: List of CourtKeypoint objects
            draw_labels: Whether to draw keypoint labels

        Returns:
            Annotated image
        """
        annotated = image.copy()

        for kp in keypoints:
            if kp.confidence >= self.confidence_threshold:
                # Draw keypoint circle
                cv2.circle(annotated, (kp.x, kp.y), 8, (0, 255, 255), -1)  # Yellow
                cv2.circle(annotated, (kp.x, kp.y), 10, (0, 200, 200), 2)  # Outline

                if draw_labels:
                    # Draw label
                    label = f"{kp.name}: {kp.confidence:.0%}"
                    cv2.putText(
                        annotated,
                        label,
                        (kp.x + 12, kp.y + 4),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 255),
                        1,
                    )

        return annotated

    def visualize_objects(
        self,
        image: np.ndarray,
        objects: list[DetectedObject],
    ) -> np.ndarray:
        """
        Draw detected objects on the image.

        Args:
            image: RGB image as numpy array
            objects: List of DetectedObject objects

        Returns:
            Annotated image
        """
        annotated = image.copy()

        for obj in objects:
            # Draw bounding box
            start_point = (obj.x, obj.y)
            end_point = (obj.x + obj.width, obj.y + obj.height)
            cv2.rectangle(annotated, start_point, end_point, (0, 255, 0), 3)

            # Draw label
            label = f"{obj.label} ({obj.confidence:.0%})"
            cv2.putText(
                annotated,
                label,
                (obj.x + 10, obj.y + 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )

        return annotated

    def log_keypoints(self, keypoints: list[CourtKeypoint]) -> None:
        """Log detected keypoints."""
        if not keypoints:
            return

        logger.info(f"🏀 Detected {len(keypoints)} court keypoints:")
        for kp in keypoints:
            if kp.confidence >= self.confidence_threshold:
                logger.info(f"  📍 {kp}")

    def log_objects(self, objects: list[DetectedObject]) -> None:
        """Log detected objects."""
        if not objects:
            return

        logger.info(f"🎯 Detected {len(objects)} objects:")
        for obj in objects:
            logger.info(f"  📦 {obj}")

    @property
    def is_available(self) -> bool:
        """Check if the detector is properly initialized."""
        return self._initialized and self._client is not None
