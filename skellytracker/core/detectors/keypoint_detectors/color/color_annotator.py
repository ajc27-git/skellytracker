from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from numpy.typing import NDArray

from skellytracker.core.data_primitives import Keypoints
from skellytracker.core.detectors.keypoint_detectors.color.color_detector_config import (
    ColorMarkerConfig,
)


@dataclass
class ColorAnnotator:
    """Draws a coloured ring, cross and label for each detected colour marker."""

    markers: tuple[ColorMarkerConfig, ...]
    radius: int = 20
    thickness: int = 3
    text_size: float = 0.6
    text_thickness: int = 2
    text_font: int = cv2.FONT_HERSHEY_SIMPLEX
    _colors: dict[str, tuple[int, int, int]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._colors = {
            marker.name: (marker.target_color_rgb[2], marker.target_color_rgb[1],
                          marker.target_color_rgb[0])
            for marker in self.markers
        }

    def annotate(
        self,
        image: NDArray[np.uint8],
        keypoints: Keypoints,
    ) -> NDArray[np.uint8]:
        annotated = image.copy()
        for name, bgr in self._colors.items():
            if not keypoints.has_name(name):
                continue
            index = keypoints.index_of(name)
            if keypoints.visibility[index] <= 0.0 or np.isnan(keypoints.xyz[index, 0]):
                continue
            center = (int(keypoints.xyz[index, 0]), int(keypoints.xyz[index, 1]))
            cv2.circle(annotated, center, self.radius, bgr, self.thickness)
            cv2.drawMarker(
                annotated,
                center,
                (255, 255, 255),
                markerType=cv2.MARKER_CROSS,
                markerSize=30,
                thickness=2,
            )
            cv2.putText(
                annotated,
                name,
                (center[0] + self.radius + 5, center[1] - self.radius - 5),
                self.text_font,
                self.text_size,
                (255, 255, 255),
                self.text_thickness,
                cv2.LINE_AA,
            )
        return annotated
