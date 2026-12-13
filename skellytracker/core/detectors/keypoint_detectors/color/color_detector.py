from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from numpy.typing import NDArray

from skellytracker.core.data_primitives import Keypoints
from skellytracker.core.detectors.detection_context import DetectionContext
from skellytracker.core.detectors.detector_base_classes import (
    KEYPOINT_DETECTOR_REGISTRY,
    KeypointDetector,
)
from skellytracker.core.detectors.keypoint_detectors.color.color_detector_config import (
    ColorDetectorConfig,
    ColorMarkerConfig,
)
from skellytracker.core.detectors.metadata import EmptyMetadata
from skellytracker.core.sessions.cpu_session import CpuSession
from skellytracker.core.sessions.session import Session


@dataclass(frozen=True, slots=True)
class _MarkerSpec:
    config: ColorMarkerConfig
    lower: NDArray[np.uint8]
    upper: NDArray[np.uint8]
    wrap_lower: NDArray[np.uint8] | None
    wrap_upper: NDArray[np.uint8] | None


@dataclass
class ColorDetector(KeypointDetector):
    """Detects the largest circular blob of each configured colour.

    The returned keypoints are named after their marker configuration and carry
    the blob centroid in pixels, ``z = 0``, and visibility ``1`` when detected or
    ``0`` when absent. The stage prefixes names with its own name, so a marker
    called ``red`` becomes ``<stage>.red`` in a recording.
    """

    config: ColorDetectorConfig
    session: CpuSession
    _marker_specs: tuple[_MarkerSpec, ...] = field(repr=False)
    _point_names: tuple[str, ...] = field(repr=False)

    def preprocess(self, image: NDArray[np.uint8]) -> tuple[NDArray[np.uint8], EmptyMetadata]:
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Colour detection requires a BGR image")
        return cv2.cvtColor(image, cv2.COLOR_BGR2HSV), EmptyMetadata()

    def postprocess(self, raw: NDArray[np.uint8], metadata: EmptyMetadata) -> Keypoints:
        return self._detect_hsv(raw)

    def detect(
        self,
        image: NDArray[np.uint8],
        context: DetectionContext | None = None,
    ) -> Keypoints:
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Colour detection requires a BGR image")
        return self._detect_hsv(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))

    def _detect_hsv(self, hsv_image: NDArray[np.uint8]) -> Keypoints:
        n_points = len(self._point_names)
        xyz = np.full((n_points, 3), np.nan, dtype=np.float64)
        visibility = np.zeros(n_points, dtype=np.float64)
        for index, spec in enumerate(self._marker_specs):
            centroid = self._detect_single_color(hsv_image, spec)
            if centroid is None:
                continue
            xyz[index, 0] = centroid[0]
            xyz[index, 1] = centroid[1]
            xyz[index, 2] = 0.0
            visibility[index] = 1.0
        return Keypoints(names=self._point_names, xyz=xyz, visibility=visibility)

    def _detect_single_color(
        self,
        hsv_image: NDArray[np.uint8],
        spec: _MarkerSpec,
    ) -> tuple[float, float] | None:
        mask = cv2.inRange(hsv_image, spec.lower, spec.upper)
        if spec.wrap_lower is not None and spec.wrap_upper is not None:
            mask = cv2.bitwise_or(
                mask, cv2.inRange(hsv_image, spec.wrap_lower, spec.wrap_upper)
            )
        if self.config.use_morphological_ops:
            mask = self._clean_mask(mask)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        marker = spec.config
        candidates: list[tuple[float, NDArray[np.integer]]] = []
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < marker.min_contour_area:
                continue
            perimeter = float(cv2.arcLength(contour, True))
            if perimeter <= 0.0:
                continue
            circularity = 4.0 * np.pi * area / (perimeter * perimeter)
            hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
            solidity = area / hull_area if hull_area > 0.0 else 0.0
            if circularity < marker.min_circularity or solidity < marker.min_solidity:
                continue
            candidates.append((area, contour))

        if not candidates:
            return None

        _, largest = max(candidates, key=lambda candidate: candidate[0])
        moments = cv2.moments(largest)
        if moments["m00"] == 0.0:
            return None
        return (
            float(moments["m10"] / moments["m00"]),
            float(moments["m01"] / moments["m00"]),
        )

    def _clean_mask(self, mask: NDArray[np.uint8]) -> NDArray[np.uint8]:
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    @classmethod
    def create(cls, config: ColorDetectorConfig, session: Session) -> ColorDetector:
        if not isinstance(config, ColorDetectorConfig):
            raise TypeError(f"Expected ColorDetectorConfig, got {type(config)}")
        if not isinstance(session, CpuSession):
            raise TypeError(f"Expected CpuSession, got {type(session)}")

        specs = tuple(_marker_spec(marker) for marker in config.enabled_markers)
        return cls(
            config=config,
            session=session,
            _marker_specs=specs,
            _point_names=tuple(spec.config.name for spec in specs),
        )

    def close(self) -> None:
        pass


def _marker_spec(marker: ColorMarkerConfig) -> _MarkerSpec:
    rgb = marker.target_color_rgb
    bgr = np.uint8([[[rgb[2], rgb[1], rgb[0]]]])
    hue, saturation, value = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[0, 0]
    hue = int(hue)
    saturation = int(saturation)
    value = int(value)
    hue_tolerance = marker.hue_tolerance

    lower = np.array(
        [
            max(0, hue - hue_tolerance),
            max(0, saturation - marker.saturation_tolerance),
            max(0, value - marker.value_tolerance),
        ],
        dtype=np.uint8,
    )
    upper = np.array(
        [
            min(179, hue + hue_tolerance),
            min(255, saturation + marker.saturation_tolerance),
            min(255, value + marker.value_tolerance),
        ],
        dtype=np.uint8,
    )

    wrap_lower: NDArray[np.uint8] | None = None
    wrap_upper: NDArray[np.uint8] | None = None
    if hue - hue_tolerance < 0:
        wrap_lower = np.array([179 - (hue_tolerance - hue), lower[1], lower[2]], dtype=np.uint8)
        wrap_upper = np.array([179, upper[1], upper[2]], dtype=np.uint8)
    elif hue + hue_tolerance > 179:
        wrap_lower = np.array([0, lower[1], lower[2]], dtype=np.uint8)
        wrap_upper = np.array([hue + hue_tolerance - 180, upper[1], upper[2]], dtype=np.uint8)

    return _MarkerSpec(
        config=marker,
        lower=lower,
        upper=upper,
        wrap_lower=wrap_lower,
        wrap_upper=wrap_upper,
    )


KEYPOINT_DETECTOR_REGISTRY["color"] = ColorDetector
