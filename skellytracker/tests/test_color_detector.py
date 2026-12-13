from __future__ import annotations

import cv2
import numpy as np
import pytest

from skellytracker.core.config.tracker_config import TrackerConfig
from skellytracker.core.detectors.keypoint_detectors.color import (
    ColorAnnotator,
    ColorDetector,
    ColorDetectorConfig,
    ColorMarkerConfig,
)
from skellytracker.core.sessions.cpu_session import CpuSession, CpuSessionConfig
from skellytracker.core.tracker.tracker_factory import tracker_session_requests
from skellytracker.core.tracker.tracker_presets import color_tracker_stage


@pytest.fixture(scope="module")
def cpu_session() -> CpuSession:
    session = CpuSession.create(CpuSessionConfig())
    yield session
    session.close()


@pytest.fixture(scope="module")
def detector(cpu_session) -> ColorDetector:
    config = ColorDetectorConfig(markers=[
        ColorMarkerConfig(name="red", target_color_rgb=(255, 0, 0)),
        ColorMarkerConfig(name="green", target_color_rgb=(0, 255, 0)),
    ])
    return ColorDetector.create(config, cpu_session)


def _image_with_circles(red_center=(200, 200), green_center=(450, 300)) -> np.ndarray:
    image = np.full((480, 640, 3), 20, dtype=np.uint8)
    cv2.circle(image, red_center, 30, (0, 0, 255), -1)
    cv2.circle(image, green_center, 30, (0, 255, 0), -1)
    return image


class TestColorDetector:
    def test_detect_returns_configured_markers(self, detector):
        image = _image_with_circles()
        keypoints = detector.detect(image)
        assert keypoints.names == ("red", "green")
        assert keypoints.xyz.shape == (2, 3)
        np.testing.assert_allclose(keypoints.xyz[0, :2], (200.0, 200.0), atol=2.0)
        np.testing.assert_allclose(keypoints.xyz[1, :2], (450.0, 300.0), atol=2.0)
        np.testing.assert_allclose(keypoints.visibility, (1.0, 1.0))

    def test_blank_image_reports_missing_markers(self, detector):
        keypoints = detector.detect(np.zeros((480, 640, 3), dtype=np.uint8))
        assert np.all(np.isnan(keypoints.xyz))
        np.testing.assert_allclose(keypoints.visibility, (0.0, 0.0))

    def test_disabled_marker_is_not_reported(self, cpu_session):
        config = ColorDetectorConfig(markers=[
            ColorMarkerConfig(name="red", target_color_rgb=(255, 0, 0)),
            ColorMarkerConfig(name="green", target_color_rgb=(0, 255, 0), enabled=False),
        ])
        keypoints = ColorDetector.create(config, cpu_session).detect(_image_with_circles())
        assert keypoints.names == ("red",)

    def test_red_hue_wrap_around(self, cpu_session):
        # Hue sits just before OpenCV's 180 wrap; detection must also search 0..N.
        config = ColorDetectorConfig(markers=[
            ColorMarkerConfig(name="wrapped_red", target_color_rgb=(255, 0, 10)),
        ])
        image = np.full((120, 120, 3), 20, dtype=np.uint8)
        cv2.circle(image, (60, 60), 25, (10, 0, 255), -1)
        keypoints = ColorDetector.create(config, cpu_session).detect(image)
        assert keypoints.visibility[0] == 1.0
        np.testing.assert_allclose(keypoints.xyz[0, :2], (60.0, 60.0), atol=2.0)

    def test_annotation_preserves_shape(self, detector):
        image = _image_with_circles()
        keypoints = detector.detect(image)
        annotator = ColorAnnotator(markers=tuple(detector.config.markers))
        annotated = annotator.annotate(image, keypoints)
        assert annotated.shape == image.shape
        assert not np.array_equal(annotated, image)

    def test_duplicate_names_are_rejected(self):
        with pytest.raises(ValueError):
            ColorDetectorConfig(markers=[
                ColorMarkerConfig(name="same"),
                ColorMarkerConfig(name="same"),
            ])

    def test_rgb_out_of_range_is_rejected(self):
        with pytest.raises(ValueError):
            ColorMarkerConfig(target_color_rgb=(300, 0, 0))


class TestColorTrackerStage:
    def test_stage_is_top_level_and_requests_cpu_session(self):
        config = TrackerConfig(stages=[color_tracker_stage([
            {"name": "red", "target_color_rgb": (255, 0, 0)},
        ])])
        assert config.stages[0].name == "color_markers"
        assert not config.stages[0].children
        requests = tracker_session_requests(config, batch_size=2)
        assert [request.config.backend for request in requests] == ["cpu"]

    def test_stage_round_trips_through_serialization(self):
        config = TrackerConfig(stages=[color_tracker_stage([
            {"name": "red", "target_color_rgb": (255, 0, 0)},
        ])])
        restored = TrackerConfig.model_validate(config.model_dump())
        detector = restored.stages[0].keypoint_detectors[0]
        assert isinstance(detector, ColorDetectorConfig)
        assert detector.markers[0].name == "red"
