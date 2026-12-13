from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from skellytracker.core.config.detector_configs import KeypointDetectorConfig


class ColorMarkerConfig(BaseModel):
    """One colour class to detect in every camera frame."""

    name: str = Field(default="marker_1", min_length=1)
    target_color_rgb: tuple[int, int, int] = (255, 0, 0)
    enabled: bool = True
    hue_tolerance: int = Field(default=20, ge=0, le=180)
    saturation_tolerance: int = Field(default=70, ge=0, le=255)
    value_tolerance: int = Field(default=70, ge=0, le=255)
    min_contour_area: int = Field(default=100, ge=0)
    min_circularity: float = Field(default=0.5, ge=0.0, le=1.0)
    min_solidity: float = Field(default=0.5, ge=0.0, le=1.0)

    @field_validator("target_color_rgb")
    @classmethod
    def validate_rgb(cls, value: tuple[int, int, int]) -> tuple[int, int, int]:
        if any(channel < 0 or channel > 255 for channel in value):
            raise ValueError("target_color_rgb channels must be in 0..255")
        return value


def default_color_markers() -> list[ColorMarkerConfig]:
    return [ColorMarkerConfig()]


class ColorDetectorConfig(KeypointDetectorConfig):
    """HSV colour-class detector that needs no model and no GPU.

    Each enabled marker produces one keypoint named after the marker. Detection
    runs on the full frame, so this stage must be a sibling of the pose stage.
    """

    detector_type: Literal["color"] = "color"
    session_backend: Literal["cpu"] = "cpu"
    markers: list[ColorMarkerConfig] = Field(default_factory=default_color_markers)
    use_morphological_ops: bool = True

    @model_validator(mode="after")
    def validate_markers(self) -> "ColorDetectorConfig":
        if not self.markers:
            raise ValueError("Colour detection requires at least one marker")
        names = [marker.name for marker in self.markers]
        if len(set(names)) != len(names):
            raise ValueError("Colour marker names must be unique")
        if not any(marker.enabled for marker in self.markers):
            raise ValueError("Enable at least one colour marker")
        return self

    @property
    def enabled_markers(self) -> tuple[ColorMarkerConfig, ...]:
        return tuple(marker for marker in self.markers if marker.enabled)
