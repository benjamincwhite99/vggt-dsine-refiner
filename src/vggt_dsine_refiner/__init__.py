"""Model-independent geometry core for the VGGT + DSINE prototype."""

from .consensus import NormalConsensus, fuse_world_normals
from .contracts import Camera, NormalObservation
from .geometry import (
    angular_error_degrees,
    calibrate_normal_sign,
    camera_normals_to_world,
    normalize_vectors,
    perspective_log_depth_gradients,
    world_normals_to_camera,
)
from .integration import IntegrationResult, integrate_perspective_normals

__all__ = [
    "Camera",
    "IntegrationResult",
    "NormalConsensus",
    "NormalObservation",
    "angular_error_degrees",
    "calibrate_normal_sign",
    "camera_normals_to_world",
    "fuse_world_normals",
    "integrate_perspective_normals",
    "normalize_vectors",
    "perspective_log_depth_gradients",
    "world_normals_to_camera",
]
