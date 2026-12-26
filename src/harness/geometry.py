"""Pinhole camera 2D <-> 3D ray re-projection for latency-robust VLM pointing.

Unprojects a System 2 normalized 2D point ``(y_norm, x_norm)`` in ``0..1000``
captured at pose ``(pos_0, pitch_0, yaw_0)`` into a 3D world-frame target point
at nominal depth ``range_m``, then re-projects that 3D point into the live
camera pose ``(pos_1, pitch_1, yaw_1)``.

Camera convention matches MineStudio / ROCKET-3 ``project_voxel_to_screen``
(``fov_y = 70 deg``, ``PLAYER_EYE_HEIGHT = 1.62 m``), and transfers directly
to any calibrated pinhole camera + IMU/pose in MuJoCo, Isaac Lab, or real robots.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

PLAYER_EYE_HEIGHT = 1.62


@dataclass(frozen=True)
class CameraPose:
    x: float
    y: float
    z: float
    pitch: float  # degrees (+down, -up in Minecraft)
    yaw: float    # degrees

    def eye_xyz(self, eye_height: float = PLAYER_EYE_HEIGHT) -> np.ndarray:
        return np.array([self.x, self.y + eye_height, self.z], dtype=np.float64)


def _fov_tans(width: int, height: int, fov_y_deg: float = 70.0) -> tuple[float, float]:
    tan_y = math.tan(math.radians(fov_y_deg) / 2.0)
    aspect = float(width) / float(max(1, height))
    tan_x = tan_y * aspect
    return tan_x, tan_y


def unproject_norm_yx_to_world_ray(
    y_norm: float,
    x_norm: float,
    pose: CameraPose,
    width: int = 640,
    height: int = 360,
    fov_y_deg: float = 70.0,
) -> np.ndarray:
    """Return unit 3D world-space ray for normalized ``(y_norm, x_norm)`` in ``0..1000``."""
    tan_x, tan_y = _fov_tans(width, height, fov_y_deg)
    # Inverse of world_to_screen (which flips horizontal u -> width - u)
    nx = 1.0 - 2.0 * (float(x_norm) / 1000.0)
    ny = 1.0 - 2.0 * (float(y_norm) / 1000.0)

    x2 = nx * tan_x
    y2 = ny * tan_y
    z2 = 1.0
    norm = math.sqrt(x2 * x2 + y2 * y2 + z2 * z2)
    x2, y2, z2 = x2 / norm, y2 / norm, z2 / norm

    cos_p, sin_p = math.cos(-math.radians(pose.pitch)), math.sin(-math.radians(pose.pitch))
    cos_y, sin_y = math.cos(-math.radians(pose.yaw)), math.sin(-math.radians(pose.yaw))

    # Inverse pitch
    y1 = cos_p * y2 + sin_p * z2
    z1 = -sin_p * y2 + cos_p * z2
    x1 = x2

    # Inverse yaw
    rx = cos_y * x1 + sin_y * z1
    rz = -sin_y * x1 + cos_y * z1
    ry = y1
    return np.array([rx, ry, rz], dtype=np.float64)


def project_world_point_to_norm_yx(
    point_world: np.ndarray,
    pose: CameraPose,
    width: int = 640,
    height: int = 360,
    fov_y_deg: float = 70.0,
    eye_height: float = PLAYER_EYE_HEIGHT,
) -> tuple[float, float] | None:
    """Project a 3D world point into normalized ``(y_norm, x_norm)`` in ``0..1000``, or ``None`` if off-screen."""
    rel = np.asarray(point_world, dtype=np.float64) - pose.eye_xyz(eye_height)
    cos_y, sin_y = math.cos(-math.radians(pose.yaw)), math.sin(-math.radians(pose.yaw))
    cos_p, sin_p = math.cos(-math.radians(pose.pitch)), math.sin(-math.radians(pose.pitch))

    x1 = cos_y * rel[0] - sin_y * rel[2]
    z1 = sin_y * rel[0] + cos_y * rel[2]
    y1 = rel[1]

    y2 = cos_p * y1 - sin_p * z1
    z2 = sin_p * y1 + cos_p * z1
    x2 = x1
    if z2 <= 1e-4:
        return None

    tan_x, tan_y = _fov_tans(width, height, fov_y_deg)
    nx = x2 / (z2 * tan_x)
    ny = y2 / (z2 * tan_y)

    x_norm = (1.0 - nx) * 500.0
    y_norm = (1.0 - ny) * 500.0
    if 0.0 <= x_norm <= 1000.0 and 0.0 <= y_norm <= 1000.0:
        return (y_norm, x_norm)
    return None


def reproject_norm_point(
    point_yx: tuple[float, float],
    src_pose: CameraPose,
    dst_pose: CameraPose,
    range_m: float = 4.0,
    width: int = 640,
    height: int = 360,
    fov_y_deg: float = 70.0,
) -> tuple[int, int] | None:
    """Re-project a normalized ``(y, x)`` point from ``src_pose`` into ``dst_pose``."""
    ray = unproject_norm_yx_to_world_ray(
        point_yx[0], point_yx[1], src_pose, width=width, height=height, fov_y_deg=fov_y_deg
    )
    world_pt = src_pose.eye_xyz() + float(range_m) * ray
    proj = project_world_point_to_norm_yx(
        world_pt, dst_pose, width=width, height=height, fov_y_deg=fov_y_deg
    )
    if proj is None:
        return None
    return (int(round(proj[0])), int(round(proj[1])))


def estimate_target_world_xyz(
    pose: CameraPose,
    point_yx: tuple[float, float],
    range_m: float = 4.0,
    width: int = 640,
    height: int = 360,
    fov_y_deg: float = 70.0,
) -> tuple[float, float, float]:
    """Estimate 3D world ``(x, y, z)`` of a normalized 2D ``(y, x)`` point at ``range_m``."""
    ray = unproject_norm_yx_to_world_ray(
        point_yx[0], point_yx[1], pose, width=width, height=height, fov_y_deg=fov_y_deg
    )
    world_pt = pose.eye_xyz() + float(range_m) * ray
    return (float(world_pt[0]), float(world_pt[1]), float(world_pt[2]))


def maybe_reproject_target(
    dec_frame: np.ndarray,
    live_frame: np.ndarray,
    eff_pt: tuple[float, float] | None,
    eff_box: tuple[float, float, float, float] | None,
    dec_pose: CameraPose | None,
    cur_pose: CameraPose | None,
    *,
    width: int = 640,
    height: int = 360,
    range_m: float = 4.0,
    max_disp_m: float = 3.5,
    max_yaw_deg: float = 45.0,
) -> tuple[np.ndarray, tuple[float, float] | None, tuple[float, float, float, float] | None, bool, str]:
    """Guarded 3D re-projection of an async S2 target onto ``live_frame``.

    - If ``dec_pose == cur_pose`` (stationary/paused), skips re-projection AND
      preserves ``eff_box`` and ``dec_frame``.
    - If displacement exceeds ``max_disp_m`` or yaw delta exceeds ``max_yaw_deg``,
      skips re-projection as parallax-unsafe (preserving ``eff_box``).
    - Otherwise re-projects ``eff_pt`` onto ``live_frame`` (clearing ``eff_box``
      so SAM-2 segments crisply from the re-projected point).
    """
    if eff_pt is None or dec_pose is None or cur_pose is None:
        return dec_frame, eff_pt, eff_box, False, "no_pose"

    disp = math.sqrt(
        (cur_pose.x - dec_pose.x) ** 2
        + (cur_pose.y - dec_pose.y) ** 2
        + (cur_pose.z - dec_pose.z) ** 2
    )
    dyaw = abs(((cur_pose.yaw - dec_pose.yaw + 180.0) % 360.0) - 180.0)
    dpitch = abs(cur_pose.pitch - dec_pose.pitch)

    if disp < 1e-4 and dyaw < 1e-3 and dpitch < 1e-3:
        return dec_frame, eff_pt, eff_box, False, "stationary"

    if disp > max_disp_m or dyaw > max_yaw_deg:
        return dec_frame, eff_pt, eff_box, False, "parallax_unsafe"

    new_pt = reproject_norm_point(
        eff_pt,
        src_pose=dec_pose,
        dst_pose=cur_pose,
        range_m=range_m,
        width=width,
        height=height,
    )
    if new_pt is not None:
        return live_frame, new_pt, None, True, "hit"
    return dec_frame, eff_pt, eff_box, False, "miss"
