"""Computes actual pose in camera frame."""

import math

from geometry_msgs.msg import PoseStamped

from scipy.spatial.transform import Rotation as Rot


def actual_pose(x, y, theta_img, depth, height, cx, cy, fx, fy, frame_id):
    """Compute actual pose in camera frame from 2D detection and depth."""
    x_act = (x - cx) * depth / fx
    y_act = (y - cy) * depth / fy
    z_act = depth - height/2

    # Convert YOLO image angle to camera yaw
    yaw_cam = theta_img

    qx, qy, qz, qw = Rot.from_euler('xyz', [0, 0, yaw_cam]).as_quat()

    aPose = PoseStamped()
    aPose.header.frame_id = frame_id
    aPose.pose.position.x = x_act
    aPose.pose.position.y = y_act
    aPose.pose.position.z = z_act
    aPose.pose.orientation.x = qx
    aPose.pose.orientation.y = qy
    aPose.pose.orientation.z = qz
    aPose.pose.orientation.w = qw
    return aPose


def get_whr_obb(obb):
    """
    Return the width, height, angle of the long side of an OBB.

    obb.xyxyxyxy[0] is expected to be [x1, y1, x2, y2, x3, y3, x4, y4].
    """
    xy1, xy2, _, xy4 = obb.xyxyxyxy[0].tolist()

    x1, y1 = xy1
    x2, y2 = xy2
    x4, y4 = xy4

    dx12, dy12 = x2 - x1, y2 - y1
    dx14, dy14 = x4 - x1, y4 - y1

    # lengths
    len12 = math.hypot(dx12, dy12)
    len14 = math.hypot(dx14, dy14)

    # Pick the longer edge as the long side
    if len12 >= len14:
        dx, dy = dx12, dy12
        width = len12
        height = len14
    else:
        dx, dy = dx14, dy14
        width = len14
        height = len12

    angle = math.atan2(dy, dx)

    angle = wrap_angle(angle, math.pi)

    return width, height, angle


def wrap_angle(angle_rad: float, wrap_range: float) -> float:
    """Wrap angle to [-wrap_range/2, wrap_range/2]."""
    wrapped = (angle_rad + wrap_range / 2) % wrap_range - wrap_range / 2
    return wrapped
