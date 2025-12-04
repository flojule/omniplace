"""Computes actual pose in camera frame"""
from geometry_msgs.msg import PoseStamped

import numpy as np

from tf_transformations import quaternion_from_euler


def actual_pose(x, y, theta_img, depth, height, cx, cy, fx, fy, frame_id):
    x_act = (x - cx) * depth / fx
    y_act = (y - cy) * depth / fy
    z_act = depth - height/2

    # Convert YOLO image angle to camera yaw
    yaw_cam = -theta_img

    qx, qy, qz, qw = quaternion_from_euler(0, 0, yaw_cam)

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
