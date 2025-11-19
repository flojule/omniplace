"""Computes actual pose in camera frame"""
from geometry_msgs.msg import Pose

import numpy as np

from tf_transformations import quaternion_from_matrix


def actual_pose(x, y, theta, depth, cx, cy, fx, fy) -> Pose:
    """Helper file for actual pose estimation.

    Input - detected objects with x,y,z and theta from object detection node
    Output - actual pose of the detected objects using camera properties in \
    camera frame"""

    # compute position in camera frame
    x_act = (x - cx) * depth/fx
    y_act = (y - cy) * depth/fy
    z_act = depth
    # compute rotation matrix
    T = np.array([[np.cos(theta), -np.sin(theta), 0, x_act],
                  [np.sin(theta), np.cos(theta), 0, y_act],
                  [0, 0, 1, z_act],
                  [0, 0, 0, 1]])
    # convert matrix to quaternion
    qx, qy, qz, qw = quaternion_from_matrix(T)
    # create pose message
    aPose = Pose()
    aPose.position.x = x_act
    aPose.position.y = y_act
    aPose.position.z = z_act
    aPose.orientation.x = qx
    aPose.orientation.y = qy
    aPose.orientation.z = qz
    aPose.orientation.w = qw

    return aPose
