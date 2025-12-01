"""Computes actual pose in camera frame"""
from geometry_msgs.msg import PoseStamped

import numpy as np

from tf_transformations import quaternion_from_matrix


def actual_pose(x, y, theta, depth, height, cx, cy, fx, fy, frame_id
                ) -> PoseStamped:
    """Helper file for actual pose estimation.

    Input - detected objects with x,y,z and theta from object detection node
    Output - actual pose of the detected objects using camera properties in \
    camera frame"""

    # compute position in camera frame
    x_act = (x - cx) * depth/fx
    y_act = (y - cy) * depth/fy
    z_act = depth
    # compute rotation matrix
    theta = -theta # convert camera angle to ros angle 
    T = np.array([[np.cos(theta), -np.sin(theta), 0, x_act],
                  [np.sin(theta), np.cos(theta), 0, y_act],
                  [0, 0, 1, z_act],
                  [0, 0, 0, 1]])
    # convert matrix to quaternion
    qx, qy, qz, qw = quaternion_from_matrix(T)
    # create pose message
    aPose = PoseStamped()
    aPose.header.frame_id = frame_id
    aPose.pose.position.x = x_act
    aPose.pose.position.y = y_act
    aPose.pose.position.z = z_act - height/2
    aPose.pose.orientation.x = qx
    aPose.pose.orientation.y = qy
    aPose.pose.orientation.z = qz
    aPose.pose.orientation.w = qw

    return aPose
