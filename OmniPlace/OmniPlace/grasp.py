""" calculates grasp points for detected objects
Input - actual pose of the detected objects
Output - start grasp pose and end release pose for each object"""

"""
Different frames used

rviz fixed frame: forward (x), left (y), up (z)
gripper frame: forward (x), right(y), down (z)
camera image frame (camera is pointed down): forward (x), right (y), down (z):
"""

def grasp_pose(actual_pose):
