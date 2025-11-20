""" calculates grasp points for detected objects
Input - actual pose of the detected objects
Output - start grasp pose and end release pose for each object"""

from tf2_ros import TransformStamped
import rclpy
from tf2_ros import TransformException
from tf2_ros.buffer import Buffer



def grasp_pose(actual_pose):
    frame_dif = self.transform_lookup('camera', 'base_link')



def transform_lookup(self, to_frame_rel, from_frame_rel):
    """
    Lookup transform between two frames.

    Parameters
    ----------
    to_frame_rel : str
        Name of the destination frame.
    from_frame_rel : str
        Name of the source frame.

    Returns
    -------
    geometry_msgs/msg/TransformStamped or None
        Transform between the two frames if found, otherwise None.

    """
    try:
        t = self.tf_buffer.lookup_transform(
            to_frame_rel, from_frame_rel, rclpy.time.Time()
        )
        return t

    except TransformException:
        pass
