""" calculates grasp points for detected objects
Input - actual pose of the detected objects
Output - start grasp pose and end release pose for each object"""
import pyrealsense2 as rs

def get_camera_instrincs():
    pipe = rs.pipeline()

    # Start streaming
    profile = pipe.start()

    # Get the stream profile for the depth stream
    depth_profile = profile.get_stream(rs.stream.depth).as_video_stream_profile()

    # Retrieve the intrinsic parameters
    depth_intrinsics = depth_profile.get_intrinsics()

    # Access the individual parameters
    fx = depth_intrinsics.fx
    fy = depth_intrinsics.fy
    cx = depth_intrinsics.ppx # Principal point x (horizontal center)
    cy = depth_intrinsics.ppy # Principal point y (vertical center)

    pipe.stop()