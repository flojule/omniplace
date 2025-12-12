"""Camera calibration."""

import cv2

from cv_bridge import CvBridge

from geometry_msgs.msg import TransformStamped

import numpy as np

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import CameraInfo, Image

from tf2_ros import TransformBroadcaster

import tf_transformations


class CameraCalibration(Node):
    """Camera Calibration class."""

    def __init__(self):
        """Initialize CameraCalibration node."""
        super().__init__('camera_calibration_node')

        self.declare_parameter('marker_id', -1)
        self.declare_parameter('marker_length', 0.10)  # meters
        self.marker_id = self.get_parameter('marker_id').value
        self.marker_len = float(self.get_parameter('marker_length').value)

        self.sub_img = self.create_subscription(
            Image, '/camera/camera/color/image_raw', self.cb_img, 10
        )
        self.sub_cam = self.create_subscription(
            CameraInfo, '/camera/camera/color/camera_info', self.cb_cam, 10
        )
        self.pub = self.create_publisher(Image, '/debug_image', 10)

        self.dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.params = cv2.aruco.DetectorParameters()
        self.detector = cv2.aruco.ArucoDetector(self.dict, self.params)

        self.bridge = CvBridge()
        self.K = None
        self.D = None
        self.counter = 0
        half = self.marker_len / 2.0
        self.obj_pts = np.array(
            [[-half, half, 0], [half, half, 0],
             [half, -half, 0], [-half, -half, 0]],
            np.float32,
        )

        self.marker_robot_xdist = -0.30
        self.marker_robot_ydist = 0.0
        self.marker_robot_zdist = 0.0
        self.R_marker_robot = np.array(
            [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        )

        self.br = TransformBroadcaster(self)

    def cb_cam(self, msg: CameraInfo):
        """Camera info subscriber callback."""
        self.K = np.array(msg.k, dtype=float).reshape(3, 3)
        self.D = np.array(msg.d, dtype=float)
        self.intrinsic_mat = np.reshape(np.array(self.K), (3, 3))
        self.distortion = np.array(self.D)
        self.get_logger().info('intrinsics received')
        self.destroy_subscription(self.sub_cam)

    def cb_img(self, msg: Image):
        """Image subscriber callback."""
        if self.K is None:
            return
        img = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)

        if ids is None or len(corners) == 0:
            self.pub.publish(self.bridge.cv2_to_imgmsg(img, 'bgr8'))
            return

        if ids is not None:
            cv2.aruco.drawDetectedMarkers(img, corners)

        self.pub.publish(self.bridge.cv2_to_imgmsg(img, 'bgr8'))

        self.counter += 1
        idx = 0
        pts = corners[idx].reshape(4, 2).astype(np.float32)
        ok, rvec, tvec = cv2.solvePnP(
            self.obj_pts, pts, self.K, self.D, flags=cv2.SOLVEPNP_IPPE_SQUARE
        )

        if not ok:
            self.pub.publish(self.bridge.cv2_to_imgmsg(img, 'bgr8'))
            return

        cv2.aruco.drawDetectedMarkers(img, [corners[idx]])
        cv2.drawFrameAxes(img, self.K, self.D, rvec, tvec,
                          self.marker_len * 0.5)
        self.pub.publish(self.bridge.cv2_to_imgmsg(img, 'bgr8'))

        cv2.imshow('Image Display Window', img)
        cv2.waitKey(1)

        # Convert rvec -> rotation matrix
        R_cam_aruco, _ = cv2.Rodrigues(rvec)
        t_cam_aruco = tvec.reshape(3, 1)

        T_cam_aruco = np.eye(4)
        T_cam_aruco[:3, :3] = R_cam_aruco
        T_cam_aruco[:3, 3] = t_cam_aruco.flatten()

        quat = tf_transformations.quaternion_from_matrix(T_cam_aruco)

        time_stamp = self.get_clock().now().to_msg()
        # TF for aruco -> camera
        t_aruco_camera = TransformStamped()
        t_aruco_camera.header.stamp = time_stamp
        t_aruco_camera.header.frame_id = 'camera_link'
        t_aruco_camera.child_frame_id = 'aruco'

        t_aruco_camera.transform.translation.x = float(tvec[0])
        t_aruco_camera.transform.translation.y = float(tvec[1])
        t_aruco_camera.transform.translation.z = float(tvec[2])

        t_aruco_camera.transform.rotation.x = quat[0]
        t_aruco_camera.transform.rotation.y = quat[1]
        t_aruco_camera.transform.rotation.z = quat[2]
        t_aruco_camera.transform.rotation.w = quat[3]

        self.br.sendTransform(t_aruco_camera)

        # TF for aruco -> robot base
        t_aruco_robot = TransformStamped()
        t_aruco_robot.header.stamp = time_stamp
        t_aruco_robot.header.frame_id = 'aruco'
        t_aruco_robot.child_frame_id = 'base'

        t_aruco_robot.transform.translation.x = float(self.marker_robot_xdist)
        t_aruco_robot.transform.translation.y = float(self.marker_robot_ydist)
        t_aruco_robot.transform.translation.z = float(self.marker_robot_zdist)

        T_aruco_robot = np.eye(4)
        T_aruco_robot[:3, :3] = self.R_marker_robot
        T_aruco_robot[:3, 3] = np.array([
            self.marker_robot_xdist,
            self.marker_robot_ydist,
            self.marker_robot_zdist
        ])

        quat2 = tf_transformations.quaternion_from_matrix(T_aruco_robot)

        t_aruco_robot.transform.rotation.x = quat2[0]
        t_aruco_robot.transform.rotation.y = quat2[1]
        t_aruco_robot.transform.rotation.z = quat2[2]
        t_aruco_robot.transform.rotation.w = quat2[3]

        self.br.sendTransform(t_aruco_robot)


def main():
    """Run main function for camera calibration node."""
    rclpy.init()
    rclpy.spin(CameraCalibration())
    rclpy.shutdown()


if __name__ == '__main__':
    main()
