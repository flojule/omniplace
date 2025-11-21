import math

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Header
from ultralytics import YOLO
from visualization_msgs.msg import Marker, MarkerArray

def get_depth(depth_matrix, x, y, w, h):
    """
    Compute object depth and height above ground.

    Args:
        depth_matrix (np.ndarray): Depth image in mm
        x, y, w, h (float/int): YOLO bounding box (center x,y, width, height)

    Returns:
        obj_depth_m (float): depth of object center in meters
        obj_height_m (float): object height above table in meters
    """
    # Convert to int
    x, y, w, h = map(int, [x, y, w, h])

    # object region size
    obj_region_size = max(6, min(w, h)//4)
    y0 = max(0, y - obj_region_size)
    y1 = min(depth_matrix.shape[0], y + obj_region_size)
    x0 = max(0, x - obj_region_size)
    x1 = min(depth_matrix.shape[1], x + obj_region_size)

    obj_region = depth_matrix[y0:y1, x0:x1].astype(float)
    obj_region[obj_region == 0] = np.nan
    obj_depth = np.nanmean(obj_region)

    # table region
    half_w = w // 2
    half_h = h // 2

    # Extend bounding box by factor of 2
    gx0 = max(0, x - 2*half_w)
    gx1 = min(depth_matrix.shape[1], x + 2*half_w)
    gy0 = max(0, y - 2*half_h)
    gy1 = min(depth_matrix.shape[0], y + 2*half_h)

    ground_region = depth_matrix[gy0:gy1, gx0:gx1].astype(float)

    # Mask out the object region itself
    oy0 = y0 - gy0
    oy1 = y1 - gy0
    ox0 = x0 - gx0
    ox1 = x1 - gx0
    ground_region[oy0:oy1, ox0:ox1] = np.nan

    # Remove invalid depth values
    ground_region[ground_region == 0] = np.nan
    table_depth = np.nanmean(ground_region)

    obj_height = table_depth - obj_depth
    return obj_depth/1000.0, obj_height/1000.0

def has_depth(depth_matrix, x, y, w, h):
    _, height = get_depth(depth_matrix, x, y, w, h)
    if height >= 0.05:
        return True
    return False


class YoloDetector(Node):

    def __init__(self):
        super().__init__('shape_detector')

        self.bridge = CvBridge()

        self.declare_parameter('training', False)
        self.training = self.get_parameter('training').value

        self.declare_parameter('weights_file', '')
        self.weights_file = (self.get_parameter('weights_file')
                           .get_parameter_value().string_value)
        if self.training:
            self.get_logger().info('Training model...')
            self.model = YOLO('yolo11n-obb.pt')
            self.model.train(data='/home/florian-jule/datasets/data.yaml',
                             epochs=10,
                             imgsz=320)
            self.get_logger().info('Training completed.')
        else:
            self.model = YOLO(self.weights_file)  # load trained model

        self.sub = self.create_subscription(Image, '/camera/camera/color/image_raw', self.callback, 10)

        # Publishers
        self.pub_overlay = self.create_publisher(
            Image, 'yolo/overlay', 10)
        self.pub_markers = self.create_publisher(
            MarkerArray, 'yolo/marker_array', 10)
        
        self.depth_sub = self.create_subscription(
            Image, "/camera/camera/aligned_depth_to_color/image_raw", self.depth_cb, 10
        )
        self.depth_frame = None

    def depth_cb(self, msg):
        self.depth_frame = self.bridge.imgmsg_to_cv2(
            msg, desired_encoding='passthrough'
        )

    def callback(self, msg):
        img = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        results = self.model(img)

        marker_array = MarkerArray()
        overlay = img.copy()

        if results is None or len(results) == 0:
            self.pub_overlay.publish(self.bridge.cv2_to_imgmsg(overlay, "bgr8"))
            self.pub_markers.publish(marker_array)
            self.get_logger().info("No detections")
            return

        obb_list = results[0].obb

        if obb_list is None or len(obb_list) == 0:
            self.pub_overlay.publish(self.bridge.cv2_to_imgmsg(overlay, "bgr8"))
            self.pub_markers.publish(marker_array)
            self.get_logger().info("No detections")
            return

        for i, obb in enumerate(obb_list):
            conf = float(obb.conf[0])

            if conf < 0.8:
                continue

            xc, yc, w, h, theta_rad = obb.xywhr[0].tolist()
            self.get_logger().info(f"OBB raw data: {obb}")
            theta_deg = math.degrees(theta_rad)
            if self.depth_frame is not None:
                obj_depth_m, obj_height_m = get_depth(self.depth_frame, xc, yc, w, h)
                self.get_logger().info(f"{obj_depth_m} {obj_height_m}")

            self.get_logger().info(f"Bounding Box {i}: center= ({xc},{yc}), w={w}, h={h}, angle={theta_deg:.1f}°")
            cls_id = int(obb.cls[0])
            class_name = self.model.names[cls_id]

            # overlay drawing
            label = f"{class_name} {conf:.2f}"
            rotatedRect = ((xc, yc), (w, h), theta_deg)
            cv2.boxPoints(rotatedRect)
            box = cv2.boxPoints(rotatedRect)
            box = box.astype(int)
            cv2.drawContours(overlay, [box], 0, (0, 255, 0), 2)
            cv2.circle(overlay, (int(xc), int(yc)), 4, (0, 0, 255), -1)
            cv2.putText(
                overlay,
                label,
                (int(xc), int(yc)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

            # CUBE marker
            cube = Marker()
            cube.header.stamp = msg.header.stamp
            # cube.header.frame_id = 'camera'
            cube.header.frame_id = 'map'
            cube.ns = "yolo"
            cube.id = i
            cube.type = Marker.CUBE
            cube.action = Marker.ADD

            S = 0.01  # scale factor from image pixels to world units

            cube.pose.position.x = xc * S
            cube.pose.position.y = yc * S
            cube.pose.position.z = 0.0
            cube.pose.orientation.x = 0.0
            cube.pose.orientation.y = 0.0
            cube.pose.orientation.z = math.sin(theta_rad / 2)
            cube.pose.orientation.w = math.cos(theta_rad / 2)

            cube.scale.x = w * S
            cube.scale.y = h * S
            cube.scale.z = 0.01

            cube.color.r = 0.0
            cube.color.g = 1.0
            cube.color.b = 0.0
            cube.color.a = 0.8

            marker_array.markers.append(cube)

            # TEXT marker
            text = Marker()
            text.header = cube.header
            text.ns = "yolo_text"
            text.id = i + 1000
            text.type = Marker.TEXT_VIEW_FACING
            text.action = Marker.ADD

            text.pose.position.x = xc * S
            text.pose.position.y = yc * S
            text.pose.position.z = 0.05

            # text.scale.x = 1.0
            # text.scale.y = 1.0
            text.scale.z = 0.5

            text.color.r = 1.0
            text.color.g = 1.0
            text.color.b = 1.0
            text.color.a = 1.0

            text.text = f"{class_name}\n{xc:.0f},{yc:.0f}\n{theta_deg:.0f}deg"

            marker_array.markers.append(text)

        # Publish results
        self.pub_overlay.publish(self.bridge.cv2_to_imgmsg(overlay, "bgr8"))
        self.pub_markers.publish(marker_array)


def main():
    rclpy.init()
    node = YoloDetector()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
