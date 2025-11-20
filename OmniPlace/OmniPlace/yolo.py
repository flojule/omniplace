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


class YoloListener(Node):
    def __init__(self):
        super().__init__("yolo_listener")

        self.bridge = CvBridge()
        self.model = YOLO("yolo11n-obb.pt")
        self.model.train(data="/home/florian-jule/datasets/data.yaml", epochs=10)

        # self.model = YOLO("/home/florian-jule/datasets/runs/detect/train/weights/best.pt")  # load trained model

        self.sub = self.create_subscription(Image, "image", self.callback, 10)

        self.pub_overlay = self.create_publisher(Image, "yolo/overlay", 10)
        self.pub_markers = self.create_publisher(MarkerArray, "yolo/markers", 10)

    def callback(self, msg):
        img = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        results = self.model(img)

        marker_array = MarkerArray()
        overlay = img.copy()

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, threshold = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

        contours, _ = cv2.findContours(threshold, cv2.RETR_TREE,
                                       cv2.CHAIN_APPROX_SIMPLE)

        for i, box in enumerate(results[0].boxes):
            # ---------------------------
            # YOLO bounding box
            # ---------------------------
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            class_name = self.model.names[cls_id]

            # ---------------------------
            # Center in pixel coordinates
            # ---------------------------
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            cx_i, cy_i = int(cx), int(cy)

            # ---------------------------
            # ORIENTATION (θ) via PCA
            # ---------------------------
            theta_deg = 0.0
            crop = img[y1:y2, x1:x2]

            if crop.size > 0:
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                _, thresh = cv2.threshold(
                    gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
                )

                contours, _ = cv2.findContours(
                    thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )

                if len(contours) > 0:
                    cnt = max(contours, key=cv2.contourArea)
                    pts = cnt.reshape(-1, 2).astype(np.float32)

                    if pts.shape[0] > 5:
                        mean, eigenvectors = cv2.PCACompute(pts, mean=None)
                        angle_rad = math.atan2(eigenvectors[0, 1], eigenvectors[0, 0])
                        theta_deg = math.degrees(angle_rad)


            # ---------------------------
            # DRAW on overlay image
            # ---------------------------
            label = f"{class_name} ({cx_i},{cy_i}) θ={theta_deg:.1f}°"
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.circle(overlay, (cx_i, cy_i), 4, (0, 0, 255), -1)
            cv2.putText(
                overlay,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

            # ---------------------------
            # RVIZ Markers
            # ---------------------------

            # CUBE marker
            cube = Marker()
            cube.header = Header(stamp=msg.header.stamp, frame_id="camera")
            cube.ns = "yolo"
            cube.id = i
            cube.type = Marker.CUBE
            cube.action = Marker.ADD

            cube.pose.position.x = cx / 100.0
            cube.pose.position.y = cy / 100.0
            cube.pose.position.z = 0.0

            cube.scale.x = (x2 - x1) / 100.0
            cube.scale.y = (y2 - y1) / 100.0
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

            text.pose.position.x = cx / 100.0
            text.pose.position.y = cy / 100.0
            text.pose.position.z = 0.05

            text.scale.z = 0.05
            text.color.r = 1.0
            text.color.g = 1.0
            text.color.b = 1.0
            text.color.a = 1.0

            text.text = f"{class_name}: ({cx_i},{cy_i}), θ={theta_deg:.1f}°"

            marker_array.markers.append(text)

        # Publish results
        self.pub_overlay.publish(self.bridge.cv2_to_imgmsg(overlay, "bgr8"))
        self.pub_markers.publish(marker_array)


def main():
    rclpy.init()
    node = YoloListener()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
