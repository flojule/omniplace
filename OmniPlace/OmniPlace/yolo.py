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


class YoloDetector(Node):
    def __init__(self):
        super().__init__('shape_detector')

        self.bridge = CvBridge()


        # self.model = YOLO('yolo11n-obb.pt')
        # self.model.train(data='/home/florian-jule/datasets/data.yaml',
        #                  epochs=10,
        #                  imgsz=320)

        self.model = YOLO("/home/florian-jule/datasets/runs/obb/train/weights/best.pt")  # load trained model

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

        if results is None or len(results) == 0:
            self.pub_overlay.publish(self.bridge.cv2_to_imgmsg(overlay, "bgr8"))
            self.pub_markers.publish(marker_array)
            self.get_logger().info("No detections")
            return
        
        boxes = results[0].obb

        if boxes is None or len(boxes) == 0:
            self.pub_overlay.publish(self.bridge.cv2_to_imgmsg(overlay, "bgr8"))
            self.pub_markers.publish(marker_array)
            self.get_logger().info("No detections")
            return
        
        h, w = img.shape[:2]
        
        for i, box in enumerate(boxes):
            conf = float(box.conf[0])

            if conf < 0.85:
                continue

            # For OBB, xyxy is still provided for enclosing axis-aligned box
            xyxy = box.xyxy[0].tolist()
            x1, y1, x2, y2 = map(int, xyxy)

            self.get_logger().info(f"Box {i}: ({x1},{y1})-({x2},{y2})")

            # # clamp to image bounds just in case
            # x1 = max(0, min(w - 1, x1))
            # x2 = max(0, min(w - 1, x2))
            # y1 = max(0, min(h - 1, y1))
            # y2 = max(0, min(h - 1, y2))

            # if x2 <= x1 or y2 <= y1:
            #     self.get_logger().warn(f"Skipping invalid box {i}")
            #     continue

            cls_id = int(box.cls[0])
            class_name = self.model.names[cls_id]

            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            cx_i, cy_i = int(cx), int(cy)

            # Simple overlay drawing
            label = f"{class_name} {conf:.2f}"
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.circle(overlay, (cx_i, cy_i), 4, (0, 0, 255), -1)
            cv2.putText(
                overlay,
                label,
                (x1, max(0, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

           

            # x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

            # cls_id = int(box.cls[0])
            # conf = float(box.conf[0])
            # class_name = self.model.names[cls_id]
            # cx = (x1 + x2) / 2
            # cy = (y1 + y2) / 2
            # cx_i, cy_i = int(cx), int(cy)

            # theta_deg = 0.0
            # crop = img[y1:y2, x1:x2]

            # if crop.size > 0:
            #     gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            #     _, thresh = cv2.threshold(
            #         gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            #     )

            #     contours, _ = cv2.findContours(
            #         thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            #     )

            #     if len(contours) > 0:
            #         cnt = max(contours, key=cv2.contourArea)
            #         pts = cnt.reshape(-1, 2).astype(np.float32)

            #         if pts.shape[0] > 5:
            #             mean, eigenvectors = cv2.PCACompute(pts, mean=None)
            #             angle_rad = math.atan2(eigenvectors[0, 1], eigenvectors[0, 0])
            #             theta_deg = math.degrees(angle_rad)


            # # ---------------------------
            # # DRAW on overlay image
            # # ---------------------------
            # label = f"{class_name} ({cx_i},{cy_i}) θ={theta_deg:.1f}°"
            # cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), 2)
            # cv2.circle(overlay, (cx_i, cy_i), 4, (0, 0, 255), -1)
            # cv2.putText(
            #     overlay,
            #     label,
            #     (x1, y1 - 10),
            #     cv2.FONT_HERSHEY_SIMPLEX,
            #     0.6,
            #     (0, 255, 0),
            #     2,
            # )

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

            # text.text = f"{class_name}: ({cx_i},{cy_i}), θ={theta_deg:.1f}°"
            text.text = f"{class_name}: ({cx_i},{cy_i})"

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
