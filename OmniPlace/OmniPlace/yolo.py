import math

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from std_msgs.msg import Header
from ultralytics import YOLO
from visualization_msgs.msg import Marker, MarkerArray
from OmniPlace.planning_scene import PlanningScene

from OmniPlace.actual_pose import actual_pose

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
    if height >= 0.02:
        return True
    return False

def pose_distance(pose1, pose2):
    diff = (np.array([pose1.position.x, pose1.position.y, pose1.position.z]) -
            np.array([pose2.position.x, pose2.position.y, pose2.position.z]))
    return np.linalg.norm(diff)

class YoloDetector():

    def __init__(self, node: Node):
        self.bridge = CvBridge()
        self.node = node
        self.node.declare_parameter('training', False)
        self.training = self.node.get_parameter('training').value

        self.node.declare_parameter('weights_file', '')
        self.weights_file = (self.node.get_parameter('weights_file')
                           .get_parameter_value().string_value)
        if self.training:
            self.node.get_logger().info('Training model...')
            self.model = YOLO('yolo11n-obb.pt')
            self.model.train(data='/home/florian-jule/datasets/data.yaml',
                             epochs=10,
                             imgsz=320)
            self.node.get_logger().info('Training completed.')
        else:
            self.model = YOLO(self.weights_file)  # load trained model

        self.sub = self.node.create_subscription(Image, 
                                                 '/camera/camera/color/image_raw',
                                                 self.callback, 10)

        self.camera_info_sub = self.node.create_subscription(CameraInfo, 
                                                             '/camera/camera/color/camera_info',
                                                             self.camera_info_cb, 10)
        self.depth_sub = self.node.create_subscription(
            Image, "/camera/camera/aligned_depth_to_color/image_raw",
            self.depth_cb, 10
        )
        self.camera_info = None

        # Publishers
        self.pub_overlay = self.node.create_publisher(
            Image, 'yolo/overlay', 10)
        self.depth_frame = None
        self.detected_objects = []
        self.detected_targets = []
        self.object_numbers = {'triangle': 0,
                               'rectangle': 0,
                               'square': 0,
                               'circle': 0}

        self.planning_scene = PlanningScene(node)
    
    def camera_info_cb(self, msg):
        self.camera_info = msg

    def depth_cb(self, msg):
        self.depth_frame = self.bridge.imgmsg_to_cv2(
            msg, desired_encoding='passthrough'
        )

    def callback(self, msg):
        img = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        results = self.model(img)
        overlay = img.copy()

        if results is None or len(results) == 0:
            self.pub_overlay.publish(self.bridge.cv2_to_imgmsg(overlay, "bgr8"))
            self.node.get_logger().info("No detections")
            return

        obb_list = results[0].obb

        if obb_list is None or len(obb_list) == 0:
            self.pub_overlay.publish(self.bridge.cv2_to_imgmsg(overlay, "bgr8"))
            self.node.get_logger().info("No detections")
            return
        
        if self.depth_frame is None or self.camera_info is None:
            return
        # reset detected objects and targets every frame update
        self.detected_objects = []
        self.detected_targets = []
        for i, obb in enumerate(obb_list):
            conf = float(obb.conf[0])

            if conf < 0.8:
                continue

            xc, yc, w, h, theta_rad = obb.xywhr[0].tolist()
            self.node.get_logger().info(f"OBB raw data: {obb}")
            theta_deg = math.degrees(theta_rad)

            obj_depth_m, obj_height_m = get_depth(self.depth_frame, xc, yc, w, h)
            self.node.get_logger().info(f"{obj_depth_m} {obj_height_m}")

            self.node.get_logger().info(f"Bounding Box {i}: center= ({xc},{yc}), w={w}, h={h}, angle={theta_deg:.1f}°")
            cls_id = int(obb.cls[0])
            class_name = self.model.names[cls_id]

            # logic to handle adding stuff to planning scene

            # get camera data
            fx = self.camera_info.k[0]
            fy = self.camera_info.k[4]
            cx = self.camera_info.k[2]
            cy = self.camera_info.k[5]

            # get object pose in camera frame
            aPose = actual_pose(xc, yc, theta_rad, obj_depth_m,
                                obj_height_m, cx, cy, fx, fy, 'camera_tf')

            # convert pose to frame of "base" of fer franka robot
            # assume we have a transform between base and camera frame itself from some other code
            wPose = aPose

            # convert width and height to meters from pixels
            rw = w * obj_depth_m/fx
            rh = h * obj_depth_m/fy

            # construct dictionary entry for item
            item = {
                'yolo_id': class_name,
                'size': (rw, rh),
                'height': obj_height_m,
                'pose': wPose.pose,
                'act_id': None
            }
            # determine whether item is object or target
            if has_depth(self.depth_frame, xc, yc, w, h):
                self.detected_objects.append(item)
            else:
                self.detected_targets.append(item)
            
        # Publish results
        self.pub_overlay.publish(self.bridge.cv2_to_imgmsg(overlay, "bgr8"))
        # assign ids for each object
        self.assign_object_id()
        # match each target to object
        self.match_targets()


    def assign_object_id(self):
        for obj in self.detected_objects:
            self.detected_objects[obj['yolo_id']] += 1
        return self.detected_objects

    def match_targets(self):

        for target in self.detected_targets:
            # compute cost between this target and all objects of same type
            costs = [self.cost_fun(obj, target)
                     for obj in self.detected_objects
                     if (obj['yolo_id'] == target['yolo_id'] and
                         self.cost_fun(obj, target) <= 0.5)]
            
            if costs is None:
                target['act_id'] = -1
                continue
            # match id based on the lowest cost
            obj = self.detected_objects[np.argmin(costs)]
            target['act_id'] = obj['act_id']

    def cost_fun(self, obj, target):
        return np.linalg.norm(np.array(obj['size']) -
                              np.array(target['size']))
    