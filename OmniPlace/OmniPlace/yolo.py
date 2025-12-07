import math
import numpy as np
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from ultralytics import YOLO
from enum import Enum, auto
from OmniPlace.actual_pose import actual_pose
from copy import deepcopy
import rclpy
import cv2
from geometry_msgs.msg import PoseStamped
from tf2_ros import Buffer, TransformListener, TransformException
from tf2_geometry_msgs import do_transform_pose
from rclpy.duration import Duration
import time
from tf_transformations import euler_from_quaternion, quaternion_from_euler, quaternion_matrix
from geometry_msgs.msg import Quaternion
from visualization_msgs.msg import Marker, MarkerArray



MESH_PATHS = {
    "square":    "package://OmniPlace/meshes/square.stl",
    "rectangle": "package://OmniPlace/meshes/Rectangle.stl",
    "circle":    "package://OmniPlace/meshes/Cylinder.stl",
    "triangle":  "package://OmniPlace/meshes/triangle.stl",
    "star":      "package://OmniPlace/meshes/Star.stl",
}

class YOLO_STATE(Enum):
    SCAN = auto()
    IDLE = auto()
    SCAN_COMPLETE = auto()

class YoloDetector():

    def __init__(self, node: Node, callback_group=None):
        self.node = node
        self.scan = True
        self.bridge = CvBridge()
        self.debug = True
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
            self.node.get_logger().info(f"{self.weights_file}")
            self.model = YOLO(self.weights_file)  # load trained model

        self.sub = self.node.create_subscription(Image, 
                                            '/camera/camera/color/image_raw',
                                            self.callback, 10, callback_group=callback_group)

        self.camera_info_sub = self.node.create_subscription(CameraInfo, 
                                                        '/camera/camera/color/camera_info',
                                                        self.camera_info_cb, 10, callback_group=callback_group)
        self.depth_sub = self.node.create_subscription(
            Image, '/camera/camera/aligned_depth_to_color/image_raw',
            self.depth_cb, 10, callback_group=callback_group
        )
        self.camera_info = None
        self.buffer = []
        self.final_detections = []
        # Publishers
        self.pub_overlay = self.node.create_publisher(
            Image, 'yolo/overlay', 10)
        self.depth_frame = None
        self.num_frames = 0
        self.yolo_state = YOLO_STATE.IDLE

        self.min_area = 200
        self.prev_mask: np.ndarray | None = None

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self.node, spin_thread=True)

        self.robot_frame = 'base'
        self.camera_frame = 'camera_link'    
        self.static_cam_to_robot = None

        self.marker_pub = self.node.create_publisher(
            MarkerArray, 'yolo/markers', 10
        )
        self.marker_id = 0
        self.apriltag_bbox = None
        dict_name = "DICT_4X4_1000"
        dictionary_id = cv2.aruco.__getattribute__(dict_name)
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(dictionary_id)
        self.aruco_params = cv2.aruco.DetectorParameters()

    def log_item(self, prefix: str, item: dict):
        """Log a single detection"""
        pos = item['pose'].pose.position
        ori = item['pose'].pose.orientation
        size = item['size']
        angle = item['angle_rad']
        self.node.get_logger().info(
            f"{prefix} yolo_id={item['yolo_id']}, "
            f"type={item['type']}, act_id={item['act_id']}, "
            f"pos=({pos.x:.3f}, {pos.y:.3f}, {pos.z:.3f}) ori=({ori.x:.3f}, {ori.y:.3f}, {ori.z:.3f} {ori.w:.3f}), "
            f"size=(w={size[0]:.3f}, h={size[1]:.3f}, z_height={size[2]:.3f}),"
            f"angle={angle}",
        )

    
    def camera_info_cb(self, msg):
        self.camera_info = msg

    def depth_cb(self, msg):
        self.depth_frame = self.bridge.imgmsg_to_cv2(
            msg, desired_encoding='passthrough'
        )

    def get_ignore_region_rect(self, img_shape):
        """
        If we have a live AprilTag bbox, use that; otherwise fall back
        to the old hard-coded region.
        """
        h, w = img_shape[:2]

        if self.apriltag_bbox is not None:
            x0, y0, x1, y1 = self.apriltag_bbox
            # Clamp to image bounds
            x0 = max(0, min(w-1, x0))
            x1 = max(0, min(w-1, x1))
            y0 = max(0, min(h-1, y0))
            y1 = max(0, min(h-1, y1))
            return x0, y0, x1, y1

        # Fallback: your previous hard-coded box (if tag not found)
        cx = int(w * 0.56)
        cy = int(h * 0.35)
        box_w = int(w * 0.15)
        box_h = int(h * 0.19)

        x0 = max(0, cx - box_w // 2)
        x1 = min(w, cx + box_w // 2)
        y0 = max(0, cy - box_h // 2)
        y1 = min(h, cy + box_h // 2)

        return x0, y0, x1, y1

    
    def draw_ignore_region(self, img):
        x0, y0, x1, y1 = self.get_ignore_region_rect(img.shape)
        cv2.rectangle(
            img,
            (x0, y0),
            (x1, y1),
            (0, 0, 255),  # red box
            2
        )

    def update_apriltag_bbox_from_image(self, bgr_img):
        if self.aruco_dict is None or self.aruco_params is None:
            return

        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        detector = cv2.aruco.ArucoDetector(self.aruco_dict, self.aruco_params)
        corners, ids, rejected = detector.detectMarkers(gray)

        if ids is None or len(ids) == 0:
            self.apriltag_bbox = None
            return

        pts = corners[0][0]
        tag_corners_px = [(float(p[0]), float(p[1])) for p in pts]

        self.update_apriltag_bbox(tag_corners_px)

        if self.debug:
            self.node.get_logger().info(
                f"ArUco tag corners: {tag_corners_px}, bbox={self.apriltag_bbox}"
            )

    def update_apriltag_bbox(self, tag_corners_px):
        xs = [c[0] for c in tag_corners_px]
        ys = [c[1] for c in tag_corners_px]

        pad = 5
        x0 = int(min(xs) - pad)
        y0 = int(min(ys) - pad)
        x1 = int(max(xs) + pad)
        y1 = int(max(ys) + pad)

        self.apriltag_bbox = (x0, y0, x1, y1)


    def filter_out_center_detections(self, results, img_shape):
        if results is None or len(results) == 0:
            return results

        x0, y0, x1, y1 = self.get_ignore_region_rect(img_shape)
        r = results[0]

        if hasattr(r, "obb") and r.obb is not None and len(r.obb) > 0:
            keep_indices = []
            removed_any = False

            for i, obb in enumerate(r.obb):
                xc, yc, w_box, h_box, rot = obb.xywhr[0].tolist()

                inside_ignore = (x0 <= xc <= x1) and (y0 <= yc <= y1)

                if inside_ignore:
                    removed_any = True
                    continue 

                keep_indices.append(i)

            if removed_any and self.debug:
                self.node.get_logger().info(
                    "removed AprilTag detection within ignore region"
                )

            if keep_indices:
                r.obb = r.obb[keep_indices]
            else:
                r.obb = r.obb[:0]

        return results


    def callback(self, msg):
        #self.node.get_logger().info(f"{self.yolo_state}")
        if self.scan:
            if self.yolo_state != YOLO_STATE.SCAN:
                return
            if self.num_frames >= 60:
                self.num_frames = 0
                self.update_objects()
                self.yolo_state = YOLO_STATE.SCAN_COMPLETE
                return
        
        img = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        self.update_apriltag_bbox_from_image(img)
        # mask = self.apply_mask(img)

        # yolo_input = cv2.merge([mask, mask, mask])
        # results = self.model(yolo_input)
        
        results = self.model(img)
        results = self.filter_out_center_detections(results, img.shape)

        overlay = img.copy()
        self.draw_ignore_region(overlay)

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
        detection = []
        for i, obb in enumerate(obb_list):
            conf = float(obb.conf[0])

            if conf < 0.65:
                continue

            xc, yc, w, h, theta_rad_raw = obb.xywhr[0].tolist()
            #self.node.get_logger().info(f"OBB raw data: {obb}")
            theta_rad = theta_rad_raw
            if h > w:
                theta_rad = theta_rad + math.pi / 2.0
                w, h = h, w
            theta_rad = (theta_rad + math.pi) % (2.0 * math.pi) - math.pi
            theta_deg = math.degrees(theta_rad)

            obj_depth_m, obj_height_m = self.get_depth(self.depth_frame, xc, yc, w, h)
            self.node.get_logger().info(f"{obj_depth_m} {obj_height_m} {theta_deg}")

            # self.node.get_logger().info(f"Bounding Box {i}: center= ({xc},{yc}), w={w}, h={h}, angle={theta_deg:.1f}°")
            cls_id = int(obb.cls[0])
            class_name = self.model.names[cls_id]

            # overlay drawing
            # label = f"{class_name} {conf:.2f}"

            # rotatedRect = ((xc, yc), (w, h), theta_deg)
            # cv2.boxPoints(rotatedRect)
            # box = cv2.boxPoints(rotatedRect)
            # box = box.astype(int)
            # cv2.drawContours(overlay, [box], 0, (0, 255, 0), 2)

            # length = max(w, h) * 0.5  # or a fixed length, e.g. 30
            # angle_rad = math.radians(theta_deg)
            # x_end = int(xc + length * math.cos(angle_rad))
            # y_end = int(yc + length * math.sin(angle_rad))

            # cv2.circle(overlay, (int(xc), int(yc)), 4, (0, 0, 255), -1)
            # cv2.line(
            #     overlay,
            #     (int(xc), int(yc)),
            #     (x_end, y_end),
            #     (255, 0, 0),  # blue orientation vector
            #     2,
            # )
            # cv2.putText(
            #     overlay,
            #     label,
            #     (int(xc), int(yc)),
            #     cv2.FONT_HERSHEY_SIMPLEX,
            #     0.6,
            #     (0, 255, 0),
            #     2,
            # )

            # get camera data
            fx = self.camera_info.k[0]
            fy = self.camera_info.k[4]
            cx = self.camera_info.k[2]
            cy = self.camera_info.k[5]

            # get object pose in camera frame
            aPose_cam = actual_pose(xc, yc, theta_rad, obj_depth_m,
                                    obj_height_m, cx, cy, fx, fy, 'camera_link')

            aPose_cam.header.frame_id = self.camera_frame
            aPose_robot_base = self.camera_to_robot_pose(aPose_cam)

            if aPose_robot_base is None:
            # fall back to camera frame if TF not yet available
                aPose_robot_base = aPose_cam

            # convert width and height to meters from pixels
            rw = w * obj_depth_m/fx
            rh = h * obj_depth_m/fy

            # construct dictionary entry for item
            item = {
                'yolo_id': class_name,
                'size': [rw, rh, obj_height_m],
                'type': None,
                'pose': aPose_robot_base,
                'act_id': None,
                'angle_rad': theta_rad,
                'angle_raw_rad': theta_rad_raw,
                'matched': False
            }

            self.node.get_logger().info(f"Initial angle: {item['angle_rad']}")
            self.minimize_angle(item)
            self.node.get_logger().info(f"Minimized angle: {item['angle_rad']}")

            if self.debug:
                self.log_item("FRAME DET", item)

                theta_deg = math.degrees(item['angle_rad'])
                # draw

                label = f"{class_name} {conf:.2f}"

                theta_deg = math.degrees(item['angle_rad'])
                w, h = item['size'][0], item['size'][1]

                rotatedRect = ((xc, yc), (w, h), theta_deg)
                cv2.boxPoints(rotatedRect)
                box = cv2.boxPoints(rotatedRect)
                box = box.astype(int)
                cv2.drawContours(overlay, [box], 0, (0, 255, 0), 2)

                length = max(w, h) * 0.5  # or a fixed length, e.g. 30
                angle_rad = math.radians(theta_deg)
                x_end = int(xc + length * math.cos(angle_rad))
                y_end = int(yc + length * math.sin(angle_rad))

                cv2.circle(overlay, (int(xc), int(yc)), 4, (0, 0, 255), -1)
                cv2.line(
                    overlay,
                    (int(xc), int(yc)),
                    (x_end, y_end),
                    (255, 0, 0),  # blue orientation vector
                    2,
                )
                cv2.putText(
                    overlay,
                    label,
                    (int(xc), int(yc)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )

            detection.append(item)
            
        # Publish results
        self.pub_overlay.publish(self.bridge.cv2_to_imgmsg(overlay, 'bgr8'))

        if self.debug:
            
            cv2.imshow("overlay", overlay)
            # debug_bgr = cv2.merge([mask, mask, mask])
            # cv2.imshow("mask", debug_bgr)
            
        cv2.waitKey(1)
        #append detections to buffer
        if self.scan:
            self.buffer.append(detection)
            self.num_frames += 1
    
    def get_depth(self, depth_matrix, x, y, w, h):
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
        obj_height = obj_height/1000.0
        obj_depth = obj_depth/1000.0
        obj_height = obj_height if obj_height > 0 else 0.001 
        return obj_depth, obj_height
    
    def clear_buffer(self):
        self.buffer = []

    def get_detections(self):
        if self.yolo_state == YOLO_STATE.SCAN_COMPLETE:
            det_copy = deepcopy(self.final_detections)
            # reset scan state so subsequent calls won't re-use the same data
            self.final_detections = []
            self.yolo_state = YOLO_STATE.IDLE
            return det_copy
        return []
    
    def start_scan(self):
        self.num_frames = 0
        self.clear_buffer()
        self.node.get_logger().info("yolo starting scan")
        self.yolo_state = YOLO_STATE.SCAN
        self.node.get_logger().info("yolo state changed")

    def update_objects(self):
        scan_items = []
        self.final_detections = []

        for scan_frame in self.buffer:
            scan_items.extend(scan_frame)
        if self.debug:
            self.node.get_logger().info(
                f"update_objects: total frames={len(self.buffer)}, "
                f"total items={len(scan_items)}"
            )

        if not scan_items:
            return False

        scan_groups = self.group_scan_items(scan_items,
                                   pos_thresh=0.03,
                                   size_thresh=0.02,
                                   sort_by_depth=True)
        
        if self.debug:
            self.node.get_logger().info(
                f"group_scan_items -> {len(scan_groups)} groups"
            )
            for gi, g in enumerate(scan_groups):
                self.node.get_logger().info(
                    f"  Group {gi}: class={g[0]['yolo_id']}, "
                    f"type={g[0]['type']}, members={len(g)}"
                )
        # Now compute final median representatives
        for group in scan_groups:
            final_est = self.average_group(group)
            final_est['type'] = (
                'object' if final_est['size'][2] > 0.03 else 'target'
            )
            final_est['size'][2] = (
                0.05 if final_est['size'][2] > 0.03 else 0.001
            )
            final_est['pose'].pose.position.z = (
                0.05/2 if final_est['size'][2] > 0.03 else -0.001/2
            )
            self.final_detections.append(final_est)

        # Assign act_id after grouping
        self.assign_act_ids()

        # Match objects to targets
        self.match_targets()

        if self.debug:
            self.node.get_logger().info("Final detections after grouping & typing:")
            for i, obj in enumerate(self.final_detections):
                self.log_item(f"FINAL[{i}]", obj)
        # self.publish_markers_for_final_detections()

        self.node.detections = self.final_detections
        self.node.mpi.scene.refresh_scene()

        return True

    def assign_act_ids(self):
        """
        Assigns incremental act_id values for each object.
        Example:
            circles get IDs 0,1,2,...
            squares get IDs 0,1,...
        Mutates the objects list.
        """
        # Track counters for each shape
        counters = {}  # { 'circle': 0, 'square': 0, ... }
        
        for obj in self.final_detections:
            if obj['type'] == 'object':
                shape = obj['yolo_id']

                # Initialize counter for this shape type
                if shape not in counters:
                    counters[shape] = 0

                # Assign act_id
                obj['act_id'] = counters[shape]

                # Increment the counter for next object of same type
                counters[shape] += 1

    def in_group(self, item1, item2,
                 pos_thresh=0.1,
                 size_thresh=0.1):
        # Must be same class
        if item1['yolo_id'] != item2['yolo_id']:
            return False
        # Must be same type (object or target)
        if item1['type'] != item2['type']:
            return False

        # Must share similar position
        p1 = np.array([item1['pose'].pose.position.x, item1['pose'].pose.position.y, item1['pose'].pose.position.z])
        p2 = np.array([item2['pose'].pose.position.x, item2['pose'].pose.position.y, item2['pose'].pose.position.z])
        if np.linalg.norm(p1 - p2) > pos_thresh:
            return False

        # Must share similar size (length, width, height)
        sa = np.array(item1['size'])
        sb = np.array(item2['size'])
        if np.linalg.norm(sa - sb) > size_thresh:
            return False
        return True
    
    def average_group(self, group):
        # median position
        positions = np.array([
            [
                i['pose'].pose.position.x,
                i['pose'].pose.position.y,
                i['pose'].pose.position.z
            ]
            for i in group
        ])
        median_pos = np.median(positions, axis=0)

        # median size
        sizes = np.array([i['size'] for i in group])
        median_size = np.median(sizes, axis=0)

        # Start with first item as base
        med = deepcopy(group[0])

        # Update pose
        med['pose'].pose.position.x = float(median_pos[0])
        med['pose'].pose.position.y = float(median_pos[1])
        med['pose'].pose.position.z = float(median_pos[2])

        # Update size
        med['size'] = [float(median_size[0]), float(median_size[1]),
                       float(median_size[2])]

        if 'angle_rad' in group[0]:
            angles = np.array([g['angle_rad'] for g in group], dtype=float)
            med['angle_rad'] = float(np.median(angles))

        if self.debug:
            self.node.get_logger().info("Final detections after grouping & typing:")
            for i, obj in enumerate(self.final_detections):
                self.log_item(f"FINAL[{i}]", obj)


        # act_id remains None (assigned later)
        return med

    def match_targets(self):
        for target in self.final_detections:
            if target['type'] == 'target' and not target['matched']:
                candidates = [obj for obj in self.final_detections
                              if obj['yolo_id'] == target['yolo_id']
                              and obj['type'] == 'object'
                              and not obj['matched']]

                if len(candidates) == 0:
                    target['act_id'] = -1
                    continue

                costs = [self.cost_fun(obj, target) for obj in candidates]
                best_obj = candidates[int(np.argmin(costs))]
                target['act_id'] = best_obj['act_id']
                target['matched'] = True
                best_obj['matched'] = True

    def cost_fun(self, obj, target):
        return np.linalg.norm(np.array(obj['size']) -
                              np.array(target['size']))
    
    def group_scan_items(self, scan_items,
                        pos_thresh=0.03,
                        size_thresh=0.02,
                        sort_by_depth=True,
                        min_obs = 40):
        """
        Robust grouping of scan_items into clusters.
        - pos_thresh: Euclidean distance threshold (meters)
        - size_thresh: absolute L2 norm threshold on size vector (meters)
        Returns: list of groups (each group is list of items)
        """
        if not scan_items:
            return []

        # Optional: sort items so stable / near detections cluster first
        if sort_by_depth:
            # sort by z coordinate (near -> far) to make near, confident detections anchor clusters
            scan_items = sorted(scan_items, key=lambda it: it['pose'].pose.position.z)

        groups = []

        for item in scan_items:
            placed = False

            # ensure item has valid numeric size (tuple/list of 3)
            try:
                item_size = np.array(item['size'], dtype=float)
            except Exception:
                # fallback: treat missing size as big so it won't cluster
                item_size = np.array([1e3, 1e3, 1e3], dtype=float)

            item_pos = np.array([
                item['pose'].pose.position.x,
                item['pose'].pose.position.y,
                item['pose'].pose.position.z
            ], dtype=float)

            for g in groups:
                # quick type/class check first
                if item['yolo_id'] != g['class']:
                    continue
                if item['type'] != g['type']:
                    continue

                # compute group's median centroid & size 
                g_pos = g['median_pos']
                g_size = g['median_size']

                # distance checks
                pos_dist = np.linalg.norm(item_pos - g_pos)
                size_dist = np.linalg.norm(item_size - g_size)

                if pos_dist <= pos_thresh and size_dist <= size_thresh:
                    # place into this group and update medians incrementally
                    g['members'].append(item)

                    # recompute medians (using numpy median on stacked arrays)
                    positions = np.array([[m['pose'].pose.position.x,
                                        m['pose'].pose.position.y,
                                        m['pose'].pose.position.z]
                                        for m in g['members']], dtype=float)
                    sizes = np.array([np.array(m['size'], dtype=float) for m in g['members']], dtype=float)

                    g['median_pos'] = np.median(positions, axis=0)
                    g['median_size'] = np.median(sizes, axis=0)

                    placed = True
                    break

            if not placed:
                # create new group with cached medians
                groups.append({
                    'class': item['yolo_id'],
                    'type': item['type'],
                    'members': [item],
                    'median_pos': item_pos,
                    'median_size': item_size,
                    'matched': False
                })

        # convert groups to nested list
        gr = [g['members'] for g in groups if len(g['members']) >= min_obs]
        return gr
    
    def camera_to_robot_pose(self, pose_cam: PoseStamped):
        """
        Convert a PoseStamped from camera_link to base,
        using the stored calibration transform.
        """
        if self.static_cam_to_robot is None:
            return None

        pose_in = deepcopy(pose_cam)
        pose_in.header.frame_id = self.camera_frame  # 'camera'

        # do_transform_pose expects a Pose (not PoseStamped)
        pose_out = do_transform_pose(pose_in.pose, self.static_cam_to_robot)

        out = PoseStamped()
        out.header = pose_in.header
        out.header.frame_id = self.robot_frame       # 'base'
        out.pose = pose_out
        out.pose.position.z = 0.05/2

        # zero out roll and pitch
        q = out.pose.orientation
        quat = [q.x, q.y, q.z, q.w]
        _, _, yaw = euler_from_quaternion(quat)
        qx, qy, qz, qw = quaternion_from_euler(0.0, 0.0, yaw)
        out.pose.orientation = Quaternion(x=qx, y=qy, z=qz, w=qw)
        return out


    def calibrate_camera_to_robot(self) -> bool:
        """
        Do calibration ONE TIME:
        - read the latest TF: base <- camera_link
        - store it in self.static_cam_to_robot
        """
        self.node.get_logger().info("[calib] waiting for TF base to camera_link")

        # wait up to 5 seconds for a valid transform
        timeout_sec = 20.0
        start = time.time()

        while time.time() - start < timeout_sec:
            try:
                tf_msg = self.tf_buffer.lookup_transform(
                    self.robot_frame,      # target: base
                    self.camera_frame,     # source: camera_link
                    rclpy.time.Time(),     # time = 0 -> latest
                    timeout=Duration(seconds=0.5)
                )


                # success: store and return
                self.static_cam_to_robot = tf_msg

                self.node.get_logger().info(
                    "calib success")
                ### for printing the transform

                tx = tf_msg.transform.translation.x
                ty = tf_msg.transform.translation.y
                tz = tf_msg.transform.translation.z

                q = [
                tf_msg.transform.rotation.x,
                tf_msg.transform.rotation.y,
                tf_msg.transform.rotation.z,
                tf_msg.transform.rotation.w,
                ]
                T = quaternion_matrix(q)
                R = T[0:3, 0:3]
                self.node.get_logger().info(
                "Static transform (base to camera_link):\n"
                f"  t = ({tx:.4f}, {ty:.4f}, {tz:.4f})\n"
                f"  R =\n"
                f"    [{R[0,0]: .4f}  {R[0,1]: .4f}  {R[0,2]: .4f}]\n"
                f"    [{R[1,0]: .4f}  {R[1,1]: .4f}  {R[1,2]: .4f}]\n"
                f"    [{R[2,0]: .4f}  {R[2,1]: .4f}  {R[2,2]: .4f}]"
                )
                return True

            except TransformException as ex:
                # just try again until timeout
                self.node.get_logger().warn(f"calib TF not ready yet: {ex}")
                time.sleep(0.1)

        # if we exit the loop, we failed
        self.node.get_logger().error("[calib] FAILED: no valid TF base <- camera_link within timeout")
        return False
    

    def log_item(self, prefix: str, item: dict):
        """Log a single detection"""
        pos = item['pose'].pose.position
        ori = item['pose'].pose.orientation
        size = item['size']
        angle_rad = item.get('angle_rad', 0.0)
        angle_deg = math.degrees(angle_rad)

        self.node.get_logger().info(
            f"{prefix} yolo_id={item['yolo_id']}, "
            f"type={item['type']}, act_id={item['act_id']}, "
            f"pos=({pos.x:.3f}, {pos.y:.3f}, {pos.z:.3f}) "
            f"ori=({ori.x:.3f}, {ori.y:.3f}, {ori.z:.3f} {ori.w:.3f}), "
            f"size=(w={size[0]:.3f}, h={size[1]:.3f}, z_height={size[2]:.3f}), "
            f"angle={angle_rad:.3f} rad ({angle_deg:.1f} deg)"
        )

    def minimize_angle(self, item: dict):
        """
        Update angle to be as close to 0 as possible.

        Shape IDs:
        0: triangle
        1: rectangle
        2: square
        3: circle
        """
        shape = item['yolo_id']

        # w, h = item['size'][0], item['size'][1]
        # item['size'][0] = h
        # item['size'][1] = w
        # item['angle_rad'] += math.pi/2
        
        if shape == 'circle':
            item['angle_rad'] = 0.0
        elif shape == 'square':
            item['angle_rad'] = self.wrap_angle(item['angle_rad'], math.pi/2)
        elif shape == 'rectangle':
            item['angle_rad'] = self.wrap_angle(
                item['angle_rad'], math.pi)
        elif shape == 'triangle':
            item['angle_rad'] = self.wrap_angle(
                item['angle_rad'], 2.0*math.pi/3)

        x, y, z, w = quaternion_from_euler(0.0, 0.0, item['angle_rad'])
        item['pose'].pose.orientation = Quaternion(x=x, y=y, z=z, w=w)
        
        # item['pose'].pose.orientation = Quaternion(
        #     x=0.0,
        #     y=0.0,
        #     z=math.sin(item['angle_rad']/2),
        #     w=math.cos(item['angle_rad']/2)
        # )
            
    def wrap_angle(self, angle_rad: float, wrap_range: float) -> float:
        """Wrap angle to [-wrap_range/2, wrap_range/2]."""
        wrapped = (angle_rad + wrap_range/2) % wrap_range - wrap_range/2
        return wrapped
