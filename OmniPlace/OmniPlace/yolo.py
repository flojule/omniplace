import math
import numpy as np
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from ultralytics import YOLO
from enum import Enum, auto
from OmniPlace.actual_pose import actual_pose
from copy import deepcopy

class YOLO_STATE(Enum):
    SCAN = auto()
    IDLE = auto()
    SCAN_COMPLETE = auto()

class YoloDetector(Node):

    def __init__(self):
        super().__init__('yolo_detector')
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

        self.sub = self.create_subscription(Image, 
                                            '/camera/camera/color/image_raw',
                                            self.callback, 10)

        self.camera_info_sub = self.create_subscription(CameraInfo, 
                                                        '/camera/camera/color/camera_info',
                                                        self.camera_info_cb, 10)
        self.depth_sub = self.create_subscription(
            Image, '/camera/camera/aligned_depth_to_color/image_raw',
            self.depth_cb, 10
        )
        self.camera_info = None
        self.buffer = []
        self.final_detections = []
        # Publishers
        self.pub_overlay = self.create_publisher(
            Image, 'yolo/overlay', 10)
        self.depth_frame = None
        
        self.yolo_state = YOLO_STATE.IDLE
    
    def camera_info_cb(self, msg):
        self.camera_info = msg

    def depth_cb(self, msg):
        self.depth_frame = self.bridge.imgmsg_to_cv2(
            msg, desired_encoding='passthrough'
        )

    def callback(self, msg):
        if self.yolo_state != YOLO_STATE.SCAN:
            return
        if self.num_frames >= 30:
            self.num_frames = 0
            self.update_objects()
            self.yolo_state = YOLO_STATE.SCAN_COMPLETE
            return
        
        img = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        results = self.model(img)
        overlay = img.copy()

        if results is None or len(results) == 0:
            self.pub_overlay.publish(self.bridge.cv2_to_imgmsg(overlay, "bgr8"))
            self.get_logger().info("No detections")
            return

        obb_list = results[0].obb

        if obb_list is None or len(obb_list) == 0:
            self.pub_overlay.publish(self.bridge.cv2_to_imgmsg(overlay, "bgr8"))
            self.get_logger().info("No detections")
            return
        
        if self.depth_frame is None or self.camera_info is None:
            return
        # reset detected objects and targets every frame update
        detection = []
        for i, obb in enumerate(obb_list):
            conf = float(obb.conf[0])

            if conf < 0.8:
                continue

            xc, yc, w, h, theta_rad = obb.xywhr[0].tolist()
            self.get_logger().info(f"OBB raw data: {obb}")
            theta_deg = math.degrees(theta_rad)

            obj_depth_m, obj_height_m = self.get_depth(self.depth_frame, xc, yc, w, h)
            self.get_logger().info(f"{obj_depth_m} {obj_height_m}")

            self.get_logger().info(f"Bounding Box {i}: center= ({xc},{yc}), w={w}, h={h}, angle={theta_deg:.1f}°")
            cls_id = int(obb.cls[0])
            class_name = self.model.names[cls_id]

            # get camera data
            fx = self.camera_info.k[0]
            fy = self.camera_info.k[4]
            cx = self.camera_info.k[2]
            cy = self.camera_info.k[5]

            # get object pose in camera frame
            aPose = actual_pose(xc, yc, theta_rad, obj_depth_m,
                                obj_height_m, cx, cy, fx, fy, 'camera_tf')

            #TODO: intergate with camera calibration to convert camera coords to world coords

            # convert width and height to meters from pixels
            rw = w * obj_depth_m/fx
            rh = h * obj_depth_m/fy

            # construct dictionary entry for item
            item = {
                'yolo_id': class_name,
                'size': None,
                'type': None,
                'pose': aPose,
                'act_id': None
            }
            # figure out if detection is object or target
            if self.has_depth(self.depth_frame, xc, yc, w, h):
                item['type'] = 'object'
                item['size'] = (rw, rh, obj_height_m)
            else:
                item['type'] = 'target'
                item['size'] = (rw, rh, 0.001)
           
            detection.append(item)
            
        # Publish results
        self.pub_overlay.publish(self.bridge.cv2_to_imgmsg(overlay, 'bgr8'))
        # append detections to buffer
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
        return obj_depth/1000.0, obj_height/1000.0

    def has_depth(self, depth_matrix, x, y, w, h):
        _, height = self.get_depth(depth_matrix, x, y, w, h)
        if height >= 0.02:
            return True
        return False
    
    def clear_buffer(self):
        self.buffer = []

    def get_detections(self):
        if self.yolo_state == YOLO_STATE.SCAN_COMPLETE:
            return self.final_detections
        else:
            return []
    
    def start_scan(self):
        self.num_frames = 0
        self.clear_buffer()
        self.yolo_state = YOLO_STATE.SCAN
    
    def update_objects(self):
        scan_items = []
        self.final_detections = []
        # get all items from scan into a single list
        for scan_frame in self.buffer:
            scan_items.extend(scan_frame)
        
        if scan_items == []:
            return False
        
        # sort items into groups based on similarity
        scan_groups = []

        for item in scan_items:
            found_group = False
            for group in scan_groups:
                if self.in_group(item, group[0]):
                    group.append(item)
                    found_group = True
        
            if not found_group:
                scan_groups.append([item])
        
        # compute average pose in each group

        for group in scan_groups:
            final_est = self.average_group(group)
            self.final_detections.append(final_est)
        # assign object ids
        self.assign_act_ids()
        # match targets
        self.match_targets()

        return True
    '''
    def populate_planning_scene(self):
        for obj in self.objects:
            self.planning_scene.add_box(f"object_{obj['yolo_id']}_{obj['act_id']}",
                                        obj['pose'].pose,
                                        [obj['size'][0], obj['size'][1], obj['height']])
        for tgt in self.targets:
            self.planning_scene.add_box(f"target_{tgt['yolo_id']}_{tgt['act_id']}",
                                        tgt['pose'],
                                        [tgt['size'][0], tgt['size'][1], 0.01])
    '''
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
                 pos_thresh=0.03, 
                 size_thresh=0.05):
        # Must be same class
        if item1['yolo_id'] != item2['yolo_id']:
            return False
        # Must be same type (object or target)
        if item1['type'] != item2['type']:
            return False

        # Must share similar position
        p1 = np.array([item1.pose.position.x, item1.pose.position.y, item1.pose.position.z])
        p2 = np.array([item2.pose.position.x, item2.pose.position.y, item2.pose.position.z])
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
        med['size'] = (float(median_size[0]), float(median_size[1]),
                       float(median_size[2]))

        # act_id remains None (assigned later)
        return med

    def match_targets(self):
        for target in self.final_detections:
            if target['type'] == 'target':
                candidates = [obj for obj in self.final_detections
                              if obj['yolo_id'] == target['yolo_id']
                              and obj['type'] == 'object']

                if len(candidates) == 0:
                    target['act_id'] = -1
                    continue

                costs = [self.cost_fun(obj, target) for obj in candidates]
                best_obj = candidates[int(np.argmin(costs))]
                target['act_id'] = best_obj['act_id']

    def cost_fun(self, obj, target):
        return np.linalg.norm(np.array(obj['size']) -
                              np.array(target['size']))
    



