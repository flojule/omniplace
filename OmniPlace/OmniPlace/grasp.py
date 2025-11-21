"""Integration Script"""
import rclpy
from rclpy.node import Node
from OmniPlace.Yolo_s import YoloDetector, YOLO_STATE
from OmniPlace.planning_scene import PlanningScene
from OmniPlace.Interface import MotionPlanningInterface
import numpy as np
from copy import deepcopy
from std_srvs.srv import Trigger
from omni_place_interfaces.srv import PickObject
class GraspObject(Node):

    def __init__(self):
        super().__init__('yolo_detector')
        self.objects = []
        self.targets = []

        self.yolo = YoloDetector()

        self.mpi = MotionPlanningInterface(self)

        self.planning_scene = PlanningScene(self)

        self.init_scan_srv = self.create_service(Trigger, 'init_scan', self.init_scan_cb)
        self.pick_srv = self.create_service(PickObject, 'pick', self.pick_cb)
    
    def init_scan_cb(self, request, response):
        self.get_logger().info("Starting scan...")
        
        # Clear lists
        self.objects = []
        self.targets = []
        self.yolo.clear_buffer()

        # Run YOLO scan
        self.yolo.start_scan()
        while self.yolo.yolo_state != YOLO_STATE.SCAN_COMPLETE:
            rclpy.spin_once(self, timeout_sec=0.01)
        # Process detections
        update = self.update_objects()
        if not update:
            response.success = True
            response.message = 'Object detection failed, run init_scan again'
            return response

        self.populate_planning_scene()

        # Print detected object list
        for obj in self.objects:
            name = f"{obj['yolo_id']}_{obj['act_id']}"
            self.get_logger().info(f"Detected: {name} at {obj['pose'].pose.position}")

        response.success = True
        response.message = 'Object detection complete.'
        return response
    
    async def pick_cb(self, request, response):
        desired_name = request.object_name
        self.get_logger().info(f"Requested pick: {desired_name}")

        # Fresh scan before every pick
        self.init_scan_cb(Trigger.Request(), Trigger.Response())

        # Lookup object in list of objects
        matched = None
        for obj in self.objects:
            name = f"{obj['yolo_id']}_{obj['act_id']}"
            if name == desired_name:
                matched = obj
                break

        if matched is None:
            response.success = False
            response.message = f"Object {desired_name} not found."
            return response

        # Find target corresponding to object
        target = self.find_target(matched)

        # Execute pick and place
        success = await self.execute_task(matched, target)

        response.success = success
        response.message = f"Pick of {desired_name} complete."
        return response
    
    def update_objects(self):
        
        scan_items = []
        self.objects = []
        self.targets = []
        # get all items from scan into a single list
        for scan_frame in self.yolo.buffer:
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
            if final_est['height'] >= 0.02:
                self.objects.append(final_est)
            else:
                self.targets.append(final_est)
        # assign object ids
        self.assign_act_ids()
        # match targets
        self.match_targets()
        # clear buffer for next scan
        self.yolo.clear_buffer()

        return True
        
    def populate_planning_scene(self):
        for obj in self.objects:
            self.planning_scene.add_box(f"object_{obj['yolo_id']}_{obj['act_id']}",
                                        obj['pose'].pose,
                                        [obj['size'][0], obj['size'][1], obj['height']])
        for tgt in self.targets:
            self.planning_scene.add_box(f"target_{tgt['yolo_id']}_{tgt['act_id']}",
                                        tgt['pose'],
                                        [tgt['size'][0], tgt['size'][1], 0.01])

    def assign_act_ids(self):
        """
        Assigns incremental act_id values for each object type.
        Example:
            circles get IDs 0,1,2,...
            squares get IDs 0,1,...
        Mutates the objects list.
        """
        # Track counters for each shape
        counters = {}  # { 'circle': 0, 'square': 0, ... }
        
        for obj in self.objects:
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

        # Position
        p1 = np.array([item1.pose.position.x, item1.pose.position.y, item1.pose.position.z])
        p2 = np.array([item2.pose.position.x, item2.pose.position.y, item2.pose.position.z])
        if np.linalg.norm(p1 - p2) > pos_thresh:
            return False

        # Bounding Boxes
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

        # median height
        heights = np.array([i['height'] for i in group])
        median_height = float(np.median(heights))

        # Start with first item as base
        med = deepcopy(group[0])

        # Update pose
        med['pose'].pose.position.x = float(median_pos[0])
        med['pose'].pose.position.y = float(median_pos[1])
        med['pose'].pose.position.z = float(median_pos[2])

        # Update size
        med['size'] = (float(median_size[0]), float(median_size[1]))

        # Update height
        med['height'] = median_height

        # act_id remains None (assigned later)
        return med
    
    def match_targets(self):
        for target in self.targets:
            candidates = [obj for obj in self.objects
                          if obj['yolo_id'] == target['yolo_id']]

            if len(candidates) == 0:
                target['act_id'] = -1
                continue

            costs = [self.cost_fun(obj, target) for obj in candidates]
            best_obj = candidates[int(np.argmin(costs))]
            target['act_id'] = best_obj['act_id']


    def cost_fun(self, obj, target):
        return np.linalg.norm(np.array(obj['size']) -
                              np.array(target['size']))
    
    def find_target(self, obj):
        for tgt in self.targets:
            if (obj['act_id'] == tgt['act_id']
                and obj['yolo_id'] == tgt['yolo_id']):
                return tgt

    async def execute_task(self, obj, target):
        home_config = {'fer_joint1': 0.0,
                       'fer_joint2': -0.785,
                       'fer_joint3': 0.0,
                       'fer_joint4': -2.356,
                       'fer_joint5': 0.0,
                       'fer_joint6': 1.571,
                       'fer_joint7': 0.785}

        object_pose = obj['pose'].pose
        object_pose.position.z = object_pose.position.z + obj['height']/2 + 0.2
        grasp_object_pose = object_pose
        grasp_object_pose.position.z = object_pose.position.z
        target_pose = target['pose'].pose
        # move robot directly over object
        await self.mpi.plan_path_pose(object_pose, execute=True)
        
        await self.mpi.open_gripper()
        await self.mpi.robot_state.end_effector_pose()
        await self.mpi.plan_cartesian_path(grasp_object_pose, execute=True)
        self.mpi.scene.attach_object(f"object_{obj['yolo_id']}_{obj['act_id']}")
        await self.mpi.close_gripper()

        self.get_logger().info('moving to target pose')
        await self.mpi.plan_path_pose(target_pose, execute=True)
        await self.mpi.open_gripper()

        self.get_logger().info('detaching object')
        self.mpi.scene.detach_object(f"object_{obj['yolo_id']}_{obj['act_id']}")
        self.get_logger().info('object detached')

        self.get_logger().info('moving to home pose')
        await self.mpi.plan_path_joint(home_config, execute=True)
        
        return True
