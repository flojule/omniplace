"""Integration Script"""

from rclpy.node import Node
from OmniPlace.Yolo_s import YoloDetector, YOLO_STATE
from enum import Enum, auto
from OmniPlace.planning_scene import PlanningScene
from OmniPlace.Interface import MotionPlanningInterface
from geometry_msgs.msg import Pose
import numpy as np

class TASK_STATE(Enum):
    IDLE = auto()
    SCAN = auto()
    WAIT_FOR_USER = auto()
    EXECUTE = auto()
    RESCAN = auto()
    DONE = auto()

class GraspObject(Node):

    def __init__(self):
        super().__init__('yolo_detector')
        self.create_timer(1/00, self.timer_callback)
        self.task_state = TASK_STATE.IDLE
        self.objects = []
        self.targets = []

        self.yolo = YoloDetector()

        self.mpi = MotionPlanningInterface(self)

        self.planning_scene = PlanningScene(self)

    async def timer_callback(self):
        
        if self.task_state == TASK_STATE.IDLE:
            self.get_logger().info('waiting for user input')
        
        if self.task_state == TASK_STATE.SCAN:
            self.yolo.start_scan()
        
        if self.yolo.yolo_state == YOLO_STATE.SCAN_COMPLETE:
            self.task_state = TASK_STATE.EXECUTE
        
        # now we have to do one pick and place
        if self.task_state == TASK_STATE.EXECUTE:
            self.get_logger().info('executing pick and place for object')
            self.update_objects()
            self.populate_planning_scene()
            id = 0  # service call will set this id or pull from top of the list
            obj = self.objects[id]
            target = self.find_target(obj)
            await self.execute_task(obj, target)
            
    def update_objects(self):
        
        scan_items = []
        # get all items from scan into a single list
        for scan_frame in self.yolo.buffer:
            scan_items.extend(scan_frame)
        
        if scan_items == []:
            self.yolo.clear_buffer()
            self.task_state = TASK_STATE.SCAN
            return
        
        # sort items into groups based on similarity
        scan_groups = []

        for item in scan_items:
            found_group = False
            for group in scan_groups:
                if self.in_group(item,group[0]):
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
        poses = np.array([i['pose'] for i in group])
        positions = np.array([[i.pose.position.x, i.pose.position.y, i.pose.position.z] for i in poses])
        median_pos = np.median(positions, axis=0)

        # median size
        sizes = np.array([i['size'] for i in group])
        median_size = np.median(sizes, axis=0)

        # median height
        heights = np.array([i['height'] for i in group])
        median_height = float(np.median(heights))

        # Start with first item as base
        med = group[0].copy()

        # Update pose
        med['pose'] = group[0]['pose']  # copy PoseStamped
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
            # compute cost between this target and all objects of same type
            costs = [self.cost_fun(obj, target)
                     for obj in self.objects
                     if (obj['yolo_id'] == target['yolo_id'] and
                         self.cost_fun(obj, target) <= 0.1)]
            
            if costs is None:
                target['act_id'] = -1
                continue
            # match id based on the lowest cost
            obj = self.objects[np.argmin(costs)]
            target['act_id'] = obj['act_id']

    def cost_fun(self, obj, target):
        return np.linalg.norm(np.array(obj['size']) -
                              np.array(target['size']))
    
    def find_target(self, obj):
        for tgt in self.targets:
            if (obj['act_id'] == tgt['act_id']
                and obj['yolo_id'] == tgt['act_id']):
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
