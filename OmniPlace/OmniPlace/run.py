"""Integration Script"""
import rclpy
from rclpy.node import Node
from std_srvs.srv import Trigger

from OmniPlace.yolo import YOLO_STATE, YoloDetector
from OmniPlace.Interface import MotionPlanningInterface
from OmniPlace.planning_scene import PlanningScene
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.action import ActionClient
from moveit_msgs.action import MoveGroup
from copy import deepcopy


class GraspObject(Node):

    def __init__(self):
        super().__init__('grasp_object')
        self.objects = []
        self.targets = []

        self.srv_group = MutuallyExclusiveCallbackGroup()
        self.yolo_group = MutuallyExclusiveCallbackGroup()

        self.yolo = YoloDetector(self, callback_group=self.yolo_group)

        client = ActionClient(self, MoveGroup, '/move_action')

        while not client.wait_for_server(timeout_sec=1.0):
            self.get_logger().warn("move_action not ready... retrying...")

        self.get_logger().info("move_action READY. Now creating MPI...")
        self.mpi = MotionPlanningInterface(self)

        self.planning_scene = PlanningScene(self)
        self.init_callibration = self.create_service(Trigger, 'init_calibration', self.init_calibration_cb, callback_group=self.srv_group)
        self.init_scan_srv = self.create_service(Trigger, 'init', self.init_cb, callback_group=self.srv_group)
        self.pick_srv = self.create_service(Trigger, 'pick', self.pick_cb, callback_group=self.srv_group)



    def init_calibration_cb(self, request, response):
        self.get_logger().info('Starting one-time camera calibration...')
        success = self.yolo.calibrate_camera_to_robot()

        if success:
            response.success = True
            response.message = 'Calibration OK (camera -> robot).'
        else:
            response.success = False
            response.message = 'Calibration FAILED. Check TF / CameraCalibration node.'

        return response

    
    def init_cb(self, request, response):
        self.get_logger().info('Initialization ...')
        
        # Clear lists
        self.objects = []
        self.targets = []
        self.yolo.clear_buffer()

        # Run YOLO scan
        self.get_logger().info("about to start scan")
        self.yolo.start_scan()
        self.get_logger().info("starting scan")
        while self.yolo.yolo_state != YOLO_STATE.SCAN_COMPLETE:
            rclpy.spin_once(self, timeout_sec=0.01)
        
        detections = self.yolo.get_detections()
        if len(detections) == 0:
            response.success = True
            response.message = 'Initialization failed, please try again.'
            return response

        # get objects and targets from yolo scan
        self.objects = [item for item in detections if item['type'] == 'object']
        self.targets = [item for item in detections if item['type'] != 'object']
    
        # Print detected object list
        for obj in self.objects:
            name = f"{obj['yolo_id']}_{obj['act_id']}"
            self.get_logger().info(f"Detected: {name} at {obj['pose'].pose.position}")
        response.success = True
        response.message = 'Object detection complete.'
        return response
    
    async def pick_cb(self, request, response):
        # Fresh scan before every pick
        self.init_cb(Trigger.Request(), Trigger.Response())

        # # Lookup object in list of objects
        # matched = self.objects[0]
        # # Find target corresponding to object
        # target = self.find_target(matched)

        matched = None
        target = None

        for obj in self.objects:
            tgt = self.find_target(obj)
            if tgt is not None:
                matched = obj
                target = tgt
                break

        if matched is None:
            self.get_logger().error("No objects match any targets!")
            response.success = False
            response.message = "No matching target found"
            return response


        # Execute pick and place
        success = await self.execute_task(matched, target)

        response.success = success
        response.message = 'Pick and place done'
        # pop the first target
        self.objects.pop(0)
        self.targets.pop(0)
        return response

    def find_target(self, obj):
        for tgt in self.targets:
            if (tgt['type'] == 'target'
                    and obj['act_id'] == tgt['act_id']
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
        
        object_pose = obj['pose'].pose
        grasp_object_pose = deepcopy(object_pose)  
        object_pose.position.z = object_pose.position.z + obj['size'][2]/2 + 0.2

        target_pose = target['pose'].pose
        # move robot directly over object
        await self.mpi.plan_path_pose(object_pose, execute=True)
        
        await self.mpi.open_gripper()
        await self.mpi.robot_state.end_effector_pose()
        await self.mpi.plan_cartesian_path(grasp_object_pose, execute=True)
        
        #self.mpi.scene.attach_object(f"object_{obj['yolo_id']}_{obj['act_id']}")
        await self.mpi.close_gripper()

        await self.mpi.robot_state.end_effector_pose()
        await self.mpi.plan_path_joint(home_config, execute=True)

        self.get_logger().info('moving to target pose')
        await self.mpi.plan_cartesian_path(target_pose, execute=True)
        await self.mpi.open_gripper()

        self.get_logger().info('detaching object')
        #self.mpi.scene.detach_object(f"object_{obj['yolo_id']}_{obj['act_id']}")
        self.get_logger().info('object detached')

        self.get_logger().info('moving to home pose')
        await self.mpi.plan_path_joint(home_config, execute=True)
        
        return True


def main(args=None):
    rclpy.init(args=args)
    node = GraspObject()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

