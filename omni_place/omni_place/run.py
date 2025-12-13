"""Node to perform YOLO-based pick and place operations."""

import copy

from geometry_msgs.msg import Pose, Quaternion

from moveit_msgs.action import MoveGroup
from moveit_msgs.srv import GetPlanningScene

import numpy as np

from omni_place.Interface import MotionPlanningInterface
from omni_place.planning_scene import PlanningScene
from omni_place.robot_state import RobotState as frRobotState
from omni_place.yolo import YOLO_STATE, YoloDetector

import rclpy
from rclpy.action import ActionClient
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.node import Node

from std_srvs.srv import Trigger

from tf_transformations import euler_from_quaternion, quaternion_from_euler


class GraspObject(Node):
    """
    Node to perform multi-object pick-and-place.

    Services
    --------
    Awesome_calibration : std_srvs/srv/Trigger
        Perform one-time camera-to-robot calibration.

    Awesome_scan : std_srvs/srv/Trigger
        Run YOLO scan and populate detected objects/targets.

    Awesome_pick : std_srvs/srv/Trigger
        Execute full pick-and-place cycles for all detected objects.

    """

    def __init__(self):
        """Initialize the GraspObject node, interfaces, and planning scene."""
        super().__init__('grasp_object')
        self.objects = []
        self.targets = []
        self.detections = []

        self.srv_group = MutuallyExclusiveCallbackGroup()
        self.yolo_group = MutuallyExclusiveCallbackGroup()

        self.yolo = YoloDetector(self, callback_group=self.yolo_group)

        client = ActionClient(self, MoveGroup, '/move_action')

        while not client.wait_for_server(timeout_sec=1.0):
            self.get_logger().warn('move_action not ready... retrying...')

        self.get_logger().info('move_action READY. Now creating MPI...')
        self.mpi = MotionPlanningInterface(self)
        self.fr_robot_state = frRobotState(self)

        self.planning_scene = PlanningScene(self)
        self.init_callibration = self.create_service(
            Trigger,
            'Awesome_calibration',
            self.init_calibration_cb,
            callback_group=self.srv_group,
        )
        self.init_scan_srv = self.create_service(
            Trigger, 'Awesome_scan', self.yolo_cb,
            callback_group=self.srv_group
        )
        self.pick_srv = self.create_service(
            Trigger, 'Awesome_pick', self.pick_cb,
            callback_group=self.srv_group
        )

        self.declare_parameter('scene_file', '')
        self.scene_path = (
            self.get_parameter('scene_file')
            .get_parameter_value().string_value
        )
        self.declare_parameter('home_file', '')
        self.home_path = (
            self.get_parameter('home_file').get_parameter_value().string_value
        )
        self.get_logger().info(f'Using scene file: {self.scene_path}')

        self.get_scene = self.create_client(GetPlanningScene,
                                            'get_planning_scene')
        while not self.get_scene.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('Waiting for planning scene service...')

        self.get_logger().info('Loading planning scene from YAML...')
        self.mpi.scene.load_planning_scene(self.scene_path)

    def init_calibration_cb(self, request, response):
        """Service callback to do camera-to-robot calibration."""
        self.get_logger().info('Starting one-time camera calibration...')
        success = self.yolo.calibrate_camera_to_robot()

        if success:
            response.success = True
            response.message = 'Calibration OK (camera -> robot).'
        else:
            response.success = False
            response.message = 'Calibration FAILED. Check CameraCalibration.'

        return response

    async def open_gripper(self):
        """Open the Franka gripper."""
        result = await self.mpi.set_gripper_franka(
            width=0.075, speed=0.05, adaptive_stop=False
        )
        return result

    async def close_gripper(self):
        """Close the Franka gripper."""
        result = await self.mpi.set_gripper_franka(
            width=0.001, speed=0.05, adaptive_stop=True
        )
        return result

    async def scan_and_update(self):
        """Reset detection buffers and repopulates objects and targets."""
        self.get_logger().info('Re-scanning scene...')

        # return to home so the camera has full visibility
        await self.mpi.plan_path_named_pose(None, self.home_path, 'home1',
                                            execute=True)

        # run YOLO scan exactly as before
        self.objects = []
        self.targets = []
        self.detections = []
        self.yolo.clear_buffer()
        self.get_logger().info('about to start scan')
        self.yolo.start_scan()
        self.get_logger().info('starting scan')
        while self.yolo.yolo_state != YOLO_STATE.SCAN_COMPLETE:
            rclpy.spin_once(self, timeout_sec=0.01)

        detections = self.yolo.get_detections()

        self.objects = [d for d in detections if d['type'] == 'object']
        self.targets = [d for d in detections if d['type'] != 'object']

        self.get_logger().info
        (f'Updated objects = {len(self.objects)}, targets = {len(self.targets)
                                                             }')

    def yolo_cb(self, request, response):
        """Service callback to run YOLO scan and list found objects/targets."""
        self.get_logger().info('Initialization ...')

        # Clear lists
        self.objects = []
        self.targets = []
        self.detections = []
        self.yolo.clear_buffer()

        # Run YOLO scan
        self.get_logger().info('about to start scan')
        self.yolo.start_scan()
        self.get_logger().info('starting scan')
        while self.yolo.yolo_state != YOLO_STATE.SCAN_COMPLETE:
            rclpy.spin_once(self, timeout_sec=0.01)

        detections = self.yolo.get_detections()
        if len(detections) == 0:
            response.success = True
            response.message = 'Initialization failed, please try again.'
            return response

        # get objects and targets from yolo scan
        self.objects = [
            item for item in detections if item['type'] == 'object']
        self.targets = [
            item for item in detections if item['type'] != 'object']

        # Print detected object list
        for obj in self.objects:
            name = f"{obj['yolo_id']}_{obj['act_id']}"
            self.get_logger().info(
                f"Detected: {name} at {obj['pose'].pose.position}")

        # update planning scene
        response.success = True
        response.message = 'Object detection complete.'
        return response

    async def pick_cb(self, request, response):
        """Service callback to run pick-and-place for all detected location."""
        # move robot to home
        await self.mpi.plan_path_named_pose(None, self.home_path, 'home1',
                                            execute=True)
        self.mpi.scene.refresh_scene()
        # calibrate robot
        self.init_calibration_cb(Trigger.Request(), Trigger.Response())
        # move to scan position
        self.get_logger().info('moving to scan position')
        await self.mpi.plan_path_named_pose(None, self.home_path, 'home1',
                                            execute=True)
        await self.scan_and_update()
        self.get_logger().info('Opening gripper')
        await self.open_gripper()

        if not self.objects or not self.targets:
            self.get_logger().error('No detections found!')
            response.success = False
            response.message = 'No objects/targets detected'
            return response

        success_count = 0
        while self.objects:
            obj = self.objects[0]   # always pick first object
            tgt = self.find_target(obj)
            if tgt is None:
                self.get_logger().warn(f"No target found for {obj['yolo_id']}")
                self.objects.pop(0)
                continue

            self.get_logger().info(
                f"Picking {obj['yolo_id']} → placing to target")
            ok = await self.execute_task(obj, tgt)

            if ok:
                success_count += 1
            else:
                self.get_logger().warn(f"Failed to pick {obj['yolo_id']}")

            # Refresh scene after each attempt (success OR failure)
            await self.scan_and_update()

        await self.mpi.plan_path_named_pose(None, self.home_path, 'home1',
                                            execute=True)
        response.success = success_count > 0
        response.message = f'Completed {success_count} pick-and-place cycles'
        self.get_logger().info(f'{response.message}')
        return response

    def find_target(self, obj):
        """Return the first matching target detection for the given object."""
        for tgt in self.targets:
            if (
                tgt['type'] == 'target'
                and obj['act_id'] == tgt['act_id']
                and obj['yolo_id'] == tgt['yolo_id']
            ):
                return tgt

    async def execute_task(self, obj, target):
        """Execute a single pick-and-place for one object–target pair."""
        try:
            # extract initial object and target poses
            # these are initial object poses (will move when obj is grasped)

            obj_pose = obj['pose'].pose
            obj_top_z = obj_pose.position.z + obj['size'][2] / 2
            # target poses are fixed (robot doesn't move them)
            target_pose = target['pose'].pose
            target_top_z = target_pose.position.z + target['size'][2] / 2
            name = f"{obj['type']}_{obj['yolo_id']}_{obj['act_id']}"

            self.get_logger().info(
                f"Executing pick and place for {obj['yolo_id']} to target \
                {target['yolo_id']}"
            )

            # Above object
            pose_10 = Pose()
            pose_10.position.x = obj_pose.position.x
            pose_10.position.y = obj_pose.position.y
            pose_10.position.z = obj_top_z + 0.1  # move 10 cm above object
            pose_10.orientation = self.rotate_to_finger_frame(
                obj_pose.orientation)

            # Grasp object pose
            pose_20 = Pose()
            pose_20.position.x = obj_pose.position.x
            pose_20.position.y = obj_pose.position.y
            pose_20.position.z = obj_top_z - 0.01  # grasp 1cm below
            pose_20.orientation = pose_10.orientation

            # Above target destination
            pose_30 = Pose()
            pose_30.position.x = target_pose.position.x
            pose_30.position.y = target_pose.position.y
            pose_30.position.z = (
                target_top_z + obj_top_z + 0.15
            )  # move 20 cm above target
            pose_30.orientation = pose_10.orientation

            # destination
            # Match target orientation
            pose_40 = Pose()
            pose_40.position.x = target_pose.position.x
            pose_40.position.y = target_pose.position.y
            pose_40.position.z = target_top_z + obj_top_z + 0.1
            pose_40.orientation = self.rotate_to_finger_frame(
                target_pose.orientation)

            # Final placement pose
            pose_50 = Pose()
            pose_50.position.x = target_pose.position.x
            pose_50.position.y = target_pose.position.y
            pose_50.position.z = target_top_z + obj_top_z + 0.005
            pose_50.orientation = pose_40.orientation

            # Match target orientation
            pose_60 = copy.deepcopy(pose_40)

            # move robot directly over object
            self.get_logger().info(f'[{name}] Moving to above object pose')
            await self.mpi.plan_path_pose(pose_10, execute=True, speed=0.3)

            self.get_logger().info(
                f'[{name}] Moving to grasp object pose {pose_20.position.z}'
            )
            await self.mpi.plan_path_pose(pose_20, execute=True, speed=0.1)

            self.get_logger().info('attaching object')
            self.mpi.scene.attach_object(
                f"object_{obj['yolo_id']}_{obj['act_id']}")

            self.get_logger().info(f'[{name}] Closing gripper')
            await self.close_gripper()
            self.get_logger().info(f'[{name}] gripper closed')

            # confirm we actually grasped the object
            if not self.check_grasp():
                self.get_logger().warn(f'[{name}] Grasp failed')
                await self.mpi.plan_cartesian_path(pose_10, execute=True)
                self.mpi.scene.detach_object(
                    f"object_{obj['yolo_id']}_{obj['act_id']}")
                await self.open_gripper()
                return False

            self.get_logger().info(f'[{name}] Lifting object')
            await self.mpi.plan_cartesian_path(pose_10, execute=True)

            self.get_logger().info(f'[{name}] Moving above target')
            await self.mpi.plan_path_pose(pose_30, execute=True, speed=0.3)

            self.get_logger().info(
                f'[{name}] Matching target orientation {pose_40}')
            await self.mpi.plan_path_pose(pose_40, execute=True, speed=0.3)

            self.get_logger().info(f'[{name}] Moving to place pose {pose_50}')
            await self.mpi.plan_path_pose(pose_50, execute=True, speed=0.1)

            self.get_logger().info(f'[{name}] Opening gripper to release')
            await self.open_gripper()

            self.get_logger().info('detaching object')
            self.mpi.scene.detach_object(
                f"object_{obj['yolo_id']}_{obj['act_id']}")
            self.get_logger().info('object detached')

            self.get_logger().info(f'[{name}] Moving above target {pose_60}')
            await self.mpi.plan_cartesian_path(pose_60, execute=True)

            self.get_logger().info('moving to home pose')
            await self.mpi.plan_path_named_pose(
                None, self.home_path, 'home1', execute=True, speed=0.3
            )

            return True
        except Exception as e:  # noqa: B902
            self.get_logger().error(
                f"Exception in pick_and_place_one for '{name}': {e}"
            )
            await self.mpi.plan_path_named_pose(
                None, self.home_path, 'home1', execute=True, speed=0.3
            )
            self.get_logger().info(f'[{name}] Opening gripper to release')
            await self.open_gripper()
            return False

    def rotate_to_finger_frame(self, q_in: Quaternion):
        """Rotate the input quaternion into the gripper finger frame."""
        q = q_in
        quat = [q.x, q.y, q.z, q.w]
        roll, pitch, yaw = euler_from_quaternion(quat)
        qx, qy, qz, qw = quaternion_from_euler(roll + np.pi, pitch, yaw)
        q_out = Quaternion(x=qx, y=qy, z=qz, w=qw)
        return q_out

    def check_grasp(self):
        """Check whether the gripper is holding an object based on finger \
            joint states."""
        while self.fr_robot_state.current_joint_state is None:
            pass

        current_state = self.fr_robot_state.current_joint_state
        joint_names = ['fer_finger_joint1', 'fer_finger_joint2']
        current_positions = [
            current_state.position[current_state.name.index(j)]
            for j in joint_names
        ]
        self.get_logger().info(f'{current_positions[0]}')
        return current_positions[0] > 0.01


def main(args=None):
    """Run the GraspObject node."""
    rclpy.init(args=args)
    node = GraspObject()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
