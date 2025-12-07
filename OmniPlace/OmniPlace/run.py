"""Integration Script"""

import numpy as np
import rclpy
from geometry_msgs.msg import Pose, Quaternion
from moveit_msgs.action import MoveGroup
from moveit_msgs.srv import GetPlanningScene
from rclpy.action import ActionClient
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.node import Node
from std_srvs.srv import Trigger
from tf_transformations import euler_from_quaternion, quaternion_from_euler, quaternion_multiply
from geometry_msgs.msg import Quaternion, PoseStamped
import numpy as np
from moveit_msgs.srv import GetPlanningScene
import math
from OmniPlace.Interface import MotionPlanningInterface
from OmniPlace.planning_scene import PlanningScene
from OmniPlace.robot_state import RobotState as frRobotState
from OmniPlace.yolo import YOLO_STATE, YoloDetector


class GraspObject(Node):
    def __init__(self):
        super().__init__("grasp_object")
        self.objects = []
        self.targets = []
        self.detections = []

        self.srv_group = MutuallyExclusiveCallbackGroup()
        self.yolo_group = MutuallyExclusiveCallbackGroup()

        self.yolo = YoloDetector(self, callback_group=self.yolo_group)

        client = ActionClient(self, MoveGroup, "/move_action")

        while not client.wait_for_server(timeout_sec=1.0):
            self.get_logger().warn("move_action not ready... retrying...")

        self.get_logger().info("move_action READY. Now creating MPI...")
        self.mpi = MotionPlanningInterface(self)
        self.fr_robot_state = frRobotState(self)

        self.planning_scene = PlanningScene(self)
        self.init_callibration = self.create_service(
            Trigger,
            "init_calibration",
            self.init_calibration_cb,
            callback_group=self.srv_group,
        )
        self.init_scan_srv = self.create_service(
            Trigger, "init", self.yolo_cb, callback_group=self.srv_group
        )
        self.pick_srv = self.create_service(
            Trigger, "pick", self.pick_cb, callback_group=self.srv_group
        )

        self.declare_parameter("scene_file", "")
        self.scene_path = (
            self.get_parameter("scene_file").get_parameter_value().string_value
        )
        self.declare_parameter("home_file", "")
        self.home_path = (
            self.get_parameter("home_file").get_parameter_value().string_value
        )
        self.get_logger().info(f"Using scene file: {self.scene_path}")

        self.get_scene = self.create_client(GetPlanningScene, "get_planning_scene")
        while not self.get_scene.wait_for_service(timeout_sec=1.0):
            self.get_logger().info("Waiting for planning scene service...")

        self.get_logger().info("Loading planning scene from YAML...")
        self.mpi.scene.load_planning_scene(self.scene_path)

    def wrap_pi(self, a: float) -> float:
        return (a + math.pi) % (2.0 * math.pi) - math.pi
    
    def symmetry_align_yaw(self, yaw_object: float, yaw_target: float, sym_order: int) -> float:
        """
        sym_order = 1 trapezoid -> no symmetry
        sym_order = 2 rectangle -> 180° symmetry
        sym_order = 5 star -> 72° symmetry
        """
        if sym_order == 0:
            return yaw_object
        base = 2.0 * math.pi / sym_order
        best_yaw = yaw_target
        best_diff = math.inf

        for k in range(-sym_order, sym_order + 1):
            candidate = yaw_target + k * base
            diff = abs(self.wrap_pi(candidate - yaw_object))
            
            if diff < best_diff:
                best_diff = diff
                best_yaw = candidate
        return self.wrap_pi(best_yaw)

    def init_calibration_cb(self, request, response):
        self.get_logger().info("Starting one-time camera calibration...")
        success = self.yolo.calibrate_camera_to_robot()

        if success:
            response.success = True
            response.message = "Calibration OK (camera -> robot)."
        else:
            response.success = False
            response.message = "Calibration FAILED. Check TF / CameraCalibration node."

        return response

    async def open_gripper(self):
        result = await self.mpi.set_gripper_franka(
            width=0.07, speed=0.05, adaptive_stop=False
        )
        return result

    async def close_gripper(self):
        result = await self.mpi.set_gripper_franka(
            width=0.001, speed=0.05, adaptive_stop=True
        )
        return result

    def yolo_cb(self, request, response):
        self.get_logger().info("Initialization ...")

        # Clear lists
        self.objects = []
        self.targets = []
        self.detections = []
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
            response.message = "Initialization failed, please try again."
            return response

        # get objects and targets from yolo scan
        self.objects = [item for item in detections if item["type"] == "object"]
        self.targets = [item for item in detections if item["type"] != "object"]

        # Print detected object list
        for obj in self.objects:
            name = f"{obj['yolo_id']}_{obj['act_id']}"
            self.get_logger().info(
                f"Detected: {name} at {obj['pose'].pose.position}")

        # update planning scene
        response.success = True
        response.message = "Object detection complete."
        return response

    async def pick_cb(self, request, response):
        # move robot to home
        await self.mpi.plan_path_named_pose(None, self.home_path, "home", execute=True)
        self.mpi.scene.refresh_scene()
        # Fresh scan before every pick session
        self.init_calibration_cb(Trigger.Request(), Trigger.Response())
        self.yolo_cb(Trigger.Request(), Trigger.Response())

        if not self.objects or not self.targets:
            self.get_logger().error("No detections found!")
            response.success = False
            response.message = "No objects/targets detected"
            return response

        success_count = 0
        for obj in self.objects[:]:  # copy since we’ll modify list
            tgt = self.find_target(obj)
            if tgt is None:
                continue

            self.get_logger().info(f"Picking {obj['yolo_id']} → placing to target")
            ok = await self.execute_task(obj, tgt)
            if ok:
                success_count += 1
                self.objects.remove(obj)
                self.targets.remove(tgt)
            else:
                self.get_logger().warn(f"Failed to pick {obj['yolo_id']}")

        await self.mpi.plan_path_named_pose(None, self.home_path, "home", execute=True)
        response.success = success_count > 0
        response.message = f"Completed {success_count} pick-and-place cycles"
        self.get_logger().info(f"{response.message}")
        return response

    def find_target(self, obj):
        for tgt in self.targets:
            if (
                tgt["type"] == "target"
                and obj["act_id"] == tgt["act_id"]
                and obj["yolo_id"] == tgt["yolo_id"]
            ):
                return tgt

    async def execute_task(self, obj, target):
        try:
            # extract initial object and target poses
            # these are initial object poses (will move when obj is grasped)

            obj_pose = obj["pose"].pose
            obj_top_z = obj_pose.position.z + obj["size"][2] / 2

            # target poses are fixed (robot doesn't move them)
            target_pose = target["pose"].pose
            target_top_z = target_pose.position.z + target["size"][2] / 2
            name = f"{obj['type']}_{obj['yolo_id']}_{obj['act_id']}"

            self.get_logger().info(f"Executing pick and place for {obj['yolo_id']} to target {target['yolo_id']}")


            # set grasp orientation
            
            # q_rotation = quaternion_from_euler(0,0,np.pi/2)
            # q_grasp = quaternion_multiply((obj_pose.orientation.x,obj_pose.orientation.y,obj_pose.orientation.z,obj_pose.orientation.w), q_rotation)
            # q_grasp1 = Quaternion(x=q_grasp[0], y=q_grasp[1], z=q_grasp[2], w=q_grasp[3])
            # # set intermediate poses to move to

            # q = obj_pose.orientation
            # quat = [q.x, q.y, q.z, q.w]
            # roll_o, pitch_o, yaw_o = euler_from_quaternion(quat)

            # q = target_pose.orientation
            # quat = [q.x, q.y, q.z, q.w]
            # roll_t, pitch_t, yaw_t = euler_from_quaternion(quat)


            # shape = obj['yolo_id']  # trapezoid, rectangle, star, circle

            # # Choose rotational symmetry order
            # if shape == "rectangle":
            #     sym_order = 2
            # elif shape == "star":
            #     sym_order = 5
            # elif shape == "circle":
            #     sym_order = 0 
            # else:
            #     sym_order =1

            # yaw_place = self.symmetry_align_yaw(yaw_o, yaw_t, sym_order)

            # self.get_logger().info(
            #     f"[{name}] yaw_obj={yaw_o:.3f}, yaw_tgt={yaw_t:.3f}, "
            #     f"yaw_place(sym)={yaw_place:.3f}, sym_order={sym_order}"
            # )

            # Above object
            pose_10 = Pose()
            pose_10.position.x = obj_pose.position.x
            pose_10.position.y = obj_pose.position.y
            pose_10.position.z = obj_top_z + 0.1  # move 10 cm above object
            # qx, qy, qz, qw = quaternion_from_euler(0.0, 0.0, yaw_o)
            #pose_10_base = Quaternion(x=qx, y=qy, z=qz, w=qw)
            pose_10.orientation = self.rotate_to_finger_frame(
                obj_pose.orientation)

            # Grasp object pose
            pose_20 = Pose()
            pose_20.position.x = obj_pose.position.x
            pose_20.position.y = obj_pose.position.y
            pose_20.position.z = obj_top_z - 0.01  # grasp 1cm below top of the object
            pose_20.orientation = pose_10.orientation

            # Above target destination
            pose_30 = Pose()
            pose_30.position.x = target_pose.position.x
            pose_30.position.y = target_pose.position.y
            pose_30.position.z = (
                target_top_z + obj_top_z + 0.1
            )  # move 20 cm above target
            pose_30.orientation = pose_10.orientation

            # destination
            # Match target orientation
            pose_40 = Pose()
            pose_40.position.x = target_pose.position.x
            pose_40.position.y = target_pose.position.y
            pose_40.position.z = target_top_z + obj_top_z + 0.1
            #qx, qy, qz, qw = quaternion_from_euler(0.0, 0.0, yaw_place)
            #pose_40_base = Quaternion(x=qx, y=qy, z=qz, w=qw)
            pose_40.orientation = self.rotate_to_finger_frame(
                target_pose.orientation)

            # Final placement pose
            pose_50 = Pose()
            pose_50.position.x = target_pose.position.x
            pose_50.position.y = target_pose.position.y
            pose_50.position.z = target_top_z + obj_top_z + 0.005
            pose_50.orientation = pose_40.orientation

            # Match target orientation
            pose_60 = pose_40

            self.get_logger().info(f"[{name}] Opening gripper")
            await self.open_gripper()

            # move robot directly over object
            self.get_logger().info(f"[{name}] Moving to above object pose")
            await self.mpi.plan_path_pose(pose_10, execute=True)

            self.get_logger().info(
                f"[{name}] Moving to grasp object pose {pose_20.position.z}"
            )
            await self.mpi.plan_path_pose(pose_20, execute=True)

            self.get_logger().info("attaching object")
            self.mpi.scene.attach_object(f"object_{obj['yolo_id']}_{obj['act_id']}")

            self.get_logger().info(f"[{name}] Closing gripper")
            await self.close_gripper()
            self.get_logger().info(f"[{name}] gripper closed")
            self.get_logger().info(f"[{name}] Lifting object")
            await self.mpi.plan_path_pose(pose_10, execute=True)

            self.get_logger().info(f"[{name}] Moving above target")
            await self.mpi.plan_path_pose(pose_30, execute=True)

            self.get_logger().info(f"[{name}] Matching target orientation {pose_40}")
            await self.mpi.plan_path_pose(pose_40, execute=True)

            self.get_logger().info(f"[{name}] Moving to place pose {pose_50}")
            await self.mpi.plan_path_pose(pose_50, execute=True)

            self.get_logger().info(f"[{name}] Opening gripper to release")
            await self.open_gripper()

            self.get_logger().info("detaching object")
            self.mpi.scene.detach_object(f"object_{obj['yolo_id']}_{obj['act_id']}")
            self.get_logger().info("object detached")

            self.get_logger().info(f"[{name}] Moving above target {pose_60}")
            await self.mpi.plan_cartesian_path(pose_60, execute=True)

            self.get_logger().info("moving to home pose")
            await self.mpi.plan_path_named_pose(
                None, self.home_path, "home", execute=True
            )

            return True
        except Exception as e:
            self.get_logger().error(
                f"Exception in pick_and_place_one for '{name}': {e}"
            )
            return False

    def rotate_to_finger_frame(self, q_in: Quaternion):
        q = q_in
        quat = [q.x, q.y, q.z, q.w]
        roll, pitch, yaw = euler_from_quaternion(quat)
        qx, qy, qz, qw = quaternion_from_euler(roll + np.pi, pitch, yaw)
        q_out = Quaternion(x=qx, y=qy, z=qz, w=qw)
        return q_out


def main(args=None):
    rclpy.init(args=args)
    node = GraspObject()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
