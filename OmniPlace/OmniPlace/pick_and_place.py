"""Node to perform pick and place operations using MoveIt."""

from example_interfaces.srv import Trigger

from geometry_msgs.msg import Pose
from moveit_msgs.srv import GetPlanningScene
from moveit_msgs.msg import CollisionObject
from shape_msgs.msg import SolidPrimitive
from geometry_msgs.msg import Quaternion
from tf_transformations import euler_from_quaternion, quaternion_from_euler
import numpy as np
from OmniPlace.Interface import (
    MotionPlanningInterface as Interface,
)



import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.node import Node

def get_pair_id_from_name(name: str) -> int | None:
    """
    Extract the 3-digit pair id from a name like 'object_1002' or 'target_2002'.

    Example:
        'object_1002' -> 2
        'target_2002' -> 2
    """
    try:
        raw = name.split('_')[1]       # '1002'
        nid = int(raw)                 # 1002
        return nid % 1000              # 2
    except (IndexError, ValueError):
        return None


class PickNode(Node):
    """
    Node to perform pick and place operations using MoveIt.

    This node uses a service call /pick to make the franka arm
    go to a known position and pick an object of and
    place it to a defined destination

    Service server
    --------------
    pick : example_interfaces/srv/Trigger

    """

    def __init__(self):
        """Initialize the PickNode."""
        super().__init__('pick_node')
        self.cb_group = MutuallyExclusiveCallbackGroup()
        self.create_service(Trigger, 'pick',
                            self.pick_callback, callback_group=self.cb_group)

        self.interface = Interface(self)
        self.get_logger().info('PickNode initialized, service /pick ready.')

        self.declare_parameter('scene_file', '')
        self.scene_path = (self.get_parameter('scene_file')
                           .get_parameter_value().string_value)

        self.get_logger().info(f'Using scene file: {self.scene_path}')

        self.get_scene = self.create_client(GetPlanningScene,
                                            'get_planning_scene')
        while not self.get_scene.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('Waiting for planning scene service...')

        self.get_logger().info('Loading planning scene from YAML...')
        self.interface.scene.load_planning_scene(self.scene_path)

        # timer callback to update planning scene
        self.create_timer(2.0, self.timer_callback)

    def timer_callback(self):
        self.interface.scene.publish_scene()

    async def pick_callback(self, request, response):
        future = self.get_scene.call_async(GetPlanningScene.Request())
        await future
        scene_resp = future.result()

        objects = self.interface.scene.objects
        targets = self.interface.scene.targets

        if not objects or not targets:
            self.get_logger().error('No objects or targets found in the scene.')
            response.success = False
            response.message = 'No objects or targets found in the scene.'
            return response
        
        objects_by_pair: dict[int, str] = {}
        for name in objects.keys():
            pid = get_pair_id_from_name(name)
            if pid is not None:
                objects_by_pair[pid] = name

        targets_by_pair: dict[int, str] = {}
        for name in targets.keys():
            pid = get_pair_id_from_name(name)
            if pid is not None:
                targets_by_pair[pid] = name

        if not objects_by_pair or not targets_by_pair:
            self.get_logger().error('No valid object/target IDs found for pairing.')
            response.success = False
            response.message = 'No valid object/target IDs found for pairing.'
            return response

        common_pairs = sorted(set(objects_by_pair.keys()) & set(targets_by_pair.keys()))
        if not common_pairs:
            self.get_logger().error(
                'No matching object-target pairs found (by last 3 digits).'
            )
            response.success = False
            response.message = 'No matching object-target pairs found.'
            return response

        self.get_logger().info(
            f"Found {len(common_pairs)} object-target pairs (by last 3 digits): {common_pairs}"
        )

        any_success = False

        # Loop through all matched pairs 
        for pair_id in common_pairs:
            obj_name = objects_by_pair[pair_id]
            target_name = targets_by_pair[pair_id]

            obj = objects[obj_name]
            target = targets[target_name]

            self.get_logger().info(
                f"Starting pick & place for pair {pair_id}: "
                f"object='{obj_name}', target='{target_name}'"
            )

            ok = await self.pick_and_place_one(obj_name, obj, target)
            if ok:
                any_success = True
                self.get_logger().info(
                    f"Successfully placed pair {pair_id} "
                    f"(object='{obj_name}' -> target='{target_name}')"
                )
            else:
                self.get_logger().warn(
                    f"Pick & place failed for pair {pair_id}, continuing"
                )

        if not any_success:
            response.success = False
            response.message = "Pick & place failed for all matched items."
        else:
            response.success = True
            response.message = "Pick & place finished."

        return response

    async def pick_and_place_one(self,
                                 name: str,
                                 obj: CollisionObject,
                                 target: CollisionObject) -> bool:
        """
        Execute pick and place for a single object-target pair.

        Args
        ----
        name : str
            The object name (e.g. "object_1002"). Used for attach/detach.
        obj : CollisionObject
            The object collision geometry.
        target : CollisionObject
            The target collision geometry.
        """
        try:
            obj_pose = obj.primitive_poses[0]
             # zero out roll and pitch
            obj_prim = obj.primitives[0]

            obj_height = obj_prim.dimensions[2]

            target_pose = target.primitive_poses[0]
            target_prim = target.primitives[0]
            if target_prim.type == SolidPrimitive.BOX and len(target_prim.dimensions) >= 3:
                target_height = target_prim.dimensions[2]
            else:
                target_height = obj_height

            obj_top_z = obj_pose.position.z + obj_height / 2.0
            target_top_z = target_pose.position.z + target_height / 2.0

            self.get_logger().info(
                f"object to pick: {name} height={obj_height:.3f} m at "
                f"({obj_pose.position.x:.3f}, {obj_pose.position.y:.3f}, {obj_pose.position.z:.3f})"
            )

            dz_plus = 0.05
            dz_minus = -0.02

            # Above object
            pose_10 = Pose()
            pose_10.position.x = obj_pose.position.x
            pose_10.position.y = obj_pose.position.y
            pose_10.position.z = obj_top_z + dz_plus
            pose_10.orientation = obj_pose.orientation
            

            # Grasp object pose
            pose_20 = Pose()
            pose_20.position.x = obj_pose.position.x
            pose_20.position.y = obj_pose.position.y
            pose_20.position.z = obj_top_z + dz_minus
            pose_20.orientation = pose_10.orientation

            # Above target destination
            pose_30 = Pose()
            pose_30.position.x = target_pose.position.x
            pose_30.position.y = target_pose.position.y
            pose_30.position.z = target_top_z + dz_plus
            pose_30.orientation = pose_10.orientation

            # Match target orientation
            pose_40 = Pose()
            pose_40.position.x = target_pose.position.x
            pose_40.position.y = target_pose.position.y
            pose_40.position.z = target_top_z + dz_plus
            pose_40.orientation = self.rotate_to_finger_frame(target_pose.orientation)

            # Final placement pose
            pose_50 = Pose()
            pose_50.position.x = target_pose.position.x
            pose_50.position.y = target_pose.position.y
            pose_50.position.z = target_top_z + dz_minus
            pose_50.orientation = pose_40.orientation

            await self.interface.robot_state.end_effector_pose()

            self.get_logger().info(f'[{name}] Moving to above object pose')
            await self.interface.plan_path_pose(pose_10, execute=True)

            self.get_logger().info(f'[{name}] Opening gripper')
            await self.interface.open_gripper()
            await self.interface.robot_state.end_effector_pose()
            '''
            self.get_logger().info(f'[{name}] Moving to grasp object pose')
            await self.interface.plan_cartesian_path(pose_20, execute=True)

            self.get_logger().info(f'[{name}] Attaching object in scene')
            self.interface.scene.attach_object(name)

            self.get_logger().info(f'[{name}] Closing gripper')
            await self.interface.close_gripper()

            self.get_logger().info(f'[{name}] Lifting object')
            await self.interface.plan_path_pose(pose_10, execute=True)

            self.get_logger().info(f'[{name}] Moving above target')
            await self.interface.plan_path_pose(pose_30, execute=True)

            self.get_logger().info(f'[{name}] Matching target orientation')
            await self.interface.plan_path_pose(pose_40, execute=True)

            await self.interface.robot_state.end_effector_pose()

            self.get_logger().info(f'[{name}] Moving to place pose')
            await self.interface.plan_path_pose(pose_50, execute=True)

            self.get_logger().info(f'[{name}] Opening gripper to release')
            await self.interface.open_gripper()

            self.get_logger().info(f'[{name}] Detaching object in scene')
            self.interface.scene.detach_object(name)

            self.get_logger().info(f'[{name}] Pick and place sequence completed')
            '''
            return True

        except Exception as e:
            self.get_logger().error(f"Exception in pick_and_place_one for '{name}': {e}")
            return False
    
    def rotate_to_finger_frame(self, q_in: Quaternion):
        q = q_in
        quat = [q.x, q.y, q.z, q.w]
        roll, pitch, yaw = euler_from_quaternion(quat)
        qx, qy, qz, qw = quaternion_from_euler(roll + np.pi, pitch, yaw)
        q_out = Quaternion(x=qx, y=qy, z=qz, w=qw)
        return q_out
        

def main(args=None):
    """Run the main function."""
    rclpy.init(args=args)
    node = PickNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    """Run the main function."""
    main()
