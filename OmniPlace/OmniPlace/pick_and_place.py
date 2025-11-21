"""Node to perform pick and place operations using MoveIt."""

from example_interfaces.srv import Trigger

from geometry_msgs.msg import Pose

from moveit_msgs.srv import GetPlanningScene

from OmniPlace.Interface import (
    MotionPlanningInterface as Interface,
)

import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.node import Node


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
        scene = scene_resp.scene

#assuming this
# objects = {
#     "square": {
#         "height":
#         "angle":
#         "pose":   
#     },
#     "circle": {
#         "height":
#         "angle":
#         "pose":
#     },

        objects = self.interface.scene.objects
        targets = self.interface.scene.targets

        if not objects or not targets:
            self.get_logger().error('No objects or targets found in the scene.')
            response.success = False
            response.message = 'No objects or targets found in the scene.'
            return response

        # names that exist in objects and targets
        common_names = sorted(set(objects.keys()) & set(targets.keys()))
        if not common_names:
            self.get_logger().error(
                'No matching object-target pairs found in the scene.'
            )
            response.success = False
            response.message = 'No matching object-target pairs found in the scene.'
            return response

        self.get_logger().info(
            f"Found {len(common_names)} object-target pairs: {common_names}"
        )

        any_success = False

        # Loop through all matched pairs 
        for name in common_names:
            obj = objects[name]
            target = targets[name]

            self.get_logger().info(f"Starting pick & place for '{name}'")
            ok = await self.pick_and_place_one(name, obj, target)
            if ok:
                any_success = True
                self.get_logger().info(f"Successfully placed '{name}'")
            else:
                self.get_logger().warn(f"Pick & place failed for '{name}', continuing")

        if not any_success:
            response.success = False
            response.message = "Pick & place failed for all matched items."
        else:
            response.success = True
            response.message = "Pick & place finished."

        return response

    async def pick_and_place_one(self, name: str, obj: dict, target: dict) -> bool:

        # Assuming:
        #   obj    = {"pose": Pose, "height": float, ...}
        #   target = {"pose": Pose, "height": float, ...}
        try:
            obj_pose = obj["pose"]
            obj_height = obj["height"]
            target_pose = target["pose"]

            obj_top_z = obj_pose.position.z + obj_height / 2.0
            target_top_z = obj_top_z

            self.get_logger().info(
                f"object to pick: {name} at height {obj_height:.3f} m at "
                f"{obj_pose.position.x:.3f}, {obj_pose.position.y:.3f}"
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
            pose_20.orientation = obj_pose.orientation

            # Above target destination
            pose_30 = Pose()
            pose_30.position.x = target_pose.position.x
            pose_30.position.y = target_pose.position.y
            pose_30.position.z = target_top_z + dz_plus
            pose_30.orientation = obj_pose.orientation

            # Same position as before, rotate to match target orientation
            pose_40 = Pose()
            pose_40.position.x = target_pose.position.x
            pose_40.position.y = target_pose.position.y
            pose_40.position.z = target_top_z + dz_plus
            pose_40.orientation = target_pose.orientation

            # Final placement pose
            pose_50 = Pose()
            pose_50.position.x = target_pose.position.x
            pose_50.position.y = target_pose.position.y
            pose_50.position.z = target_top_z + dz_minus
            pose_50.orientation = target_pose.orientation

            await self.interface.robot_state.end_effector_pose()

            self.get_logger().info(f'[{name}] Moving to above object pose')
            await self.interface.plan_path_pose(pose_10, execute=True)

            self.get_logger().info(f'[{name}] Opening gripper')
            await self.interface.open_gripper()
            await self.interface.robot_state.end_effector_pose()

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
            return True

        except Exception as e:
            self.get_logger().error(f"Exception in pick_and_place_one for '{name}': {e}")
            return False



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
