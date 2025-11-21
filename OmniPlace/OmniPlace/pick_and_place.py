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

    def make_pose(self, x, y, z, qx, qy, qz, qw):
        """Create a Pose message."""
        pose = Pose()
        pose.position.x = x
        pose.position.y = y
        pose.position.z = z
        pose.orientation.x = qx
        pose.orientation.y = qy
        pose.orientation.z = qz
        pose.orientation.w = qw
        return pose

    async def pick_callback(self, request, response):
        """Execute a pick and place sequence."""
        future = await self.get_scene.call_async(
            GetPlanningScene.Request())
        scene = future.scene

        found = False

        if scene is not None:
            self.get_logger().info('Planning scene retrieved.')

            for obj in scene.world.collision_objects:
                if obj.id == 'object':
                    self.get_logger().info('Found object to pick.')
                    obj_h = obj.primitives[0].dimensions[2]
                    found = True
                    break

        if found:
            dz_plus = 0.05  # above object
            dz_minus = -0.02  # grasp pose

            pose_10 = Pose()  # above object
            pose_10.position.x = obj.pose.position.x
            pose_10.position.y = obj.pose.position.y
            pose_10.position.z = obj_h + dz_plus  # above object
            pose_10.orientation.x = 1.0
            pose_10.orientation.y = 0.0
            pose_10.orientation.z = 0.0
            pose_10.orientation.w = 0.0

            pose_20 = Pose()  # grasp pose
            pose_20.position.x = pose_10.position.x
            pose_20.position.y = pose_10.position.y
            pose_20.position.z = obj_h + dz_minus  # clear gripper
            pose_20.orientation = pose_10.orientation

            pose_30 = Pose()  # above destination
            pose_30.position.x = pose_10.position.x
            pose_30.position.y = -pose_10.position.y
            pose_30.position.z = pose_10.position.z
            pose_30.orientation = pose_10.orientation

            pose_40 = Pose()  # destination
            pose_40.position.x = pose_20.position.x
            pose_40.position.y = -pose_20.position.y
            pose_40.position.z = pose_20.position.z
            pose_40.orientation = pose_20.orientation

            # execution sequence
            await self.interface.robot_state.end_effector_pose()
            self.get_logger().info('moving to first pose')
            await self.interface.plan_path_pose(pose_10, execute=True)
            self.get_logger().info('at first pose')

            await self.interface.open_gripper()
            await self.interface.robot_state.end_effector_pose()

            self.get_logger().info('moving to grasp pose')
            await self.interface.plan_cartesian_path(pose_20, execute=True)
            self.get_logger().info('at grasp pose')

            self.get_logger().info('attaching object')
            self.interface.scene.attach_object('object')
            self.get_logger().info('object attached')

            await self.interface.close_gripper()

            self.get_logger().info('moving to first pose')
            await self.interface.plan_path_pose(pose_10, execute=True)
            self.get_logger().info('at first pose')

            self.get_logger().info('moving to pre-last pose')
            await self.interface.plan_path_pose(pose_30, execute=True)
            self.get_logger().info('at pre-last pose')

            await self.interface.robot_state.end_effector_pose()
            self.get_logger().info('moving to grasp pose')
            await self.interface.plan_path_pose(pose_40, execute=True)

            await self.interface.open_gripper()

            self.get_logger().info('detaching object')
            self.interface.scene.detach_object('object')
            self.get_logger().info('object detached')
            response.success = True
            response.message = 'Pick and place sequence completed'

        else:
            self.get_logger().error('Failed to retrieve planning scene.')
            response.success = False
            response.message = 'Failed to retrieve planning scene.'
        return response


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
