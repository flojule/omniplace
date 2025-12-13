"""Test that planning to an unreachable pose fails as expected."""

import asyncio
from pathlib import Path
from time import sleep
import unittest

from ament_index_python.packages import get_package_share_directory

from geometry_msgs.msg import Pose

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution

from launch_ros.substitutions import FindPackageShare

from launch_testing.actions import ReadyToTest

from moveit_msgs.msg import MoveItErrorCodes

from omni_place.Interface import MotionPlanningInterface
from omni_place.planning_scene import PlanningScene

import pytest

import rclpy

# Mark the launch description generation as a rostest
# Also, it's called generate_test_description() for a test
# But it still returns a LaunchDescription


@pytest.mark.rostest
def generate_test_description():
    """Launch the Franka demo (headless) for integration tests."""
    franka_demo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution([
                FindPackageShare('franka_fer_moveit_config'),
                'launch/',
                'demo.launch.py',
            ])
        ),
        launch_arguments={
            'use_rviz': 'false',
        }.items(),
    )
    return LaunchDescription([
        franka_demo,
        ReadyToTest(),
    ])


class TestPosition(unittest.TestCase):
    """Test that planning to an unreachable pose fails as expected."""

    @classmethod
    def setUpClass(cls):
        """Run one time, when the testcase is loaded."""
        rclpy.init()
        cls._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(cls._loop)

    @classmethod
    def tearDownClass(cls):
        """Run one time, when testcase is unloaded."""
        rclpy.shutdown()

    def setUp(self):
        """Initialize the test."""
        sleep(10)
        self.node = rclpy.create_node('test_node')
        self.interface = MotionPlanningInterface(self.node)
        self.planning = PlanningScene(self.node)

        while (self.interface.robot_state.current_joint_state is None):
            rclpy.spin_once(self.node)

    def tearDown(self):
        """Run after every test."""
        self.node.destroy_node()
###################### Begin Citation [1] ###################### # noqa: E26

    def _await(self, coro):
        """Run a coroutine using the ROS global executor."""
        ex = rclpy.get_global_executor()
        future = ex.create_task(coro)
        rclpy.spin_until_future_complete(self.node, future, executor=ex)
        return future.result()
###################### End Citation [1] ###################### # noqa: E26

    def generate_objects(self):
        """Generate objects in the planning scene."""
        pkg_share = get_package_share_directory('moveit_wrapper')
        scene_path = Path(pkg_share) / 'config' / 'myscene.yaml'
        self.planning.load_planning_scene(str(scene_path))

    def test_pose_fail(self):
        """Test that the pose is achieved."""
        object_pose = Pose()
        object_pose.position.x = 0.25
        object_pose.position.y = -0.25
        object_pose.position.z = -0.5
        object_pose.orientation.x = 1.0
        object_pose.orientation.y = 0.0
        object_pose.orientation.z = 0.0
        object_pose.orientation.w = 0.0

        self.generate_objects()

        result = self._await(self.interface.plan_path_pose
                             (goal_pose=object_pose))

        assert result.error_code.val == MoveItErrorCodes.FAILURE, (
            f'Planning failed with error code {result.error_code.val}')
