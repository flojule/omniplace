"""Robot State Wrapper for MoveIt2 in ROS2."""

from geometry_msgs.msg import PoseStamped

from moveit_msgs.msg import RobotState as MoveItRobotState
from moveit_msgs.srv import GetPositionFK, GetPositionIK

from rclpy.node import Node

from sensor_msgs.msg import JointState


class RobotState:
    """Robot State class."""

    def __init__(self, node: Node):
        """Initialize RobotState."""
        self.node = node
        self.ik_service = node.create_client(GetPositionIK, 'compute_ik')
        self.fk_service = node.create_client(GetPositionFK, 'compute_fk')

        self.joint_state_sub = node.create_subscription(
            JointState, '/joint_states', self.joint_state_callback, 10)
        self.current_joint_state = None

    def joint_state_callback(self, msg: JointState):
        """
        Joint state subscriber callback.

        Args:
        ----
        msg (JointState): Joint states of the robotic system

        """
        self.current_joint_state = msg

    async def end_effector_pose(
            self, ee_tf:
            str = 'fer_hand_tcp', frame: str = 'base') -> PoseStamped:
        """
        Get end-effector pose via FK.

        Args:
        ----
        ee_tf (str): End-effector tf frame
        frame (str): Reference frame

        Returns
        -------
        PoseStamped: End-effector pose

        """
        robot_state = MoveItRobotState()
        robot_state.joint_state = self.current_joint_state
        robot_state.is_diff = False

        request = GetPositionFK.Request()
        request.header.frame_id = frame
        request.fk_link_names = [ee_tf]
        request.robot_state = robot_state

        response = await self.fk_service.call_async(request)
        return response.pose_stamped[0]

    async def compute_fk(self, fk_link_names, joint_state):
        """
        Compute forward kinematics.

        Args:
        ----
        fk_link_names (list of str): Link names to compute FK
        joint_state (JointState): Joint states of robot

        Returns
        -------
        solution_fk: Forward Kinematics solution

        """
        if joint_state is None:
            joint_state = self.current_joint_state
        request = GetPositionFK.Request()
        request.fk_link_names = fk_link_names
        request.robot_state.joint_state = joint_state

        solution_fk = await self.fk_service.call_async(request)
        return solution_fk

    async def compute_ik(self, pose_stamped: PoseStamped, ik_link_name,
                         group_name, joint_state):
        """
        Compute inverse kinematics.

        Args:
        ----
        pose_stamped (PoseStamped): Goal pose of end-effector
        ik_link_name (str): Name of the link to compute IK for
        group_name (str): Name of group of links and joints
        joint_state (JointState): Joint states of robot

        Returns
        -------
        solution_ik: Inverse Kinematics solution

        """
        if joint_state is None:
            joint_state = self.current_joint_state
        request = GetPositionIK.Request()
        request.ik_request.group_name = group_name
        request.ik_request.pose_stamped = pose_stamped
        request.ik_request.ik_link_name = ik_link_name
        request.ik_request.robot_state.joint_state = joint_state

        solution_ik = await self.ik_service.call_async(request)
        return solution_ik
