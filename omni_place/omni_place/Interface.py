"""Motion Plan Interface class."""
from omni_place.MotionPlanner import MotionPlanner
from omni_place.planning_scene import PlanningScene
from omni_place.robot_state import RobotState


class MotionPlanningInterface:
    """Central MoveIt and Gripper interface."""

    def __init__(self, node):
        """Intialize Motion Planning Interface class."""
        self.node = node
        self.robot_state = RobotState(node)
        self.scene = PlanningScene(node)
        self.planner = MotionPlanner(node, self.robot_state, self.scene)
        self.node.get_logger().info('MoveIt Interface ready')

    # ---- Motion planning wrappers ----
    async def plan_path_pose(
        self,
        goal_pose,
        start_pose=None,
        save=True,
        execute=False,
        path_name=None,
        group_name='fer_manipulator',
        speed=0.1
    ):
        """
        Plan a motion path between a start pose and end pose.

        This function calculates a robot trajectory from a starting pose to a
        desired goal pose. The user can also save the planned path or execute
        it immediately after planning.

        Parameters
        ----------
        goal_pose : geometry_msgs/msg/Pose
            The target end-effector pose for the motion plan.
        start_pose : geometry_msgs.msg.Pose or list, optional
            The optional start pose for the path planning. If None (default), \
            the robot's current actual pose is used as the start point.
        save : bool, optional
            If True (default), the calculated plan is saved to a file path.
        execute : bool, optional
            If True (default is False), the robot executes the planned path.
        path_name : str, optional
            A name to assign to the saved path if ``save`` is True. If no
            path is assigned, then no path is saved.
        group_name : str, optional
            The name of the MoveIt planning group to use for the calculation.
            The default is 'fer_manipulator'.
        speed : int, optional
            The speed of the trajectory execution. The default is 0.1

        Returns
        -------
        MotionPlanResponse | None
            An object containing the results of the motion plan request
            if a valid plan is found, otherwise `None`.

        """
        return await self.planner.plan_path_pose(
            goal_pose=goal_pose,
            start_pose=start_pose,
            save=save,
            execute=execute,
            path_name=path_name,
            group_name=group_name,
            speed=speed
        )

    async def plan_path_joint(
        self,
        goal_joint,
        start_joint=None,
        save=True,
        execute=False,
        path_name=None,
        group_name='fer_manipulator',
        speed=0.1
    ):
        """
        Plan a robot path in joint space from a start configuration to a \
        goal configuration.

        Parameters
        ----------
        goal_joint : dict[str, float]
            A dictionary where keys are joint names (str) and values are
            target joint angles (float) in radians.
        start_joint : Optional[dict[str, float]], optional
            A dictionary of start joint names and angles. If `None` (default),
            the robot's current joint state is used as the start.
        save : bool, optional
            If `True` (default), the planned path is saved internally for
            later use or execution.
        execute : bool, optional
            If `True` (default is `False`), the generated path is executed
            by the robot immediately after a successful plan is found.
        path_name : Optional[str], optional
            A name to assign to the saved path. If `None` (default), no
            file will be saved, regardless of what save is set too.
        group_name : str, optional
            The name of the move group or robot arm to use for planning
            (default is 'fer_manipulator').
        speed : int, optional
            The speed of the trajectory execution. The default is 0.1

        Returns
        -------
        MotionPlanResponse | None
            An object containing the results of the motion plan request,
            including success status, plan details, and trajectory points
            if a valid plan is found, otherwise `None`.

        """
        return await self.planner.plan_path_joint(
            goal_joint=goal_joint,
            start_joint=start_joint,
            save=save,
            execute=execute,
            path_name=path_name,
            group_name=group_name,
            speed=speed
        )

    async def plan_cartesian_path(
        self,
        goal_pose,
        start_pose=None,
        save=True,
        execute=False,
        path_name=None,
        group_name='fer_manipulator',
        avoid_collision=True,
    ):
        """
        Plan a Cartesian path to a target pose.

        Parameters
        ----------
        goal_pose : geometry_msgs/msg/Pose
            The target end-effector pose.
        start_pose : Optional[geometry_msgs/msg/Pose], optional
            The starting end-effector pose. If `None` (default), the robot's
            current end-effector pose is used as the start.
        save : bool, optional
            If `True` (default), the planned path is saved internally.
        execute : bool, optional
            If `True` (default is `False`), the generated path is executed by
            the robot immediately after a successful plan is found.
        path_name : Optional[str], optional
            A name to assign to the saved path. If no path is specified,
            no file will be saved.
        group_name : str, optional
            The name of the move group or robot arm to use for planning
            (default is 'fer_manipulator').
        avoid_collision: bool, optional
            Should the planner avoid collisons during the path. Default is True

        Returns
        -------
        float | None

        """
        return await self.planner.plan_cartesian_path(
            goal_pose=goal_pose,
            start_pose=start_pose,
            save=save,
            execute=execute,
            path_name=path_name,
            group_name=group_name,
            avoid_collision=avoid_collision,
        )

    async def plan_path_named_pose(
        self,
        start_pose,
        configuration_path,
        configuration_name,
        save=True,
        execute=False,
        speed=0.1,
    ):
        """
        Plan a robot path in from a start pose to a specified configuration.

        Parameters
        ----------
        start_pose : geometry_msgs/msg/Pose
            The start end effector pose. If 'None' is passed, the
            robot's starting pose will be used.
        configuration_path : str
            Path to the yaml file. This file must exist, or an error
            will be thrown.
        configuration_name : str
            The name of the specific configuration within the file
            you have specified.
        save : bool, optional
            If `True` (default), the planned path is saved internally.
        execute : bool, optional
            If `True` (default is `False`), the generated path is executed by
            the robot immediately after a successful plan is found.
        speed : int, optional
            The speed of the trajectory execution. The default is 0.1

        Returns
        -------
        MotionPlanResponse | None
            An object containing the results of the motion plan request
            if a valid plan is found, otherwise `None`.

        """
        return await self.planner.plan_path_named_pose(
            start_pose=start_pose,
            configuration_path=configuration_path,
            configuration_name=configuration_name,
            save=save,
            execute=execute,
            speed=speed
        )

    async def execute_trajectory(self, traj):
        """
        Execute a given robot trajectory.

        Parameters
        ----------
        traj : RobotTrajectory
            The trajectory object containing the sequence of joint waypoints
            and time parameters to be executed by the robot.

        Returns
        -------
        MoveItErrorCodes
            Error code representing state of the execution.

        """
        return await self.planner.execute_trajectory(traj)

    async def open_gripper(self):
        """
        Open the gripper.

        Returns
        -------
        MoveItErrorCodes
            An enum indicating the success or failure of the gripper operation.

        """
        return await self.planner.move_gripper(0.075)

    async def close_gripper(self, width):
        """
        Close the gripper.

        Returns
        -------
        MoveItErrorCodes
            An enum indicating the success or failure of the gripper operation.

        """
        return await self.planner.move_gripper(width)

    async def set_gripper_franka(self, width: float = 0.0,
                                 speed: float = 0.05,
                                 adaptive_stop: bool = True):
        """
        Control the Franka gripper with adaptive feedback-based closure.

        Parameters
        ----------
        width : float
            Target opening distance in meters (0.0 for adaptive close).
        speed : float
            Closing speed in m/s.
        adaptive_stop : bool
            If True, gripper will stop automatically when contact is detected.

        """
        return await self.planner.set_gripper_franka(width, speed,
                                                     adaptive_stop)
