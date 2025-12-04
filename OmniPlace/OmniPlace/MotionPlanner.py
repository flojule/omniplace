"""Motion Planner Class."""
from pathlib import Path
import pickle
from typing import Optional

from builtin_interfaces.msg import Duration

from geometry_msgs.msg import Pose, PoseStamped, Vector3

from moveit_msgs.action import ExecuteTrajectory, MoveGroup
from moveit_msgs.msg import (
    BoundingVolume,
    Constraints,
    JointConstraint,
    MotionPlanRequest,
    MotionPlanResponse,
    MoveItErrorCodes,
    OrientationConstraint,
    PositionConstraint,
    RobotState,
    RobotTrajectory,
    WorkspaceParameters,
    )
from moveit_msgs.srv import GetCartesianPath, GetCartesianPath_Response

from OmniPlace.planning_scene import PlanningScene as frPlanningScene
from OmniPlace.robot_state import RobotState as frRobotState

import numpy as np

from rclpy.action import ActionClient
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.node import Node

from sensor_msgs.msg import JointState

from shape_msgs.msg import SolidPrimitive

from trajectory_msgs.msg import JointTrajectoryPoint

from franka_msgs.action import Move

import yaml


class MotionPlanner():
    """
    Motion Planner Node.

    SERVICE CLIENTS
    ---------------
    compute_cartesian_path (moveit_msgs/msg/GetCartesianPath) - generate \
    cartesian path from a list of waypoints

    ACTION CLIENTS
    --------------
    move_action (moveit_msgs/action/MoveGroup) - plans a path (joint or pose)
    from start configuration to end configuration
    execute_trajectory (moveit_msgs/action/ExecuteTrajectory) - executes a \
    trajectory

    """

    def __init__(self, node: Node, fr_robot_state: frRobotState,
                 fr_planning_scene: frPlanningScene):
        """
        Initialize the motion planning interface with necessary ROS components.

        Parameters
        ----------
        node : rclpy/node/Node
            The ROS 2 node instance used to create the action and service \
            clients
        fr_robot_state : moveit_wrapper/RobotState
            Custom object that represents the current robot state \
            (joint angles, ...).
        fr_planning_scene : moveit_wrapper/PlanningScene
            Custom object managing the planning scene that includes
            the  collision objects and attached collision objects

        """
        self.node = node
        self.fr_robot_state = fr_robot_state
        self.fr_planning_scene = fr_planning_scene
        self.plan_client = ActionClient(
            self.node,
            MoveGroup,
            '/move_action',
            callback_group=MutuallyExclusiveCallbackGroup())
        self.cart_client = self.node.create_client(
            GetCartesianPath,
            '/compute_cartesian_path',
            callback_group=MutuallyExclusiveCallbackGroup())
        self.execute_client = ActionClient(
            self.node, ExecuteTrajectory,
            '/execute_trajectory',
            callback_group=MutuallyExclusiveCallbackGroup())
        self.gripper_client = ActionClient(
            self.node, 
            Move,
            '/fer_gripper/move',
            callback_group=MutuallyExclusiveCallbackGroup())
        if not self.plan_client.wait_for_server(timeout_sec=10):
            raise RuntimeError('move_action action server not ready')
        if not self.cart_client.wait_for_service(timeout_sec=10):
            raise RuntimeError('compute cartesian path is not available '
                               'after 10s')
        if not self.execute_client.wait_for_server(timeout_sec=10):
            raise RuntimeError('execute_trajectory server not available '
                               'after 10s')
        if not self.gripper_client.wait_for_server(timeout_sec=10):
            raise RuntimeError('gripper_client server not available '
                               'after 10s')

    async def _get_start_state_from_pose(self, start_pose: Pose
                                         ) -> RobotState | None:
        """
        Get joint angles from pose.

        This method updates generates a RobotState message
        from the end effector pose using inverse kinematics.
        Returns RobotState message if inverse kinematics are
        successfull. If Ik fails, None is returned.

        Parameters
        ----------
        start_pose : geometry_msgs/msg/Pose
            End effector pose of the robot.

        Returns
        -------
        moveit_msgs/msg/RobotState
            RobotState representing end effector Pose
        None
            None type object

        """
        # Construct stamped pose for IK computation
        start_pose_stamped = PoseStamped()
        start_pose_stamped.pose = start_pose
        start_pose_stamped.header.stamp = self.node.get_clock().now().to_msg()
        start_pose_stamped.header.frame_id = 'base'

        # Compute IK
        ik_result = await self.fr_robot_state.compute_ik(
            start_pose_stamped,
            ik_link_name='fer_hand_tcp',
            group_name='fer_manipulator',
            joint_state=None)

        # Fallback if IK fails
        if ik_result is None or ik_result.error_code.val != 1:
            self.node.get_logger().info(
                f'ik failed to find solution from \
                    start pose: {start_pose}')
            return None

        # Return RobotState constructed from IK solution
        plan_start = RobotState()
        plan_start.joint_state = ik_result.solution.joint_state
        return plan_start

    # Methods to plan various paths

    async def plan_path_joint(self,  goal_joint: dict[str, float],
                              start_joint: Optional[dict[str, float]] = None,
                              save: bool = True,
                              execute: bool = False,
                              path_name: Optional[str] = None,
                              group_name: str = 'fer_manipulator'
                              ) -> MotionPlanResponse:
        """
        Plan a robot path in joint space from a start configuration to a \
        goal configuration.

        This asynchronous method calculates a joint-space path for the
        specified robot arm group. If a start configuration is not provided,
        the robot's current joint positions are used as the starting point.
        The user can also specify if they want to execute the path or
        save the path. If the path fails to plan or fails to execute,
        None is returned.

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

        Returns
        -------
        MotionPlanResponse | None
            An object containing the results of the motion plan request,
            including success status, plan details, and trajectory points
            if a valid plan is found, otherwise `None`.

        Notes
        -----
        A None type object typically means the required goal space is
        unreachable.

        """
        motion_plan_request = MotionPlanRequest()
        # construct the workspace
        motion_plan_request.workspace_parameters = WorkspaceParameters(
            frame_id='base',
            min_corner=Vector3(x=-1.0, y=-1.0, z=-1.0),
            max_corner=Vector3(x=1.0, y=1.0, z=1.0)
        )
        # set start joint states
        if start_joint is not None:
            # unpack the dictionary to set start states
            joint_names = []
            joint_vals = []
            for joint_name, joint_val in start_joint.items():
                joint_names.append(joint_name)
                joint_vals.append(joint_val)
            # construct joint states
            start_joint_state = JointState()
            start_joint_state.header.stamp = (self.node.get_clock().now()
                                              .to_msg())
            start_joint_state.header.frame_id = 'base'
            start_joint_state.name = joint_names
            start_joint_state.position = joint_vals
            # construct robot state from joint states
            plan_start = RobotState()
            plan_start.joint_state = start_joint_state
            motion_plan_request.start_state = plan_start

        # otherwise, leave field blank and Moveit will auto populate it

        # set goal joint states
        j_constraints = []
        for joint_name, goal_joint_val in goal_joint.items():
            j_constraint = JointConstraint(joint_name=joint_name,
                                           position=goal_joint_val,
                                           tolerance_above=0.01,
                                           tolerance_below=0.01,
                                           weight=1.0)
            j_constraints.append(j_constraint)
        goal_joint_constraints = [Constraints(name='',
                                  joint_constraints=j_constraints)]
        motion_plan_request.goal_constraints = goal_joint_constraints
        # set extra fields
        motion_plan_request.pipeline_id = 'ompl'
        motion_plan_request.planner_id = ''
        motion_plan_request.group_name = group_name
        motion_plan_request.num_planning_attempts = 10
        motion_plan_request.allowed_planning_time = 5.0
        motion_plan_request.max_velocity_scaling_factor = 0.1
        motion_plan_request.max_acceleration_scaling_factor = 0.1
        # update attached collision objects
        attached_collision_objs = self.fr_planning_scene.attached_objects
        attached_collision_object_list = list(attached_collision_objs.values())
        (motion_plan_request.start_state.
         attached_collision_objects) = attached_collision_object_list
        # plan the path
        goal_msg = MoveGroup.Goal()
        goal_msg.request = motion_plan_request
        # update the collision objects
        collision_objs = self.fr_planning_scene.objects
        collision_object_list = list(collision_objs.values())
        (goal_msg.planning_options.planning_scene_diff.world.
         collision_objects) = collision_object_list
        goal_msg.planning_options.plan_only = not execute
        goal_handle = await self.plan_client.send_goal_async(goal_msg)
        result = await goal_handle.get_result_async()

        if result.result.error_code.val != MoveItErrorCodes.SUCCESS:
            self.node.get_logger().error(
                f"[plan_path_joint] Planning failed with error code: "
                f"{result.result.error_code.val}"
            )
        # save the path
        if save and path_name is not None:
            self.save_plan(result.result, path_name)

        return result.result

    async def plan_path_pose(self, goal_pose: Pose,
                             start_pose: Optional[Pose] = None,
                             save: bool = True,
                             execute: bool = False,
                             path_name: Optional[str] = None,
                             group_name: str = 'fer_manipulator'
                             ) -> MotionPlanResponse | None:
        """
        Plan a robot path in Cartesian (pose) space from a start pose \
        to a goal pose.

        This asynchronous method calculates a Cartesian path for the specified
        robot arm group. If a start pose is not provided, the robot's
        current end-effector pose is used as the starting point. The user
        has the option to execute the path or save the path.

        Parameters
        ----------
        goal_pose : geometry_msgs/msg/Pose
            The target end-effector pose. Specifying only position will
            constrain the solver on position, but not orientation. Similar
            for orientation.
        start_pose : Optional[geometry_msgs/Pose], optional
            The starting end-effector pose. If `None` (default), the robot's
            current end-effector pose is used as the start. Note, IK will
            be used to determine the starting joint state.
        save : bool, optional
            If `True` (default), the planned path is saved internally.
        execute : bool, optional
            If `True` (default is `False`), the generated path is executed by
            the robot immediately after a successful plan is found.
        path_name : Optional[str], optional
            A name to assign to the saved path. If None, no path will be
            saved regardless of save parameter value.
        group_name : str, optional
            The name of the move group or robot arm to use for planning
            (default is 'fer_manipulator').

        Returns
        -------
        MotionPlanResponse | None
            An object containing the results of the motion plan request
            if a valid plan is found, otherwise `None`.

        """
        motion_plan_request = MotionPlanRequest()
        # construct the workspace
        motion_plan_request.workspace_parameters = WorkspaceParameters(
            frame_id='base',
            min_corner=Vector3(x=-1.0, y=-1.0, z=-1.0),
            max_corner=Vector3(x=1.0, y=1.0, z=1.0)
        )

        # check whether pose has position/orientation

        pos_supplied = (goal_pose.position.x == 0.0 and
                        goal_pose.position.y == 0.0 and
                        goal_pose.position.z == 0.0)
        orientation_supplied = (goal_pose.orientation.x == 0.0 and
                                goal_pose.orientation.y == 0.0 and
                                goal_pose.orientation.z == 0.0 and
                                goal_pose.orientation.w == 1.0)
        constraint = Constraints()
        constraint.name = ''
        # set goal pose
        if not pos_supplied:
            pos_c = PositionConstraint()
            pos_c.header.frame_id = 'base'
            pos_c.link_name = 'fer_hand_tcp'
            pos_c.target_point_offset = Vector3(x=0.0, y=0.0, z=0.0)
            sphere = SolidPrimitive()
            sphere.type = SolidPrimitive.SPHERE
            sphere.dimensions = [0.01]
            pos_c.constraint_region = BoundingVolume(
                primitives=[sphere],
                primitive_poses=[Pose(position=goal_pose.position)]
            )
            pos_c.weight = 1.0
            constraint.position_constraints = [pos_c]

        if not orientation_supplied:
            o_c = OrientationConstraint()
            o_c.header.frame_id = 'base'
            o_c.header.stamp = self.node.get_clock().now().to_msg()
            o_c.link_name = 'fer_hand_tcp'
            o_c.orientation = goal_pose.orientation
            o_c.absolute_x_axis_tolerance = 0.01
            o_c.absolute_y_axis_tolerance = 0.01
            o_c.absolute_z_axis_tolerance = 0.01
            constraint.orientation_constraints = [o_c]
        motion_plan_request.goal_constraints = [constraint]

        if start_pose is not None:
            # use RobotState to get starting joint angles
            plan_start = await self._get_start_state_from_pose(start_pose)
            if plan_start is None:
                return None
            motion_plan_request.start_state = plan_start

        # if start pose is not passed, moveit will populate it automatically

        # set optional planning parameters
        motion_plan_request.pipeline_id = 'ompl'
        motion_plan_request.planner_id = ''
        motion_plan_request.group_name = group_name
        motion_plan_request.num_planning_attempts = 20
        motion_plan_request.allowed_planning_time = 8.0
        motion_plan_request.max_velocity_scaling_factor = 0.1
        motion_plan_request.max_acceleration_scaling_factor = 0.1
        # update attached collision objects
        attached_collision_objs = self.fr_planning_scene.attached_objects
        attached_collision_object_list = list(attached_collision_objs.values())
        (motion_plan_request.start_state.
         attached_collision_objects) = attached_collision_object_list
        # plan the path
        goal_msg = MoveGroup.Goal()
        goal_msg.request = motion_plan_request
        # update the collision objects
        collision_objs = self.fr_planning_scene.objects
        collision_object_list = list(collision_objs.values())
        (goal_msg.planning_options.planning_scene_diff.world.
         collision_objects) = collision_object_list
        goal_msg.planning_options.plan_only = not execute
        goal_handle = await self.plan_client.send_goal_async(goal_msg)
        result = await goal_handle.get_result_async()

        if result.result.error_code.val != MoveItErrorCodes.SUCCESS:
            self.node.get_logger().error(
                f"[plan_path_pose] Planning failed with error code: "
                f"{result.result.error_code.val}"
            )
        # save the path
        if save and path_name is not None:
            self.save_plan(result.result, path_name)

        return result.result

    async def plan_cartesian_path(self,
                                  goal_pose: Pose,
                                  start_pose: Optional[Pose] = None,
                                  save: bool = True,
                                  execute: bool = False,
                                  path_name: Optional[str] = None,
                                  group_name: str = 'fer_manipulator',
                                  avoid_collision: bool = True,
                                  ):
        """
        Plan a Cartesian path to a target pose.

        This asynchronous method computes a direct, straight-line movement path
        for the end-effector from a start pose to a goal pose while attempting
        to adhere strictly to the Cartesian space path. The user can optionally
        specify if they want to execute or save the path.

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
            Fill this in later

        """
        if start_pose is None:
            start_pose_stamped = await self.fr_robot_state.end_effector_pose()
            start_pose = start_pose_stamped.pose

        # construct request to the service
        waypoints = [start_pose, goal_pose]
        request = GetCartesianPath.Request()
        request.header.frame_id = 'base'
        request.link_name = 'fer_hand_tcp'
        request.waypoints = waypoints
        request.max_step = 0.1
        request.max_velocity_scaling_factor = 0.1
        request.max_acceleration_scaling_factor = 0.1
        request.group_name = group_name
        request.avoid_collisions = avoid_collision
        # get cartesian path
        response = await self.cart_client.call_async(request)

        if save and path_name is not None:
            self.save_plan(response, path_name)

        if execute:
            goal_handle = ExecuteTrajectory.Goal()
            goal_handle.trajectory = response.solution
            goal_handle = await self.execute_client.send_goal_async(
                goal_handle)
            result = await goal_handle.get_result_async()
            return result.result
        return response

    async def plan_path_named_pose(self, start_pose: Pose | None,
                                   configuration_path: str,
                                   configuration_name: str, save: bool = True,
                                   execute: bool = False
                                   ) -> MotionPlanResponse | None:
        """
        Plan a robot path in from a start pose to a specified configuration.

        This asynchronous method plans a path from a start pose to named
        pose specified in a yaml file. The pose in the yaml file can either
        be a dictionary of joint angles or a dictionary specifying the pose.
        The user can also save or execute the path.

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

        Returns
        -------
        MotionPlanResponse | None
            An object containing the results of the motion plan request
            if a valid plan is found, otherwise `None`.

        """
        with open(configuration_path, 'r') as f:
            params = yaml.safe_load(f)

        if configuration_name not in params:
            raise ValueError(f"Config '{configuration_name}' not found \
                             in {configuration_path}")

        # determine if this is a joint based or pose based configuration
        config_entry = params[configuration_name]
        path_type = config_entry.get('type')
        # use joint planner if end configuration is joint configuration
        if path_type == 'joint':
            goal_joint = config_entry['joints']
            if start_pose is None:
                start_joint = None
            else:
                start_state = await self._get_start_state_from_pose(start_pose)
                # invalid starting pose, return None
                if start_state is None:
                    return None
                # plan path with valid starting pose
                start_joint = dict(zip(start_state.joint_state.name,
                                       start_state.joint_state.position))
            plan_result = await self.plan_path_joint(goal_joint, start_joint,
                                                     save, execute)
        # use pose planner if end configuration is pose
        elif path_type == 'pose':
            goal_pose = Pose()
            goal_pose.position.x = config_entry['pose']['position']['x']
            goal_pose.position.y = config_entry['pose']['position']['y']
            goal_pose.position.z = config_entry['pose']['position']['z']
            goal_pose.orientation.x = config_entry['pose']['orientation']['x']
            goal_pose.orientation.y = config_entry['pose']['orientation']['y']
            goal_pose.orientation.z = config_entry['pose']['orientation']['z']
            goal_pose.orientation.w = config_entry['pose']['orientation']['w']

            plan_result = await self.plan_path_pose(goal_pose, start_pose,
                                                    save, execute)

        return plan_result

    # Methods to save and inspect a plan

    def save_plan(self, plan_request: MotionPlanResponse |
                  GetCartesianPath_Response, file_name: str
                  ) -> None:
        """
        Save a generated motion plan or Cartesian path response to a file.

        Parameters
        ----------
        plan_request : MotionPlanResponse | GetCartesianPath_Response
            The object containing the planned trajectory and response data
            returned from a planning service call.
        file_name : str
            The name of the file where the plan should be saved. Do not
            specify any extensions, as the file will be saved as a .pkl file.

        Returns
        -------
        None
            This function saves the file as a side effect and does not
            return anything.

        """
        file_path = Path(f'{file_name}.pkl')
        with open(file_path, 'wb') as file:
            pickle.dump(plan_request, file)

    def inspect_plan(self, file_name: str) -> None:
        """
        Load and logs details about a previously saved motion plan from a \
        file.

        This function reads a serialized motion plan file and logs
        the output to the node associated with this function.

        Parameters
        ----------
        file_name : str
            The name or path of the file containing the saved motion plan. This
            must be a .pkl file.

        Returns
        -------
        None
            This function performs an inspection/print operation as a side
            effect and does not return a value.

        """
        # load pickle file containing the plan
        with open(file_name, 'rb') as f:
            plan = pickle.load(f)
        # print out the results to a log
        if isinstance(plan, MotionPlanResponse):
            self.node.get_logger().info(f'Error code: {plan.error_code}')
            self.node.get_logger().info(f'Start state: {plan.trajectory_start}')
            self.node.get_logger().info(f'Planned trajectory: {plan.trajectory}')
        elif isinstance(plan, GetCartesianPath_Response):
            self.node.get_logger().info(f'fraction: {plan.fraction}')
            self.node.get_logger().info(f'start_state: {plan.start_state}')
            self.node.get_logger().info(f'trajectory: {plan.solution}')
            self.node.get_logger().info(f'errror code: {plan.error_code}')

    def save_configuration(self, config_file: str, config_name: str,
                           config_data: dict | Pose
                           ) -> None:
        """
        Save a specific robot configuration (joint dict or pose) to a \
        configuration file.

        This function updates or adds a named configuration entry within a
        specified configuration file (YAML) with the provided configuration
        data.

        Parameters
        ----------
        config_file : str
            The path to the configuration file where the data will be saved.
        config_name : str
            A unique identifier (name) for the configuration being saved.
        config_data : dict | geometry_msgs/msg/Pose
            The actual configuration data, which can be a dictionary of
            joint names/values or a single Pose object.

        Returns
        -------
        None
            This function saves the data as a side effect and does
            not return anything.

        """
        config_path = Path(config_file)
        # open the configuration file
        if config_path.exists():
            with open(config_path, 'r') as f:
                all_configs = yaml.safe_load(f) or {}
        else:
            all_configs = {}
        # extract configuration data
        if isinstance(config_data, Pose):
            configuration = {
                'type': 'pose',
                'pose': {
                    'position': {
                        'x': config_data.position.x,
                        'y': config_data.position.y,
                        'z': config_data.position.z
                    },
                    'orientation': {
                        'x': config_data.orientation.x,
                        'y': config_data.orientation.y,
                        'z': config_data.orientation.z,
                        'w': config_data.orientation.w
                    }

                }
            }
        else:
            configuration = {
                'type': 'joint',
                'joints': config_data
            }

        all_configs[config_name] = configuration
        # write new data to the file
        with open(config_path, 'w') as f:
            yaml.safe_dump(all_configs, f)
    
    async def move_gripper(self, width: float, speed: float = 0.1
                           ) -> MoveItErrorCodes:
        goal_msg = Move.Goal()
        goal_msg.width = width
        goal_msg.speed = speed
        result = await self.gripper_client.send_goal_async(goal_msg)
        return result

    async def set_gripper(self, gripper_state: str) -> MoveItErrorCodes:
        """
        Set the state of the robotic gripper to open or closed.

        Parameters
        ----------
        gripper_state : str
            The desired state of the gripper. Expected values are "open" \
            or "closed".

        Returns
        -------
        MoveItErrorCodes
            An enum indicating the success or failure of the gripper operation.

        """
        while self.fr_robot_state.current_joint_state is None:
            pass

        current_state = self.fr_robot_state.current_joint_state
        joint_names = ['fer_finger_joint1', 'fer_finger_joint2']
        # get the starting joint position
        current_positions = [current_state.position[current_state.name.index(j)]
                             for j in joint_names]

        if gripper_state == 'open':
            goal = 0.03
        elif gripper_state == 'close':
            goal = 0.01
        else:
            self.node.get_logger().warn(f'unknown command {gripper_state}')
            return MoveItErrorCodes(val=MoveItErrorCodes.FAILURE)

        traj = RobotTrajectory()
        traj.joint_trajectory.joint_names = joint_names

        # generate gripper trajectory itself
        duration_sec = 1.0
        num_points = 10
        positions = np.linspace(current_positions[0], goal, num_points)
        vel = 0.02
        acceleration = 0
        # generate gripper trajectory based on interpolated finger positions
        traj_points = []
        for i in range(num_points):
            traj_points.append(
                JointTrajectoryPoint(
                    # ensure gripper moves symmetrically
                    positions=[positions[i], positions[i]],
                    velocities=[vel, vel],
                    accelerations=[acceleration, acceleration],
                    time_from_start=Duration(sec=0,
                                             nanosec=int((duration_sec/num_points) * i * 1e9))
                )
            )
        traj.joint_trajectory.points = traj_points
        result = await self.execute_trajectory(traj)
        return result

    async def execute_trajectory(self, traj: RobotTrajectory
                                 ) -> MoveItErrorCodes:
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
        self.execute_client.wait_for_server()
        goal = ExecuteTrajectory.Goal()
        goal.trajectory = traj
        goal_handle = await self.execute_client.send_goal_async(goal)
        result = await goal_handle.get_result_async()
        return result.result
    
    def _on_gripper_feedback(self, feedback_msg):
            """Detect when width stops changing, then cancel move."""
            if not self._adaptive_active:
                return

            width = feedback_msg.feedback.width
            now = time.time()

            if self._last_width is None:
                self._last_width, self._last_time = width, now
                return

            # check if still changing
            if abs(width - self._last_width) > 1e-4:
                self._last_width, self._last_time = width, now
                return

            # stable for >0.4s → stop
            if (now - self._last_time) > 0.4:
                self.node.get_logger().info("[Gripper] Contact detected — stopping.")
                self._adaptive_active = False
                if self._active_handle:
                    self._active_handle.cancel_goal_async()
            
      
    async def set_gripper_franka(self, width: float = 0.0,
                                speed: float = 0.05,
                                adaptive_stop: bool = True):
        """
        Adaptive close: if width==0 and adaptive_stop=True, the gripper closes
        until the measured width stops changing, then auto-stops.
        """
        goal = Move.Goal()
        goal.width = width
        goal.speed = speed

        # reset state
        self._adaptive_active = adaptive_stop and (width == 0.0)
        self._last_width = None
        self._last_time = None

        self.node.get_logger().info(
            f"[Gripper] Sending goal (width={width:.3f}, speed={speed:.3f}, adaptive={self._adaptive_active})"
        )

        goal_handle = await self.gripper_client.send_goal_async(
            goal, feedback_callback=self._on_gripper_feedback
        )
        self._active_handle = goal_handle

        # wait for the action to complete or be cancelled
        result = await goal_handle.get_result_async()
        self.node.get_logger().info(f"[Gripper] Result: {result.status}")
        self._adaptive_active = False
        self._active_handle = None
        return result   
