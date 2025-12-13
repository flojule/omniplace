# ME450 Embedded Systems - omni_place
Authors: Aravind, Saif, Rob, Florian


## Project Overview

This project used a Franka robot arm and an Intel RealSense camera to identify objects and match them to their corresponding targets. The physical setup includes a Franka arm, a RealSense camera, an ArUco tag mounted 0.3 m from the center of the robot’s base, and a white table holding a set of squares, rectangles, and cylinders. The RealSense camera detects the shapes on the table, classifies them, and determines the correct object–target pairings. Each target is a flat cross-section of an object.

The robot performs all pick-and-place actions using MoveIt 2 through the custom MoveIt API developed in Homework 3. It continues picking and placing objects until no targets remain. The system is robust to changes—objects or targets can be moved during operation, and the robot will still place each object correctly.

## Quickstart

The following commands detail how to run the robot in simulation and in real life. You can use rqt if you want to see all of the topics, tf trees, and more details 
about the topics as they run. Alternatively, you can directly call the service to start. Both commands are listed below. 

### Prerequisites

1. setup a workspace on your computer with the src folder
2. clone this workspace into the src folder (this also includes all the neccessary Moveit API codes)
3. build this workspace
4. setup, build, and source the franka_ws on your computer (neccessary for simulation, not for running on real robot)
5. install ultralytics (`pip install -U ultralytics`)


### Simulation:

1. To launch the simulation, run the following commands:

    `ros2 launch omni_place robot.launch.xml`
    `ros2 launch omni_place yolo.launch.xml`
    `rqt`

2. To start picking up objects, run the service call:

    `/Awesome_pick`

3. Alternatively, you can ignore rqt and run this command:
    `ros2 service call /Awesome_pick std_srvs/srv/Trigger {}`


### Real world:

1. SSH onto the robot station and run the command:

    `ros2 launch franka_fer_moveit_config real.launch.py use_rviz:=false robot_ip:=panda0.robot`

2. On your computer, run the commands:

    `ros2 launch omni_place robot.launch.xml sim:=False`
    `ros2 launch omni_place yolo.launch.xml`
    `rqt`

3. To start picking up objects, run the service call:

    `/Awesome_pick`

4. Alternatively, you can ignore rqt and run this command:
    `ros2 service call /Awesome_pick std_srvs/srv/Trigger {}`

## Videos - task demonstration

Here is a video of the robot in the real world performing the task:

https://github.com/user-attachments/assets/72e551f8-d38d-4145-9d71-8c83cbf5930c

Here is a video of rviz screen and yolo model running during a sample scan. In the video, you can see the yolo detections 
overlaid on the image frame. You can also see the corresponding objects displayed in rviz and the robot start to move to one of 
the objects. 

[Screencast from 2025-12-11 16-18-55.webm](https://github.com/user-attachments/assets/89b4f510-6c9b-4660-878d-9544b9f20743)

## Nodes and LaunchFiles

### Nodes

grasp_node: This is the main node for our project. It does all of the yolo detections, proccess the images, finds objects and targets. It also
plans the paths and executes the path. It uses the Moveit API that we previously developed.

calibration_node: This node calibrates the camera uses an aruco tag and publishes the static transform. 

### Launch files

robot.launch.xml: In simulation, this start all the fake ros2 controllers and displays the franka robot in rviz. On the real robot, it starts rviz
and displays the real robot's position. 

yolo.launch.xml: This launches the calibration_node, grasp_node, and starts the real_sense camera node. 


## System Architecture

### Architecture Description 

The system architecture consists of four primary components: the calibration module, the perception pipeline, the motion-planning interface, and the task-execution module. 

####  Calibration Module

The camera_calibration node initializes the system by publishing the required coordinate transforms. Specifically, it computes and broadcasts the transforms from the camera to the ArUco tag and from the ArUco tag to the robot base. This allows us to convert images obtained by the camera to coordinates in the base frame of the robot, allowing the robot plan paths to them. 

#### Perception Pipeline (yolo.py)

Perception is handled by the YOLODetector class, which processes real-time camera streams to detect and localize objects in the workspace. The detector extracts bounding boxes for each detection and computes the corresponding center position, dimensions, and orientation using helper functions provided in actual_pose. Detected objects are then categorized as either objects or targets based on height measurements.

To improve reliability and robustness, detections are aggregated across multiple frames, and object identities are tracked by matching detections with similar centers, shapes, sizes, and angles. Detections that fail to appear in a sufficient number of frames within the scanning window are discarded as noise. This pipeline produces a stable and accurate set of object and target poses for the task execution module. 

#### Motion Planning Interface (MoveIt API)

Motion planning is facilitated by a custom interface built on top of MoveIt 2. This interface consists of four modules—robot_state.py, MotionPlanner.py, planning_scene.py, and Interface.py.

robot_state.py and MotionPlanner.py provide convenient wrappers around core MoveIt functionalities, making it easier to query robot states and generate motion plans.

planning_scene.py manages collision objects in the environment by adding and removing them from the MoveIt planning scene.

Interface.py acts as the unified entry point for motion commands, exposing functions to plan to specific poses or joint configurations, as well as to open and close the gripper.


#### Task Execution (run.py)

The run.py script coordinates the full pick-and-place task. When the /Awesome_pick service is invoked, the robot first moves to a designated home position. The calibration module is then used to establish the transforms between the robot base, the ArUco marker, and the camera.

After calibration, the YOLODetector performs a workspace scan to identify all objects and targets. The resulting entities are added to both RViz and the planning scene. Target–object matching is performed by pairing each target with the object of the same shape and closest size.

The robot then executes pick-and-place operations one pair at a time. For each pair, it plans a trajectory to grasp the object and then place it in the corresponding target location. Following each attempt, the robot returns to the home position and performs a new scan. This repeated scanning allows the system to correct for disturbances, such as objects or targets being moved during execution or failed grasps. Because YOLO detections do not maintain a fixed ordering, the robot may not revisit the same target immediately, but all targets are eventually processed.

Once no targets remain, the robot returns to the home position and the task concludes.

### TF tree

![tf frames](tf_frames.svg)

### rqt graph 

![rqt graph](rqt_graph.svg)

## Videos - special features

In the system architecture, we described how the robot can recover from failed grasps or moving targets. The videos below show examples of this behavoir. 



[Screencast from 2025-12-13 03-38-00.webm](https://github.com/user-attachments/assets/35551528-a3e2-4ae0-b3f3-4d4b3e03df85)




https://github.com/user-attachments/assets/42081b27-d563-4cf3-99f5-39d5dbd42d13











