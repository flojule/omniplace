# ME450 Embedded Systems - Final project
Authors: Aravind, Saif, Rob, Florian

## Quickstart

Here is a video of the robot in the real world performing the task:

https://github.com/user-attachments/assets/72e551f8-d38d-4145-9d71-8c83cbf5930c


[Screencast from 2025-12-11 16-18-55.webm](https://github.com/user-attachments/assets/89b4f510-6c9b-4660-878d-9544b9f20743)



## Simulation:

1. To launch the simulation, run the following commands:

    `ros2 launch OmniPlace robot.launch.xml`
    `ros2 launch OmniPlace yolo.launch.xml`
    `rqt`

2. To start picking up objects, run the service call:

    `/pick`


## Real world:

1. SSH onto the robot station and run the command:

    `ros2 launch franka_fer_moveit_config real.launch.py use_rviz:=false robot_ip:=panda0.robot`

2. On your computer, run the commands:

    `ros2 launch OmniPlace robot.launch.xml sim:=False`
    `ros2 launch OmniPlace yolo.launch.xml`
    `rqt`

3. To start picking up objects, run the service call:

    `/pick`
