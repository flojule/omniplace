sim:

ros2 launch OmniPlace robot.launch.xml
ros2 launch OmniPlace yolo.launch.xml 
rqt
    /pick


real:

ssh
franka
robotics!
ros2 launch franka_fer_moveit_config real.launch.py use_rviz:=false robot_ip:=panda0.robot

ros2 launch OmniPlace robot.launch.xml sim:=False
ros2 launch OmniPlace yolo.launch.xml 
rqt
    /pick