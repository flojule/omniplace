sim:

ros2 launch OmniPlace robot.launch.xml
ros2 launch OmniPlace yolo.launch.xml 
rqt
    /pick


real:

ros2 launch OmniPlace robot.launch.xml sim:=False
ros2 launch OmniPlace yolo.launch.xml 
rqt
    /pick