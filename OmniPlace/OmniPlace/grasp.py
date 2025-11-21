"""Integration Script"""

from rclpy.node import Node
from OmniPlace.Yolo_s import YoloDetector, YOLO_STATE
from enum import Enum, auto
from OmniPlace.planning_scene import PlanningScene
from geometry_msgs.msg import Pose

class TASK_STATE(Enum):
    IDLE = auto()
    SCAN = auto()
    WAIT_FOR_USER = auto()
    EXECUTE = auto()
    RESCAN = auto()
    DONE = auto()

class GraspObject(Node):

    def __init__(self):
        super().__init__('yolo_detector')
        self.create_timer(1/00, self.timer_callback)
        self.task_state = TASK_STATE.IDLE
        self.objects = []
        self.targets = []

        self.yolo = YoloDetector()

        self.planning_scene = PlanningScene(self)
        
        self.create_timer(1/100, self.timer_callback)

    def timer_callback(self):
        
        if self.task_state == TASK_STATE.IDLE:
            self.get_logger().info('waiting for user input')
        
        if self.task_state == TASK_STATE.SCAN:
            self.yolo.start_scan()
        
        if self.yolo.yolo_state == YOLO_STATE.SCAN_COMPLETE:
            self.task_state = TASK_STATE.EXECUTE
        
        # now we have to do one pick and place
        if self.task_state == TASK_STATE.EXECUTE:
            self.get_logger().info('executing pick and place for object')
            self.update_objects()
            self.populate_planning_scene()
            self.execute_task()
            
    def update_objects(self):
        
        scan_items = []
        # get all items from scan into a single list
        for scan_frame in self.yolo.buffer:
            scan_items.extend(scan_frame)
        
        if scan_items == []:
            self.yolo.clear_buffer()
            self.task_state = TASK_STATE.SCAN
            return
        
        scan_groups = []

        for item in scan_items:

            for group in scan_groups


        self.yolo.clear_buffer()
        

    def populate_planning_scene(self):
        pass

    def execute_task():
        pass

        