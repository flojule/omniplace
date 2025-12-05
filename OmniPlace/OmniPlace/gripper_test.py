import rclpy
from rclpy.node import Node
from std_srvs.srv import Trigger

from OmniPlace.Interface import MotionPlanningInterface


class GripperTestNode(Node):
    def __init__(self):
        super().__init__("gripper_test_node")
        self.mpi = MotionPlanningInterface(self)

        self.open_srv = self.create_service(Trigger, "gripper_open", self.open_cb)
        self.close_srv = self.create_service(Trigger, "gripper_close", self.close_cb)

    async def open_cb(self, request, response):
        result = await self.mpi.set_gripper_franka(
            width=0.06, speed=0.05, adaptive_stop=False
        )
        response.success = result == 0
        response.message = "Open OK" if result == 0 else f"Open failed ({result})"
        return response

    async def close_cb(self, request, response):
        result = await self.mpi.set_gripper_franka(
            width=0.001, speed=0.05, adaptive_stop=True
        )
        response.success = result == 0
        response.message = "Close OK" if result == 0 else f"Close failed ({result})"
        return response


def main(args=None):
    rclpy.init(args=args)
    node = GripperTestNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
