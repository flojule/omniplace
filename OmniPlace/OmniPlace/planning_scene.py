"""Planning scene module."""

from geometry_msgs.msg import Pose

from moveit_msgs.msg import AttachedCollisionObject, CollisionObject

from rclpy.node import Node

from shape_msgs.msg import SolidPrimitive

import yaml


class PlanningScene:
    """Planning scene class."""

    def __init__(self, node: Node):
        """
        Initialize PlanningScene.

        Args:
        ----
        node (Node): ROS2 node that owns this planning scene.

        """
        self.node = node
        self.objects = {}
        self.attached_objects = {}

        # publishers
        self.objects_publisher = self.node.create_publisher(
            CollisionObject,
            'collision_object', 10)
        self.attached_objects_publisher = self.node.create_publisher(
            AttachedCollisionObject,
            'attached_collision_object', 10)

    def add_box(self, name: str, pose: Pose, dimensions: list[float]):
        """
        Add a box to the planning scene.

        Args:
        ----
        name (str): Name of the box.
        pose (Pose): Pose of the box.
        dimensions (list of float): Dimensions of the box [x, y, z].

        """
        box = SolidPrimitive()
        box.type = SolidPrimitive.BOX
        box.dimensions = dimensions

        new_co = CollisionObject()
        new_co.id = name
        new_co.header.frame_id = 'base'
        new_co.primitives.append(box)
        new_co.primitive_poses.append(pose)
        new_co.operation = CollisionObject.ADD
        self.objects_publisher.publish(new_co)

        self.objects[name] = new_co  # update dict
        self.node.get_logger().info(f'Added {name} to planning scene.')

    def remove_box(self, name: str):
        """
        Remove box from the planning scene.

        Args:
        ----
        name (str): Name of the box.

        """
        remove_co = CollisionObject()
        remove_co.id = name
        remove_co.operation = CollisionObject.REMOVE
        self.objects_publisher.publish(remove_co)

        del self.objects[name]  # update dict
        self.node.get_logger().info(f'Removed {name} from planning scene.')

    def attach_object(self, name: str):
        """
        Attach an object to a link.

        Args:
        ----
        name (str): Name of the object.

        """
        box_object = self.objects[name]

        # add to AttachedCollisionObject
        attached_object = AttachedCollisionObject()
        attached_object.link_name = 'fer_hand_tcp'
        attached_object.object = box_object
        attached_object.touch_links = ['fer_hand',
                                       'fer_leftfinger',
                                       'fer_rightfinger']
        attached_object.object.operation = CollisionObject.ADD

        # remove from CollisionObject
        removed_object = CollisionObject()
        removed_object.id = name
        removed_object.operation = CollisionObject.REMOVE

        # publish
        self.attached_objects_publisher.publish(attached_object)
        self.objects_publisher.publish(removed_object)

        # update dicts
        self.attached_objects[name] = attached_object
        del self.objects[name]
        self.node.get_logger().info(f'Attached {name} to end-effector.')

    def detach_object(self, name: str):
        """
        Detach an object from a link.

        Args:
        ----
        name (str): Name of the object.

        """
        attached_object = self.attached_objects[name]

        # add to CollisionObject
        box_object = attached_object.object
        box_object.operation = CollisionObject.ADD

        # remove from AttachedCollisionObject
        removed_object = AttachedCollisionObject()
        removed_object.object.id = name
        removed_object.object.operation = CollisionObject.REMOVE

        # publish
        self.objects_publisher.publish(box_object)
        self.attached_objects_publisher.publish(removed_object)

        # update dicts
        self.objects[name] = box_object
        del self.attached_objects[name]
        self.node.get_logger().info(f'Detached {name} from end-effector.')

    def load_planning_scene(self, scene_path: str):
        """
        Load a planning scene from a yaml file.

        Args:
        ----
        scene_path (str): Path to the yaml file.

        """
        with open(scene_path, 'r') as file:
            scene_yaml = yaml.safe_load(file)
            for box in scene_yaml.get('boxes', []):
                name = box['name']
                pose_ = box['pose']
                pose = Pose()
                pose.position.x = pose_['position']['x']
                pose.position.y = pose_['position']['y']
                pose.position.z = pose_['position']['z']
                pose.orientation.x = pose_['orientation']['x']
                pose.orientation.y = pose_['orientation']['y']
                pose.orientation.z = pose_['orientation']['z']
                pose.orientation.w = pose_['orientation']['w']
                dim_ = box['dimensions']
                dimensions = [dim_['x'], dim_['y'], dim_['z']]
                self.add_box(name, pose, dimensions)
