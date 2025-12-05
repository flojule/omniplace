"""Planning scene module."""

from geometry_msgs.msg import Pose

from moveit_msgs.msg import (
    PlanningScene as PS_msg, AttachedCollisionObject, CollisionObject, ObjectColor, AllowedCollisionMatrix)

from rclpy.node import Node

from shape_msgs.msg import SolidPrimitive

import yaml

from visualization_msgs.msg import MarkerArray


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
        self.targets = {}
        self.attached_objects = {}

        self.constants = {}  # invariant objects

        # publishers
        self.objects_publisher = self.node.create_publisher(
            CollisionObject,
            'collision_object', 10)
        self.attached_objects_publisher = self.node.create_publisher(
            AttachedCollisionObject,
            'attached_collision_object', 10)
        self.scene_publisher = self.node.create_publisher(
            PS_msg,
            'planning_scene', 10)

        # subscribe to yolo detections to add/remove objects
        # self.get_objects = self.node.create_subscription(
        #     MarkerArray, 'yolo/markers', self.objects_callback, 10)

    def add_box(self, name: str, pose: Pose, dimensions: list[float],
                is_constant: bool = False):
        """
        Add a box to the planning scene.

        Args:
        ----
        name (str): Name of the box.
        pose (Pose): Pose of the box.
        dimensions (list of float): Dimensions of the box [x, y, z].

        """
        ps = PS_msg()
        ps.is_diff = True

        box = SolidPrimitive()
        box.type = SolidPrimitive.BOX
        box.dimensions = dimensions

        new_co = CollisionObject()
        new_co.id = name
        new_co.header.frame_id = 'base'
        new_co.primitives.append(box)
        new_co.primitive_poses.append(pose)
        new_co.operation = CollisionObject.ADD

        # add color
        color = ObjectColor()
        color.id = name
        if 'target' in name:
            color.color.r = 1.0
            color.color.g = 0.0
            color.color.b = 1.0
            color.color.a = 0.8
        elif 'object' in name:
            color.color.r = 0.0
            color.color.g = 0.0
            color.color.b = 1.0
            color.color.a = 0.8
        elif is_constant:
            color.color.r = 0.0
            color.color.g = 1.0
            color.color.b = 0.0
            color.color.a = 0.8
        else:
            color.color.r = 1.0
            color.color.g = 1.0
            color.color.b = 0.0
            color.color.a = 0.8

        if is_constant:
            self.constants[name] = new_co
        elif 'target' in name:
            self.targets[name] = new_co
        else:
            self.objects[name] = new_co

        ps.object_colors.append(color)
        ps.world.collision_objects.append(new_co)
        self.scene_publisher.publish(ps)

        self.node.get_logger().info(f'Added {name} to planning scene.')

    def remove_box(self, name: str):
        """
        Remove box from the planning scene.

        Args:
        ----
        name (str): Name of the box.

        """
        if name in self.attached_objects:
            self.detach_object(name)

        ps = PS_msg()
        ps.is_diff = True

        remove_co = CollisionObject()
        remove_co.id = name
        remove_co.operation = CollisionObject.REMOVE
        ps.world.collision_objects.append(remove_co)
        self.scene_publisher.publish(ps)

        if name in self.targets:
            del self.targets[name]
        else:
            del self.objects[name]  # update dict
        self.node.get_logger().info(f'Removed {name} from planning scene.')

    def attach_object(self, name: str):
        """
        Attach an object to a link.

        Args:
        ----
        name (str): Name of the object.

        """
        ps = PS_msg()
        ps.is_diff = True
        ps.robot_state.is_diff = True 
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
        ps.robot_state.attached_collision_objects.append(attached_object)
        ps.world.collision_objects.append(removed_object)
        self.scene_publisher.publish(ps)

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
        ps = PS_msg()
        ps.is_diff = True

        attached_object = self.attached_objects[name]
        # add to CollisionObject
        box_object = attached_object.object
        box_object.operation = CollisionObject.ADD
        ps.robot_state.is_diff = True
        # remove from AttachedCollisionObject
        removed_object = AttachedCollisionObject()
        removed_object.object.id = name
        removed_object.object.operation = CollisionObject.REMOVE

        # publish
        ps.world.collision_objects.append(box_object)
        ps.robot_state.attached_collision_objects.append(removed_object)
        self.scene_publisher.publish(ps)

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
                self.add_box(name, pose, dimensions, is_constant=True)
    '''
    def objects_callback(self, msg: MarkerArray):
        """
        Callback for YOLO detected objects.

        Args:
        ----
        msg (MarkerArray): Detected objects as MarkerArray.

        """
        detected_ids = set()
        for marker in msg.markers:
            if marker.ns == 'objects':
                name = f'object_{marker.id}'
            elif marker.ns == 'targets':
                name = f'target_{marker.id}'
            else:
                continue  # unknown namespace
            detected_ids.add(name)
            if name not in self.objects or name not in self.targets:
                pose = Pose()
                pose.position.x = marker.pose.position.x
                pose.position.y = marker.pose.position.y
                pose.position.z = marker.pose.position.z
                pose.orientation = marker.pose.orientation
                dimensions = [marker.scale.x,
                                marker.scale.y,
                                marker.scale.z]
                self.add_box(name, pose, dimensions)


        # remove objects no longer detected
        existing_ids = set(self.objects.keys())
        for name in existing_ids - detected_ids:
            self.remove_box(name)
        existing_ids = set(self.targets.keys())
        for name in existing_ids - detected_ids:
            self.remove_box(name)
    '''
    def refresh_scene(self):
        """Refresh the planning scene based on detected objects."""
        self.node.get_logger().info('refreshing scene...')
        names = self.objects.keys() | self.targets.keys()

        for name in list(self.attached_objects.keys()):
            self.detach_object(name)
    
        for name in names:
            self.remove_box(name)  # remove all existing objects

        for item in self.node.detections:
            name = f"{item['type']}_{item['yolo_id']}_{item['act_id']}"
            self.add_box(name, item['pose'].pose, item['size'])

        self.node.get_logger().info('scene refreshed')

    def publish_scene(self):
        """Publish the current planning scene."""
        for const in self.constants.values():
            self.objects_publisher.publish(const)
        for obj in self.objects.values():
            self.objects_publisher.publish(obj)
        for target in self.targets.values():
            self.objects_publisher.publish(target)
        for attached_obj in self.attached_objects.values():
            self.attached_objects_publisher.publish(attached_obj)
