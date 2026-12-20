"""Pilz planning scene for the recorded pose or an existing robot bringup."""
from pathlib import Path
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
from ci05_manipulator.model import installed_model
from ci05_pick_place.planning import JOINT_ACCEL, JOINT_SPEED, TCP_SPEED
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def setup(context):
    live = LaunchConfiguration('live').perform(context) == 'true'
    config = Path(get_package_share_directory('ci05_moveit_config')) / 'config'
    robot = installed_model(d405_preview=True, package_uris=True)[0]
    semantic = ET.parse(config / 'ci05.srdf').getroot()
    d405_pair = semantic.find("disable_collisions[@link2='d405_preview_body']")
    if d405_pair is not None and robot.find("link[@name='d405_preview_body']") is None:
        semantic.remove(d405_pair)
    for joint in robot.findall('joint'):
        ET.SubElement(semantic, 'disable_collisions', reason='Adjacent',
                      link1=joint.find('parent').get('link'), link2=joint.find('child').get('link'))
    model = {'robot_description': ET.tostring(robot, encoding='unicode'),
             'robot_description_semantic': ET.tostring(semantic, encoding='unicode'),
             'robot_description_kinematics.arm.kinematics_solver': 'kdl_kinematics_plugin/KDLKinematicsPlugin',
             'robot_description_kinematics.arm.kinematics_solver_timeout': .1}
    joints = semantic.findall('group_state/joint')
    limits = {joint.get('name'): {'has_velocity_limits': True, 'max_velocity': float(JOINT_SPEED),
                                  'has_acceleration_limits': True, 'max_acceleration': float(JOINT_ACCEL),
                                  'has_deceleration_limits': True, 'max_deceleration': -float(JOINT_ACCEL)}
              for joint in joints}
    pilz = {'planning_pipelines': ['pilz'], 'default_planning_pipeline': 'pilz',
            'capabilities': 'pilz_industrial_motion_planner/MoveGroupSequenceService',
            'pilz.planning_plugins': ['pilz_industrial_motion_planner/CommandPlanner'],
            'pilz.response_adapters': ['default_planning_response_adapters/ValidateSolution',
                                       'default_planning_response_adapters/DisplayMotionPath'],
            'robot_description_planning.joint_limits': limits,
            'robot_description_planning.cartesian_limits': {
                'max_trans_vel': TCP_SPEED, 'max_trans_acc': .12, 'max_trans_dec': -.12,
                'max_rot_vel': float(JOINT_SPEED)},
            'allow_trajectory_execution': False, 'publish_robot_description_semantic': True,
            'publish_planning_scene': True, 'publish_geometry_updates': True,
            'publish_state_updates': True, 'publish_transforms_updates': True}
    zeros = {joint.get('name'): float(joint.get('value')) for joint in joints}
    zeros['gripper_joint'] = .45
    nodes = []
    if live:
        # MoveIt obtains the active assembly from the latched hardware description.
        del model['robot_description']
    else:
        nodes.extend([
            SetEnvironmentVariable('ROS_DOMAIN_ID', '87'),
            Node(package='robot_state_publisher', executable='robot_state_publisher',
                 parameters=[{'robot_description': model['robot_description']}]),
            Node(package='joint_state_publisher', executable='joint_state_publisher', parameters=[{'zeros': zeros}]),
        ])
    return nodes + [
        Node(package='moveit_ros_move_group', executable='move_group', parameters=[model, pilz], output='screen'),
        Node(package='foxglove_bridge', executable='foxglove_bridge',
             condition=IfCondition(LaunchConfiguration('foxglove')),
             parameters=[{'capabilities': ['assets', 'connectionGraph']}], output='screen'),
        Node(package='ci05_moveit_config', executable='plan_path', output='screen'),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('foxglove', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('live', default_value='false', choices=['true', 'false']),
        OpaqueFunction(function=setup),
    ])
