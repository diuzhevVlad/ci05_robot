"""One model and launch, independent arm/gripper command interfaces."""
from pathlib import Path
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, LogInfo
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ci05_manipulator.model import installed_model


def setup(context):
    def value(name):
        return LaunchConfiguration(name).perform(context)

    mode = value('mode')
    enabled = value('enable_motion') == 'true'
    if mode == 'display' and enabled:
        raise ValueError('Display mode has no motion drivers')
    robot, mount, _, _ = installed_model(value('mount_file') or None, d405_preview=(mode == 'display'))
    description = ET.tostring(robot, encoding='unicode')
    nodes = [LogInfo(msg=f'flange -> gripper_base: {mount}; verify against the physical adapter'),
             Node(package='robot_state_publisher', executable='robot_state_publisher',
                  parameters=[{'robot_description': description}], output='screen')]
    if mode == 'display':
        nodes.append(Node(package='joint_state_publisher_gui', executable='joint_state_publisher_gui',
                          parameters=[{'zeros.joint2': -1.57079632679,
                                       'zeros.joint4': -1.57079632679,
                                       'zeros.joint5': -1.57079632679,
                                       'zeros.gripper_joint': 1.0}]))
    else:
        for package, executable, state_topic in [('iimt_ros2_driver', 'iimt_ros2_driver', 'arm/joint_states'),
                                                 ('ctag2f90_driver', 'ctag2f90_node', 'gripper/joint_states')]:
            config = Path(get_package_share_directory(package)) / 'config/driver.yaml'
            overrides = {'enable_motion': enabled, 'use_mock_hardware': mode == 'mock'}
            if package == 'iimt_ros2_driver' and mode == 'mock':
                overrides['trajectory_advance_ms'] = 0.0
            if package == 'ctag2f90_driver':
                overrides['allow_retarget'] = value('allow_retarget') == 'true'
            nodes.append(Node(package=package, executable=executable, name=package, output='screen',
                              parameters=[str(config), overrides], remappings=[('joint_states', state_topic)]))
        nodes.append(Node(package='ci05_manipulator', executable='joint_states', output='screen'))
    if value('rviz') == 'true':
        share = Path(get_package_share_directory('ci05_manipulator'))
        nodes.append(Node(package='rviz2', executable='rviz2', arguments=['-d', str(share / 'rviz/manipulator.rviz')]))
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('mode', default_value='display', choices=['display', 'mock', 'hardware']),
        DeclareLaunchArgument('enable_motion', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('allow_retarget', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('rviz', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('mount_file', default_value=''),
        OpaqueFunction(function=setup),
    ])
