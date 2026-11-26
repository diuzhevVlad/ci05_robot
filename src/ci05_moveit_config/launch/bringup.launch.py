"""Bring up the robot, D405, vision, MoveIt and Foxglove together."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def include(package, filename, **arguments):
    path = PathJoinSubstitution([FindPackageShare(package), 'launch', filename])
    return GroupAction([IncludeLaunchDescription(PythonLaunchDescriptionSource(path),
                                                 launch_arguments=arguments.items())])


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('mode', default_value='hardware', choices=['hardware', 'mock']),
        DeclareLaunchArgument('enable_motion', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('camera', default_value='true', choices=['true', 'false']),
        include('ci05_manipulator', 'manipulator.launch.py', mode=LaunchConfiguration('mode'),
                enable_motion=LaunchConfiguration('enable_motion'), camera=LaunchConfiguration('camera'),
                rviz='false'),
        Node(package='ci05_pick_place', executable='table_markers', output='screen'),
        Node(package='ci05_pick_place', executable='detect', output='screen'),
        include('ci05_moveit_config', 'preview.launch.py', live='true'),
    ])
