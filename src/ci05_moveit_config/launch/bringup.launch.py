"""Bring up the robot, wrist camera, vision, MoveIt and Foxglove together."""
import json

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def include(package, filename, *, condition=None, **arguments):
    path = PathJoinSubstitution([FindPackageShare(package), 'launch', filename])
    return GroupAction([IncludeLaunchDescription(PythonLaunchDescriptionSource(path),
                                                 launch_arguments=arguments.items())], condition=condition)


def manipulator(context):
    workspace = ''
    nodes = []
    if LaunchConfiguration('enable_servol').perform(context) == 'true':
        from ci05_pick_place.table_camera import table_bounds, workspace_file
        from ci05_pick_place.surface import Surface
        calibration = json.loads(workspace_file().read_text())
        center, half, yaw, _ = table_bounds(calibration, tcp_projection=True)
        plane = Surface.from_workspace(calibration)
        bounds = [float(v) for v in (*center, *half, yaw, plane.height(center), *plane.slope)]
        workspace = json.dumps(bounds, allow_nan=False)
        nodes.append(Node(package='ci05_pick_place', executable='servol_safety',
                          parameters=[{'workspace': bounds}], output='screen'))
    nodes.append(include('ci05_manipulator', 'manipulator.launch.py', mode=LaunchConfiguration('mode'),
                         enable_motion=LaunchConfiguration('enable_motion'), camera=LaunchConfiguration('camera'),
                         rviz='false', servol_workspace=workspace))
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('mode', default_value='hardware', choices=['hardware', 'mock']),
        DeclareLaunchArgument('enable_motion', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('camera', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('planning_preview', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('enable_servol', default_value='false', choices=['true', 'false']),
        OpaqueFunction(function=manipulator),
        Node(package='ci05_pick_place', executable='table_markers', output='screen'),
        Node(package='ci05_pick_place', executable='detect', output='screen'),
        include('ci05_moveit_config', 'preview.launch.py', live='true',
                condition=IfCondition(LaunchConfiguration('planning_preview'))),
    ])
