"""One model and launch, independent arm/gripper command interfaces."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, LogInfo
from launch.launch_description_sources import PythonLaunchDescriptionSource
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
    camera = value('camera') == 'true'
    robot, mount, _, _ = installed_model(value('mount_file') or None, d405_preview=(mode == 'display' or camera), package_uris=True)
    if camera and 'zed2i' not in mount:
        if robot.find("link[@name='d405_preview_body']") is None:
            raise ValueError('The camera requires a mount file with the D405 connector')
        # Nominal left depth origin: 9 mm left, 3.8 mm behind the front panel.
        # Driver axes are forward, left, up. Housing +Z points forward and +Y up.
        ET.SubElement(robot, 'link', name='d405_link')
        joint = ET.SubElement(robot, 'joint', name='d405_driver_mount', type='fixed')
        ET.SubElement(joint, 'parent', link='d405_preview_body')
        ET.SubElement(joint, 'child', link='d405_link')
        ET.SubElement(joint, 'origin', xyz='0.009 0 0.0192', rpy='-1.57079632679 -1.57079632679 0')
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
            if package == 'iimt_ros2_driver' and value('servol_workspace'):
                overrides.update({'servol.enabled': True, 'robot_description': description,
                                  'servol.workspace': json.loads(value('servol_workspace'))})
                if value('servol_tool_envelope'):
                    overrides['servol.tool_envelope'] = json.loads(value('servol_tool_envelope'))
            if package == 'iimt_ros2_driver' and mode == 'mock':
                overrides['trajectory_advance_ms'] = 0.0
            if package == 'ctag2f90_driver':
                overrides['allow_retarget'] = value('allow_retarget') == 'true'
            nodes.append(Node(package=package, executable=executable, name=package, output='screen',
                              parameters=[str(config), overrides], remappings=[('joint_states', state_topic)]))
        nodes.append(Node(package='ci05_manipulator', executable='joint_states', output='screen'))
    if camera and 'zed2i' in mount:
        nodes.append(Node(package='ci05_manipulator', executable='zed_depth_ros', output='screen',
                          parameters=[{'enable_depth': value('zed_depth') == 'true',
                                       'camera_fps': int(value('zed_fps')),
                                       'exposure': int(value('zed_exposure')),
                                       'gain': int(value('zed_gain'))}]))
    elif camera:
        share = Path(get_package_share_directory('realsense2_camera'))
        nodes.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(str(share / 'launch/rs_launch.py')),
            launch_arguments={'camera_namespace': 'camera', 'camera_name': 'd405',
                              'device_type': 'D405', 'depth_module.depth_profile': '640x480x30',
                              'depth_module.color_profile': '640x480x30',
                              # D405 uses the stereo module for color as well as depth.
                              'depth_module.enable_auto_exposure': 'false',
                              'depth_module.exposure': '33000', 'depth_module.gain': '16',
                              'depth_module.hdr_enabled': 'false', 'hdr_merge.enable': 'false',
                              'colorizer.enable': 'false', 'rotation_filter.enable': 'false',
                              'spatial_filter.enable': 'false', 'temporal_filter.enable': 'false',
                              'hole_filling_filter.enable': 'false', 'decimation_filter.enable': 'false',
                              'disparity_filter.enable': 'false',
                              'align_depth.enable': 'true', 'enable_sync': 'true', 'enable_motion': 'false', 'pointcloud.enable': 'true',
                              'pointcloud.stream_filter': '2'}.items()))
    if value('rviz') == 'true':
        share = Path(get_package_share_directory('ci05_manipulator'))
        nodes.append(Node(package='rviz2', executable='rviz2', arguments=['-d', str(share / 'rviz/manipulator.rviz')]))
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('mode', default_value='display', choices=['display', 'mock', 'hardware']),
        DeclareLaunchArgument('enable_motion', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('allow_retarget', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('camera', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('zed_depth', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('zed_fps', default_value='15', choices=['15', '30', '60']),
        DeclareLaunchArgument('zed_exposure', default_value='48', description='ZED manual exposure (0–100)'),
        DeclareLaunchArgument('zed_gain', default_value='27', description='ZED manual gain (0–100)'),
        DeclareLaunchArgument('rviz', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('servol_workspace', default_value=''),
        DeclareLaunchArgument('servol_tool_envelope', default_value=''),
        DeclareLaunchArgument('mount_file', default_value=''),
        OpaqueFunction(function=setup),
    ])
