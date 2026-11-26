"""Show only the gripper, with GUI sliders or externally published joint states."""
from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def setup(context):
    share = Path(get_package_share_directory('ctag2f90_description'))
    description = (share / 'urdf/ctag2f90.urdf').read_text().replace('../meshes/', (share / 'meshes').as_uri() + '/')
    nodes = [Node(package='robot_state_publisher', executable='robot_state_publisher',
                  parameters=[{'robot_description': description}])]
    if LaunchConfiguration('gui').perform(context) == 'true':
        nodes.append(Node(package='joint_state_publisher_gui', executable='joint_state_publisher_gui',
                          parameters=[{'zeros.gripper_joint': 1.0}]))
    if LaunchConfiguration('rviz').perform(context) == 'true':
        nodes.append(Node(package='rviz2', executable='rviz2', arguments=['-d', str(share / 'rviz/gripper.rviz')]))
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true', choices=['true', 'false']),
        DeclareLaunchArgument('rviz', default_value='false', choices=['true', 'false']),
        OpaqueFunction(function=setup),
    ])
