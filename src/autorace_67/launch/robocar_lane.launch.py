from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    simulator = LaunchConfiguration('sim')
    world = PathJoinSubstitution([
        FindPackageShare('robot_bringup'), 'launch', 'autorace_2026.launch.py'])
    config = PathJoinSubstitution([FindPackageShare('autorace_67'), 'config', 'lane.yaml'])
    return LaunchDescription([
        DeclareLaunchArgument('sim', default_value='false',
                              description='Start the course my_robot simulator'),
        DeclareLaunchArgument('use_sim_time', default_value=simulator),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(world),
                                 condition=IfCondition(simulator)),
        Node(package='autorace_67', executable='lane_control', name='lane_control',
             output='screen', parameters=[config, {
                 'use_sim_time': ParameterValue(LaunchConfiguration('use_sim_time'),
                                                 value_type=bool)}])
    ])
