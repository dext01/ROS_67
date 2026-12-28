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
        DeclareLaunchArgument('race', default_value='false',
                              description='Enable AutoRace stations'),
        DeclareLaunchArgument('params_file', default_value=config),
        DeclareLaunchArgument('rviz', default_value='true'),
        DeclareLaunchArgument('gz_args', default_value='-r autorace_2026.sdf'),
        DeclareLaunchArgument('use_sim_time', default_value=simulator),
        DeclareLaunchArgument('scan_yaw', default_value='3.141592653589793',
                              description='Robocar 10 and Gazebo: laser frame faces backwards'),
        DeclareLaunchArgument('record_dir', default_value='',
                              description='Каталог для кадров камеры заезда, пусто — не писать'),
        DeclareLaunchArgument('record_fps', default_value='10.0'),
        DeclareLaunchArgument('blackbox_dir', default_value='',
                              description='Каталог для последних кадров перед остановкой'),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(world),
                                 launch_arguments={
                                     'rviz': LaunchConfiguration('rviz'),
                                     'gz_args': LaunchConfiguration('gz_args')}.items(),
                                 condition=IfCondition(simulator)),
        Node(package='autorace_67', executable='lane_control', name='lane_control',
             output='screen', parameters=[LaunchConfiguration('params_file'), {
                 'scan_yaw': ParameterValue(LaunchConfiguration('scan_yaw'), value_type=float),
                 'record_dir': ParameterValue(LaunchConfiguration('record_dir'), value_type=str),
                 'record_fps': ParameterValue(LaunchConfiguration('record_fps'), value_type=float),
                 'blackbox_dir': ParameterValue(LaunchConfiguration('blackbox_dir'), value_type=str),
                 'race': ParameterValue(LaunchConfiguration('race'), value_type=bool),
                 'use_sim_time': ParameterValue(LaunchConfiguration('use_sim_time'),
                                                 value_type=bool)}])
    ])
