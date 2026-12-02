from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
import os

def generate_launch_description():
    pkg = 'voisis'

    BERT_Node = Node(
        package = pkg,
        executable = 'BERT_Node',
        output = 'screen'
    )

    omni_node = Node(
        package = pkg,
        executable = 'Omni_Node',
        output = 'screen'
    )

    smart_node = Node(
        package=pkg,
        executable='smartVAD_Node',
        output='screen',
        cwd='/home/voice_ws/src/smart-turn'
    )

    whisper_node = Node(
        package = pkg,
        executable = 'whisper_Node',
        output = 'screen'
    )
    
    emotions_node = Node(
        package = pkg,
        executable = 'emotions_classifier_Node'    )

    return LaunchDescription([
        BERT_Node,
        omni_node,
        smart_node,
        whisper_node,
        emotions_node
    ])

def main(args=None):
   voise_assis = generate_launch_description()
   try:
       LaunchDescription(voise_assis)
# 
   except KeyboardInterrupt:
       print("\nStopping...")
       Shutdown(voise_assis)
# 
if __name__ == '__main__':
   main()