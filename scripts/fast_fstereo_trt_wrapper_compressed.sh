#!/bin/bash
# Wrapper script for Fast-FoundationStereo TRT node with compressed input.
# Activates the fast_fstereo conda environment before launching the Python node.
source /home/initial/miniconda3/etc/profile.d/conda.sh
conda activate fast_fstereo
source /opt/ros/noetic/setup.bash
source /home/initial/workspace/proj_ee4f/devel/setup.bash
# Workaround: Python 3.12 + rospy logging.config.fileConfig deadlock
export ROS_PYTHON_LOG_CONFIG_FILE=/dev/null
PACKAGE_DIR=$(rospack find fast_foundation_stereo)
exec python3 -W ignore::FutureWarning \
  "${PACKAGE_DIR}/fast_fstereo_trt_node_compressed.py" "$@"
