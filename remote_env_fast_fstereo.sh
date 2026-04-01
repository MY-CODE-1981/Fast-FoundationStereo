#!/bin/bash
# Remote env-loader for Fast-FoundationStereo on darjeeling.
# Used by roslaunch machine tag for SSH-based remote execution.

# Conda environment
source /home/initial/miniconda3/etc/profile.d/conda.sh
conda activate fast_fstereo

# ROS
source /opt/ros/noetic/setup.bash
source /home/initial/workspace/proj_ee4f/devel/setup.bash

# ROS network settings (will be set by roslaunch)
export ROS_MASTER_URI=${ROS_MASTER_URI:-http://172.29.210.159:11311}
export ROS_IP=172.29.209.230

# Workaround: Python 3.12 + rospy logging.config.fileConfig deadlock
export ROS_PYTHON_LOG_CONFIG_FILE=/dev/null

exec "$@"
