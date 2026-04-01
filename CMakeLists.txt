cmake_minimum_required(VERSION 3.0.2)
project(fast_foundation_stereo)

find_package(catkin REQUIRED COMPONENTS
  rospy
  sensor_msgs
  cv_bridge
  message_filters
)

catkin_package()

# Install Python scripts
catkin_install_python(PROGRAMS
  fast_fstereo_trt_node_compressed.py
  depth_to_pointcloud_node.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

# Copy shell wrapper to devel space (not handled by catkin_install_python)
file(COPY ${CMAKE_CURRENT_SOURCE_DIR}/scripts/fast_fstereo_trt_wrapper_compressed.sh
     DESTINATION ${CATKIN_DEVEL_PREFIX}/lib/${PROJECT_NAME}
     FILE_PERMISSIONS OWNER_EXECUTE OWNER_READ GROUP_EXECUTE GROUP_READ WORLD_EXECUTE WORLD_READ)

# Install shell wrapper scripts
install(PROGRAMS
  scripts/fast_fstereo_trt_wrapper_compressed.sh
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

# Install launch files
install(DIRECTORY launch/
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/launch
  PATTERN ".svn" EXCLUDE
)
