cmake_minimum_required(VERSION 3.0.2)
project(m10p_gazebo_sim)

find_package(catkin REQUIRED COMPONENTS
  roscpp
  std_msgs
  geometry_msgs
  nav_msgs
  sensor_msgs
  std_srvs
  image_transport
  pluginlib
  rviz
  tf
)

find_package(Qt5 REQUIRED COMPONENTS Widgets)
find_package(gazebo REQUIRED)
find_package(OGRE REQUIRED COMPONENTS RTShaderSystem)

catkin_python_setup()

catkin_package(
  LIBRARIES m10p_ackermann_drive
  CATKIN_DEPENDS roscpp std_msgs geometry_msgs nav_msgs sensor_msgs tf
)

include_directories(${catkin_INCLUDE_DIRS} ${GAZEBO_INCLUDE_DIRS})
link_directories(${GAZEBO_LIBRARY_DIRS})

add_library(m10p_ackermann_drive SHARED src/m10p_ackermann_drive.cpp)
target_link_libraries(m10p_ackermann_drive ${catkin_LIBRARIES} ${GAZEBO_LIBRARIES})

add_library(m10p_city_lighting SHARED src/m10p_city_lighting.cpp)
target_include_directories(m10p_city_lighting PRIVATE ${OGRE_RTShaderSystem_INCLUDE_DIRS})
target_link_libraries(m10p_city_lighting ${GAZEBO_LIBRARIES} ${OGRE_RTShaderSystem_LIBRARIES})

add_library(m10p_windshield_camera SHARED src/windshield_camera.cpp)
target_link_libraries(m10p_windshield_camera ${catkin_LIBRARIES} ${GAZEBO_LIBRARIES})

add_library(m10p_front_camera_panel SHARED src/front_camera_panel.cpp)
target_link_libraries(m10p_front_camera_panel ${catkin_LIBRARIES} Qt5::Widgets)

catkin_install_python(PROGRAMS
  scripts/auto_map_saver.py
  scripts/crosswalk_marker.py
  scripts/m10p_scan_filter.py
  scripts/road_surface_marker.py
  scripts/vehicle_footprint_marker.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(
  TARGETS m10p_ackermann_drive m10p_city_lighting m10p_windshield_camera m10p_front_camera_panel
  LIBRARY DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
)

install(
  DIRECTORY launch models rviz urdf worlds
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)

install(
  FILES LICENSE.gazebo_models front_camera_plugin.xml
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
