cmake_minimum_required(VERSION 3.16)
project(edgevision_workcell C)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

add_library(modbus_input STATIC modbus_input.c)
target_include_directories(modbus_input PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
add_library(can_heartbeat STATIC can_heartbeat.c)
target_include_directories(can_heartbeat PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")

# An embedded parent project only needs the libraries.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR AND NOT CMAKE_CROSSCOMPILING)
    add_executable(modbus_input_cli cli.c)
    target_link_libraries(modbus_input_cli PRIVATE modbus_input)

    include(CTest)
    if(BUILD_TESTING)
        add_executable(test_modbus_input test_modbus_input.c)
        target_link_libraries(test_modbus_input PRIVATE modbus_input)
        add_test(NAME workcell_modbus_input COMMAND test_modbus_input)
        add_executable(test_can_heartbeat test_can_heartbeat.c)
        target_link_libraries(test_can_heartbeat PRIVATE can_heartbeat)
        add_test(NAME workcell_can_heartbeat COMMAND test_can_heartbeat)
    endif()
endif()
