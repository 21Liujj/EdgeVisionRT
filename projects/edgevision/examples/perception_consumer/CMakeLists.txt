cmake_minimum_required(VERSION 3.16)
project(perception_consumer LANGUAGES CXX)

find_package(EdgeVisionPerception CONFIG REQUIRED)
add_executable(perception_consumer main.cpp)
target_link_libraries(perception_consumer PRIVATE EdgeVision::PerceptionResult)

include(CTest)
if(BUILD_TESTING)
  set(sample "${CMAKE_CURRENT_SOURCE_DIR}/tracks.jsonl")
  add_test(NAME sample COMMAND perception_consumer "${sample}")
  set_tests_properties(sample PROPERTIES PASS_REGULAR_EXPRESSION
    "\"frames\":2,\"hands\":0,\"objects\":2,\"visible\":1")

  file(READ "${sample}" frames)
  string(STRIP "${frames}" frames)
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/late.jsonl" "${frames}\n${frames}")
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/malformed.jsonl" "{}\n")
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/empty.jsonl" "")
  foreach(case IN ITEMS late malformed empty)
    add_test(NAME reject_${case} COMMAND perception_consumer "${CMAKE_CURRENT_BINARY_DIR}/${case}.jsonl")
    set_tests_properties(reject_${case} PROPERTIES WILL_FAIL TRUE)
  endforeach()
endif()
