# ROS publication time only. Unset in an offline bag.
std_msgs/Header header
uint32 schema_version
bool is_replay
string<=64 session
uint64 generation
uint64 frame_id
# Source video time, never the host or camera clock.
uint64 t_ns
uint32 width
uint32 height
HandResult[<=4] hands
ObjectResult[<=100] objects
