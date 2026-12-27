# The owning episode is identified by (geometry, event_id).
std_msgs/Header header
uint32 schema_version
bool is_replay
string<=64 session
uint64 generation
uint64 frame_id
uint64 t_ns
string geometry
string event_id
string kind
uint64 episode
string<=16 hand_id
bool has_track_id
int64 track_id
uint64[] candidates
string reason
string evidence_json
