# One J11 report, not an action command. The source may omit identity.
std_msgs/Header header
uint32 schema_version
bool is_replay
string status
string reason
bool has_stream
string<=64 session
uint64 generation
bool has_last_frame
uint64 last_frame
uint64 last_frame_t_ns
bool has_target
uint64 target_id
string evidence_json
string input_sha256_json
