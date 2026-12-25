#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace edgevision {

// Per-frame perception result, one JSON object per line. Field names follow tools/j05_pipeline.py tracks.jsonl.
// Coordinates are source-image pixels; boxes are x1,y1,x2,y2. A missing optional means "not observed",
// never zero.
using PixelBox = std::array<double, 4>;

struct Keypoint {
  double x{}, y{}, score{};
  bool valid{};
};

struct HandResult {
  std::string hand_id;
  PixelBox box{};
  std::optional<double> det_score;  // wrist-based proposals carry no detector score
  std::array<Keypoint, 21> keypoints{};
};

struct MaskRle {  // pycocotools compressed RLE, column-major, size is height,width
  int height{}, width{};
  std::string counts;
};

struct ObjectResult {
  std::int64_t track_id{};
  int class_id{};
  PixelBox box{};
  std::array<double, 2> anchor_px{};
  bool visible{}, confirmed{}, conflicted{};
  bool identity_known{};
  std::optional<double> score;
  std::optional<MaskRle> mask;
};

struct PerceptionResult {
  std::string session;
  std::uint64_t generation{}, frame_id{}, stamp_ns{};
  int width{}, height{};
  std::vector<HandResult> hands;
  std::vector<ObjectResult> objects;
};

struct ResultError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// Both throw ResultError with the failing field; parsing never fills in defaults.
PerceptionResult ParsePerceptionResult(const std::string& line);
std::string SerializePerceptionResult(const PerceptionResult& result);

// Rejects results that would move a consumer back in time. Not thread safe.
class StreamGate {
 public:
  // Returns an empty string if accepted, otherwise STALE_SESSION, STALE_GENERATION or DUPLICATE_OR_LATE_FRAME.
  std::string Admit(const PerceptionResult& result);

 private:
  struct Position {
    std::uint64_t generation{}, frame_id{}, stamp_ns{};
  };
  std::string current_;
  std::map<std::string, Position> last_;
  std::set<std::string> retired_;
};

}  // namespace edgevision
