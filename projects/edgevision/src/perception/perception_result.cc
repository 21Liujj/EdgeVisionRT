#include "edgevision/perception_result.h"

#include <cmath>
#include <limits>

#include <nlohmann/json.hpp>

namespace edgevision {
namespace {

using nlohmann::json;

[[noreturn]] void Fail(const std::string& what) { throw ResultError(what); }

const json& Field(const json& object, const char* name) {
  const auto found = object.find(name);
  if (found == object.end()) Fail(std::string("missing ") + name);
  return *found;
}

double Number(const json& value, const char* name) {
  if (!value.is_number() || !std::isfinite(value.get<double>())) Fail(std::string("not a finite number: ") + name);
  return value.get<double>();
}

std::uint64_t Unsigned(const json& value, const char* name) {
  if (!value.is_number_unsigned()) Fail(std::string("not a non-negative integer: ") + name);
  return value.get<std::uint64_t>();
}

bool Boolean(const json& value, const char* name) {
  if (!value.is_boolean()) Fail(std::string("not a boolean: ") + name);
  return value.get<bool>();
}

std::string Text(const json& value, const char* name) {
  if (!value.is_string() || value.get_ref<const std::string&>().empty()) Fail(std::string("empty string: ") + name);
  return value.get<std::string>();
}

const json& Array(const json& value, const char* name, std::size_t size) {
  if (!value.is_array() || value.size() != size) Fail(std::string("wrong array length: ") + name);
  return value;
}

PixelBox Box(const json& value) {
  Array(value, "box", 4);
  PixelBox box{Number(value[0], "box"), Number(value[1], "box"), Number(value[2], "box"), Number(value[3], "box")};
  if (!(box[2] > box[0] && box[3] > box[1])) Fail("empty box");
  return box;
}

std::optional<double> Score(const json& object, const char* name) {
  const auto found = object.find(name);
  if (found == object.end() || found->is_null()) return std::nullopt;
  const double score = Number(*found, name);
  if (score < 0 || score > 1) Fail(std::string("score outside [0,1]: ") + name);
  return score;
}

HandResult Hand(const json& value) {
  HandResult hand;
  hand.hand_id = Text(Field(value, "hand_id"), "hand_id");
  hand.box = Box(Field(value, "box"));
  hand.det_score = Score(value, "det_score");
  const auto& points = Array(Field(value, "keypoints"), "keypoints", 21);
  const auto& valid = Array(Field(value, "valid"), "valid", 21);
  for (std::size_t i = 0; i < hand.keypoints.size(); ++i) {
    Array(points[i], "keypoint", 3);
    hand.keypoints[i] = {Number(points[i][0], "keypoint"), Number(points[i][1], "keypoint"),
                         Number(points[i][2], "keypoint"), Boolean(valid[i], "valid")};
  }
  return hand;
}

ObjectResult Object(const json& value, int width, int height) {
  ObjectResult object;
  const auto id = Unsigned(Field(value, "track_id"), "track_id");
  if (id == 0 || id > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) Fail("bad track_id");
  object.track_id = static_cast<std::int64_t>(id);
  const auto class_id = Unsigned(Field(value, "class_id"), "class_id");
  if (class_id > 1000000) Fail("bad class_id");
  object.class_id = static_cast<int>(class_id);
  object.box = Box(Field(value, "box"));
  const auto& anchor = Array(Field(value, "anchor_px"), "anchor_px", 2);
  object.anchor_px = {Number(anchor[0], "anchor_px"), Number(anchor[1], "anchor_px")};
  object.visible = Boolean(Field(value, "visible"), "visible");
  object.confirmed = Boolean(Field(value, "confirmed"), "confirmed");
  object.conflicted = Boolean(Field(value, "conflicted"), "conflicted");
  const auto identity = Text(Field(value, "identity"), "identity");
  if (identity != "known" && identity != "unknown") Fail("bad identity");
  object.identity_known = identity == "known";
  object.score = Score(value, "score");
  const auto mask = value.find("mask");
  if (mask != value.end() && !mask->is_null()) {
    const auto& size = Array(Field(*mask, "size"), "mask.size", 2);
    if (Unsigned(size[0], "mask.size") != static_cast<std::uint64_t>(height) ||
        Unsigned(size[1], "mask.size") != static_cast<std::uint64_t>(width))
      Fail("mask size differs from image size");
    object.mask = MaskRle{height, width, Text(Field(*mask, "counts"), "mask.counts")};
  }
  return object;
}

template <typename T>
json Nullable(const std::optional<T>& value) {
  return value ? json(*value) : json(nullptr);
}

}  // namespace

PerceptionResult ParsePerceptionResult(const std::string& line) {
  const json root = json::parse(line, nullptr, false);
  if (root.is_discarded() || !root.is_object()) Fail("not a JSON object");
  PerceptionResult result;
  result.session = Text(Field(root, "session"), "session");
  result.generation = Unsigned(Field(root, "generation"), "generation");
  result.frame_id = Unsigned(Field(root, "frame_id"), "frame_id");
  result.stamp_ns = Unsigned(Field(root, "t_ns"), "t_ns");
  const auto& size = Array(Field(root, "size"), "size", 2);
  const auto width = Unsigned(size[0], "size"), height = Unsigned(size[1], "size");
  if (width == 0 || height == 0 || width > 16384 || height > 16384) Fail("bad image size");
  result.width = static_cast<int>(width);
  result.height = static_cast<int>(height);
  const auto& hands = Field(root, "hands");
  const auto& tracks = Field(root, "tracks");
  if (!hands.is_array() || !tracks.is_array()) Fail("hands and tracks must be arrays");
  for (const auto& hand : hands) result.hands.push_back(Hand(hand));
  for (const auto& track : tracks) result.objects.push_back(Object(track, result.width, result.height));
  return result;
}

std::string SerializePerceptionResult(const PerceptionResult& result) {
  json hands = json::array(), tracks = json::array();
  for (const auto& hand : result.hands) {
    json points = json::array(), valid = json::array();
    for (const auto& point : hand.keypoints) {
      points.push_back({point.x, point.y, point.score});
      valid.push_back(point.valid);
    }
    hands.push_back({{"hand_id", hand.hand_id}, {"box", hand.box}, {"det_score", Nullable(hand.det_score)},
                     {"keypoints", points}, {"valid", valid}});
  }
  for (const auto& object : result.objects) {
    json mask = nullptr;
    if (object.mask) mask = {{"size", {object.mask->height, object.mask->width}}, {"counts", object.mask->counts}};
    tracks.push_back({{"track_id", object.track_id}, {"class_id", object.class_id}, {"box", object.box},
                      {"anchor_px", object.anchor_px}, {"visible", object.visible},
                      {"confirmed", object.confirmed}, {"conflicted", object.conflicted},
                      {"identity", object.identity_known ? "known" : "unknown"},
                      {"score", Nullable(object.score)}, {"mask", mask}});
  }
  return json{{"session", result.session}, {"generation", result.generation}, {"frame_id", result.frame_id},
              {"t_ns", result.stamp_ns}, {"size", {result.width, result.height}}, {"hands", hands},
              {"tracks", tracks}}
      .dump();
}

std::string StreamGate::Admit(const PerceptionResult& result) {
  if (retired_.count(result.session)) return "STALE_SESSION";
  const auto found = last_.find(result.session);
  if (found != last_.end()) {
    const auto& last = found->second;
    if (result.generation < last.generation) return "STALE_GENERATION";
    if (result.generation == last.generation &&
        (result.frame_id <= last.frame_id || result.stamp_ns <= last.stamp_ns))
      return "DUPLICATE_OR_LATE_FRAME";
  }
  if (!current_.empty() && current_ != result.session) retired_.insert(current_);
  current_ = result.session;
  last_[result.session] = {result.generation, result.frame_id, result.stamp_ns};
  return {};
}

}  // namespace edgevision
