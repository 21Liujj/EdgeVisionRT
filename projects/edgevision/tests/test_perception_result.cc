#include "edgevision/perception_result.h"

#include <cassert>
#include <string>

using edgevision::ParsePerceptionResult;
using edgevision::PerceptionResult;
using edgevision::ResultError;
using edgevision::StreamGate;

namespace {

PerceptionResult Sample() {
  PerceptionResult result;
  result.session = "s1";
  result.generation = 1;
  result.frame_id = 1;
  result.stamp_ns = 100;
  result.width = 640;
  result.height = 480;
  edgevision::HandResult hand;
  hand.hand_id = "h1";
  hand.box = {1, 2, 30, 40};
  hand.keypoints[8] = {5, 6, 0.5, true};
  result.hands.push_back(hand);
  edgevision::ObjectResult object;
  object.track_id = 3;
  object.class_id = 41;
  object.box = {10, 10, 20, 20};
  object.identity_known = false;
  object.mask = edgevision::MaskRle{480, 640, "abc"};
  result.objects.push_back(object);
  return result;
}

bool Rejected(std::string line, const std::string& from, const std::string& to) {
  const auto at = line.find(from);
  assert(at != std::string::npos);
  line.replace(at, from.size(), to);
  try {
    ParsePerceptionResult(line);
  } catch (const ResultError&) {
    return true;
  }
  return false;
}

}  // namespace

int main() {
  const auto line = edgevision::SerializePerceptionResult(Sample());
  const auto parsed = ParsePerceptionResult(line);
  assert(edgevision::SerializePerceptionResult(parsed) == line);
  assert(!parsed.hands[0].det_score && !parsed.objects[0].score && !parsed.objects[0].identity_known);
  assert(parsed.hands[0].keypoints[8].valid && !parsed.hands[0].keypoints[0].valid);

  assert(Rejected(line, "\"frame_id\":1", "\"frame_id\":-1"));
  assert(Rejected(line, "[10.0,10.0,20.0,20.0]", "[10.0,10.0,10.0,20.0]"));
  assert(Rejected(line, "\"identity\":\"unknown\"", "\"identity\":\"maybe\""));
  assert(Rejected(line, "\"size\":[480,640]", "\"size\":[640,480]"));
  assert(Rejected(line, "\"t_ns\":100", "\"stamp\":100"));

  StreamGate gate;
  auto frame = Sample();
  assert(gate.Admit(frame).empty());
  assert(gate.Admit(frame) == "DUPLICATE_OR_LATE_FRAME");
  frame.generation = 2;  // a new generation may restart numbering
  assert(gate.Admit(frame).empty());
  frame.generation = 1;
  frame.frame_id = 9;
  frame.stamp_ns = 900;
  assert(gate.Admit(frame) == "STALE_GENERATION");
  frame.session = "s2";
  assert(gate.Admit(frame).empty());
  frame.session = "s1";
  frame.generation = 5;
  assert(gate.Admit(frame) == "STALE_SESSION");
  return 0;
}
