// Offline consumer of perception results: validates every line, applies the stream gate and prints a summary.
// Exit: 0 all lines valid (rejected stale frames are counted, not errors), 1 malformed line, 2 usage/IO.
#include "edgevision/perception_result.h"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <map>
#include <string>

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: edgevision_perception_consumer tracks.jsonl\n";
    return 2;
  }
  std::ifstream input(argv[1]);
  if (!input) {
    std::cerr << "cannot open " << argv[1] << '\n';
    return 2;
  }
  edgevision::StreamGate gate;
  std::map<std::string, std::size_t> rejected;
  std::size_t lines = 0, accepted = 0, hands = 0, objects = 0, malformed = 0;
  std::uint64_t max_gap_ns = 0, previous_ns = 0;
  std::string previous_stream, line;
  while (std::getline(input, line)) {
    ++lines;
    try {
      const auto result = edgevision::ParsePerceptionResult(line);
      const auto reason = gate.Admit(result);
      if (!reason.empty()) {
        ++rejected[reason];
        continue;
      }
      ++accepted;
      hands += result.hands.size();
      objects += result.objects.size();
      const auto stream = result.session + '/' + std::to_string(result.generation);
      if (stream == previous_stream) max_gap_ns = std::max(max_gap_ns, result.stamp_ns - previous_ns);
      previous_stream = stream;
      previous_ns = result.stamp_ns;
    } catch (const edgevision::ResultError& error) {
      ++malformed;
      std::cerr << "line " << lines << ": " << error.what() << '\n';
    }
  }
  std::cout << "{\"lines\":" << lines << ",\"accepted\":" << accepted << ",\"malformed\":" << malformed
            << ",\"hands\":" << hands << ",\"objects\":" << objects << ",\"max_gap_ns\":" << max_gap_ns
            << ",\"rejected\":{";
  const char* separator = "";
  for (const auto& [reason, count] : rejected) {
    std::cout << separator << '"' << reason << "\":" << count;
    separator = ",";
  }
  std::cout << "}}\n";
  return malformed || lines == 0 ? 1 : 0;
}
