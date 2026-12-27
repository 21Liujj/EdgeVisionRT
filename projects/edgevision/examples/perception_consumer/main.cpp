#include <edgevision/perception_result.h>

#include <cstddef>
#include <fstream>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
  if (argc != 2) {
    std::cerr << "usage: perception_consumer tracks.jsonl\n";
    return 2;
  }
  std::ifstream input(argv[1]);
  if (!input) {
    std::cerr << "cannot open " << argv[1] << '\n';
    return 2;
  }

  edgevision::StreamGate gate;
  std::size_t frames = 0, hands = 0, objects = 0, visible = 0;
  std::string line;
  while (std::getline(input, line)) {
    try {
      const auto frame = edgevision::ParsePerceptionResult(line);
      const auto reason = gate.Admit(frame);
      if (!reason.empty()) {
        std::cerr << "line " << frames + 1 << ": " << reason << '\n';
        return 1;
      }
      ++frames;
      hands += frame.hands.size();
      objects += frame.objects.size();
      for (const auto& object : frame.objects) {
        if (object.visible) ++visible;
      }
    } catch (const edgevision::ResultError& error) {
      std::cerr << "line " << frames + 1 << ": " << error.what() << '\n';
      return 1;
    }
  }
  if (input.bad() || !input.eof()) {
    std::cerr << "read error in " << argv[1] << '\n';
    return 2;
  }
  if (!frames) {
    std::cerr << "empty input\n";
    return 1;
  }
  std::cout << "{\"frames\":" << frames << ",\"hands\":" << hands
            << ",\"objects\":" << objects << ",\"visible\":" << visible << "}\n";
  return 0;
}
