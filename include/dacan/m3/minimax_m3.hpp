// include/dacan/m3/minimax_m3.hpp - DACAN (25.10.2026): the minimax_m3 path of the engine (src/m3/minimax_m3.cpp).
//
// One engine, several model architectures: dacan's main() reads general.architecture from the model's GGUF (the file
// given to --native or --model) and, for `minimax_m3`, hands its own command line to run() - the same --threads,
// --max-context and --serve protocol as the qwen4exp path, so serve/server.py starts and talks to it unchanged.
#pragma once

#include <string>

namespace dacan::m3 {

/// general.architecture of the GGUF at `path`; "" when the path is not a readable GGUF (a pack directory, say).
std::string gguf_architecture(const std::string& path);

/// The minimax_m3 path, given dacan's command line.  Returns the process exit code.
int run(int argc, char** argv);

}  // namespace dacan::m3
