// Link double of the two asynchronous copies of the device runtime (src/hip) that the vision encoder (vision::Vision::encode,
// src/vision/vision.cpp) references, for the isolation program of model.qwen35.server only (ARCH-1 8.5, arch025-n8b3).
// v0252-qwen4-dgraph: the forward itself now calls hip::uploadAsync / downloadAsync (forward/ple.cpp one-row PLE block,
// forward/qsa.cpp deferred indexer rows), so tests/iso/fake_hip.cpp defines both (counted by its copy recorder, throwing
// when the recorder is off, as here before); this file keeps its place in isolation.txt and defines nothing.
// SPDX-License-Identifier: Apache-2.0
#include "whirl/hip.h"
