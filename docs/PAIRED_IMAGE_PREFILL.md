# Paired image prefill (experimental)

Use a matching server and engine, one resident vision encoder, two or four inference slots,
one batch group and a prompt cache. Set STRATA_PAIR_IMAGES=1 in the **server process**
environment. STRATA_COALESCE_WAIT_MS optionally lets an idle engine wait up to
1000 ms for a second request. It defaults to zero. Keep it at zero for interactive use.
STRATA_COALESCE_TOKENS limits the combined token count. No change to the HTTP API.

Each pass pairs at most two requests, even with four slots. The server only pairs identical token sequences with different or identical image
payloads. BCOI <slot> <file> supplies a second SVE file for the immediately following
BGENI. The engine checks record dimensions and image-pad locations so both inputs
can use the same device position table. Each segment has its own image rows and
session state. The layer-major pass overwrites the gathered pad vectors before
broadcast and keeps the original token IDs for PLE. Output sampling stays separate.

The follower receives a normal BGENI. Its slot is reused only after matching
the token prefix, grid and full vector bytes. If the file is gone or the layout
differs, or the joint prefill plan is unavailable, the normal request can run
independently. A BCOK line indicates a prepared slot. Check for "BCOI verified slot"
in engine logs to verify actual consumption. A pair may span several chunks
depending on memory. This is not a guarantee of a speedup.

This experiment targets Qwen4 CUDA layer splits. It excludes pipelined slot
groups, shared KV and direct-slot mode. Leave the flag unset on other backends.
To disable pairing, unset STRATA_PAIR_IMAGES and restart the server.

Set STRATA_PAIR_VERIFY=1 in the engine environment for a one-time readback check.
The first joint pass compares the actual device rows of each segment to its host
vectors before broadcast. The check synchronizes the stream and logs row counts only.

## Offline checks

Run from the repository root on Linux with a C++20 compiler and the server dependencies.

```sh
tmp=$(mktemp -d)
c++ -std=c++20 -Iengine/include engine/tests/core/image_pair_test.cpp -o "$tmp/check"
"$tmp/check" "$tmp/example.sve"
(cd terminal && python3 -m unittest serve.test_paired_images serve.test_coalesce_cold_only serve.test_admit_order serve.test_admit_retry)
```
