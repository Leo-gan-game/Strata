# Paired image prefill (experimental)

Use a matching server and engine, one resident vision encoder, at least two inference slots,
one batch group and a prompt cache. Set STRATA_PAIR_IMAGES=1 in the **server process**
environment. STRATA_COALESCE_WAIT_MS optionally lets an idle engine wait up to
1000 ms for compatible requests. It defaults to zero. Keep it at zero for interactive use.
For offline use only, STRATA_IMAGE_BATCH_WAIT_MS overrides the idle wait up to 10,000 ms.\nThe wait ends early when all slots have work or an incompatible waiter arrives.\nSTRATA_COALESCE_TOKENS limits the combined token count. No change to the HTTP API.

An engine advertising image_multi=1 accepts one lead and as many followers as free slots allow.
Earlier image_pair=1 engines keep the two-request limit. One slot follows the ordinary path.
The default combined budget is 16,384 tokens. Increase STRATA_COALESCE_TOKENS for larger batches.
The engine additionally limits follower vectors to 256 MiB per file and 512 MiB in aggregate.
The server groups identical token sequences with different or identical image
payloads. BCOI <slot> <file> supplies one SVE file per follower. Consecutive BCOI lines precede a single
BGENI. The engine checks record dimensions and image-pad locations so all inputs
can use the same device position table. Each segment has its own image rows and
session state. The layer-major pass overwrites the gathered pad vectors before
broadcast and keeps the original token IDs for PLE. Output sampling stays separate.

Each follower receives a normal BGENI. Its slot is reused only after matching
the token prefix, grid and full vector bytes. If the file is gone or the layout
differs, or the joint prefill plan is unavailable, the normal request can run
independently. A BCOK line indicates a prepared slot. Check for "BCOI verified slot"
in engine logs to verify actual consumption. A batch may span several chunks
depending on memory. This is not a guarantee of a speedup.

This experiment targets Qwen4 CUDA layer splits. It excludes pipelined slot
groups, shared KV and direct-slot mode. Leave the flag unset on other backends.
To disable pairing, unset STRATA_PAIR_IMAGES and restart the server.

Set STRATA_PAIR_VERIFY=1 in the engine environment for a one-time readback check.
The first joint pass compares the actual device rows of each segment to its host
vectors before broadcast. The check synchronizes the stream and logs row counts only.

## V100 experiment

Two V100 16 GiB cards at 150 W each, Q8_K_XL, split 22/18, one GPU vision encoder.
The 100 requests had identical input hashes across runs. Wall time includes the
last request and excludes server startup and warm-up. Output lengths varied.

| Slots | Submission | Wait cap | Seconds | Full batches | Verified followers |
|---|---|---:|---:|---:|---:|
| 2 | refill on completion | 1 s | 285.39 | 50 | 50 |
| 3 | barrier every three | 5 s | 286.30 | 33 | 66 |
| 4 | refill on completion | 1 s | 375.67 | 0 | 38 |

All verified followers reused 2,610 tokens of their own prepared state. In the
three-slot run, each 7,826-token batch split into three super-chunks. The lone
last request took 9.06 s. Four-slot refill produced 34 pairs and two triples.
Submission and wait settings differ, so these times do not isolate slot count.

The RGB color probes passed in three- and four-slot batches. On real inputs,
5 of 12 four-slot responses differed from individual runs in at least one seat
activity or posture. Even with the same image repeated in every slot, one of
three triplicate sets and two of three quadruplicate sets had varying labels.
These checks do not establish cross-request independence or accuracy. Keep
this opt-in experiment out of production labeling and alerts.

## Offline checks

Run from the repository root on Linux with a C++20 compiler and the server dependencies.

```sh
tmp=$(mktemp -d)
c++ -std=c++20 -Iengine/include engine/tests/core/image_pair_test.cpp -o "$tmp/check"
"$tmp/check" "$tmp/example.sve"
(cd terminal && python3 -m unittest serve.test_paired_images serve.test_coalesce_cold_only serve.test_admit_order serve.test_admit_retry)
```

## Serial image admission for a two-slot server

Set STRATA_SERIAL_IMAGES=1 in the server environment and parallel to 2.
Use a single batch group, STRATA_PARALLEL_SOLO=0 and STRATA_PAIR_IMAGES=0.
This is a separate operating mode from joint prefill. Both slots accept text,
preferring slot 1. Slot 0 alone accepts images. HTTP picture requests wait
in arrival order at preparation and release the lane when the handler exits.
The queue observes cancellation and the configured queue timeout. GET /status
reports image_lane.active, queued and admitted. The lane controls concurrency,
not GPU scheduling or preemption. Long text prefills can still delay images.
The fixed slot policy targets the standard two-slot Strata batched backend.
Other slot counts retain the standard slot picker with serial image admission.
