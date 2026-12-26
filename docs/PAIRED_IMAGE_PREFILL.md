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

## Two-stage hand-off

With paired images enabled, set STRATA_PAIR_PIPELINE=1 in the engine environment
to try one prompt per hand-off on a two-stage layer split. Keep a single vision
encoder. Both slots still share admission and verification. The stages allocate
scratch for the larger prompt, rounding to the engine chunk size. Smaller memory
budgets may split a prompt again. Stage 0 can process the second prompt while
stage 1 finishes the first. The existing future fences reuse of the hand-off buffer.

For FP16 experts with layer prefetch enabled, enqueue routed pinned copies before
building host group tables. The existing copy ring bounds outstanding transfers.
The early pass stops at the first CPU staging job. A zero early DMA count means
no eligible transfers started early on that pass.

Compare total wall time on the same inputs, including both outputs. Check the
verified slot count, hand-off waits, and sum the streamed MB across all stages
per pair. Separate hand-offs can require two reads of the same expert weights.
Unset STRATA_PAIR_PIPELINE to restore the packed joint pass.

### Measured trade-off

On two 16 GiB V100s at 150 W each, Q8_K_XL, split 22/18, one GPU vision
encoder and two slots, 100 fixed requests (2,611 input tokens each) took
285.63 s packed and 323.16 s with separate hand-offs. Both runs verified
50 pairs after warm-up. Output totals differed (9,233 vs 9,069 tokens).
Mean joint read increased from 3,274 to 4,027 ms per pair and streamed
expert bytes from 18.53 to 35.85 GB per pair. Mean hand-off wait was
2.36 ms. Keep packed mode on this configuration. This comparison changes
scheduling and early copies together and does not isolate the early copies.

## Packed CPU and GPU expert execution

Keep STRATA_PAIR_PIPELINE unset. The following engine switches are independent
experiments on a single packed two-image read with native FP16 expert execution.

* STRATA_PREFILL_CPU_SHARE_BATCH=1 connects the existing decode pool to prefill.
  STRATA_PAIR_CPU=1 then lets the pool process small pinned cache misses when
  no slot is decoding. Only the selected activation rows cross to the host.
  A layer hands off at most 16 experts of at most 32 rows each, 256 rows total.
  The CPU tail uses the same weighted scatter as GPU groups.
* STRATA_PAIR_GROUPED=1 groups similar row counts in each ready tier. CUDA uses
  two existing dequantization slots and strided batched GEMMs for gate/up and down
  with FP16 inputs and FP32 output. The smaller expert must fill at least 7/8 of
  the larger width. Padding is zero and excluded from the scatter. Other entries
  run singly. This is a bounded two-expert implementation, not an arbitrary-size
  grouped kernel.
* STRATA_PREFILL_TIMING=1 enables CUDA phase events. Compare runs with matching
  instrumentation when attributing changes. The CPU work overlaps GPU work, so
  CPU elapsed time should not be added to the GPU timeline.

Check both stages for positive CPU expert and grouped pair counts in the
"strata pair compute" lines. A CPU job uses the native quantized path and
grouping may change reduction order. A successful image readback only checks
inputs. Validate model outputs separately before a production rollout.

### Packed run with timing

The same 100 requests on the V100 configuration above completed in 285.33 s
(9,024 output tokens, 50 verified pairs, no failed requests). The previous
packed run took 285.63 s without phase events. The difference does not establish
a speedup. Per pair the engine reported 14.11 GB streamed, 640 CPU expert
assignments and 4,036 two-expert groups on average. Of 3,169 ms on the summed
GPU timelines, dequantization accounted for 611 ms, copy waits for 513 ms and
both GEMM phases for 539 ms. Event intervals include launch and host gaps.
These measurements cover speed only.

## Offline checks

Run from the repository root on Linux with a C++20 compiler and the server dependencies.

```sh
tmp=$(mktemp -d)
c++ -std=c++20 -Iengine/include engine/tests/core/image_pair_test.cpp -o "$tmp/check"
"$tmp/check" "$tmp/example.sve"
(cd terminal && python3 -m unittest serve.test_paired_images serve.test_coalesce_cold_only serve.test_admit_order serve.test_admit_retry)
```
