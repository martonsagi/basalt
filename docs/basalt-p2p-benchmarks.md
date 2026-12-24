# Basalt P2P benchmarks for Muse Glimmer 1.5 30B

[README results](../README.md#measured-results) · [Short writing prompt](#short-writing-prompt) · [Two concurrent requests](#two-concurrent-requests) · [Reproduction](#reproduction)

## From split layers to tensor parallelism

The same machine ran two builds from the fork on 24 December 2026. A single benchmark driver sent the same token IDs
to both engines in **A, B, B, A** order. Each pass started a fresh engine. Rates are the arithmetic mean of the
two runs for each build. Speedup is B divided by A, computed before rounding. The short story used a separate
HTTP run in the same order.

- **A** is the [v8.11 split build](https://github.com/martonsagi/basalt-p2p/commit/6bdfa55a587f0990804685a9c8b309c5264cb062)
  (`6bdfa55a58`, engine 0.10.0). GPU 0 ran layers 0–25 and GPU 1 ran layers 26–51. The split decode handoff used mapped host memory.
- **B** is the [headroom build](https://github.com/martonsagi/basalt-p2p/commit/470f8fbda314f89bae44f006768089ff61753652)
  (`470f8fbda3`, engine 0.11.0). Both cards ran half of each layer with direct P2P exchange. GPU 1 held the embedding and draft selector.

Both builds enabled peer access in both directions. The comparison includes upstream changes, fork patches, parallelism
and speculative decoding. It cannot isolate P2P or any one patch. Sampling can produce different tokens across versions
even with a fixed seed. These are throughput measurements on fixed inputs. They do not measure answer quality.

### Hardware and settings

All tests used **two RTX 5060 Ti 16 GB GPUs** in order 0,1, both **undervolted for roughly 150 W peak draw per card**.
The NVIDIA driver still reported the default 180 W power limit on each GPU. We sampled `power.draw` every 500 ms
during the split and TP2 comparison. The highest native benchmark readings were 155.25 W on GPU 0 and 140.09 W
on GPU 1. The writing test peaked at 113.84 W and 94.88 W respectively.

The system ran Linux with NVIDIA driver 610.57.04 and CUDA 13.3. All dense weights fit on the GPUs.
The same [NVFP4 model pack](models/museglimmer.md#pack) ran with NVFP4 KV, DFlash 2 at `--spec 16`, vision enabled,
four slots and a 1,048,576-token limit per request. The slots share a KV pool.

Sampling used **high** reasoning effort, temperature **1.0**, top-p **0.95** and top-k **64**. The thinking temperature
inherits the response temperature. Output counts include reasoning. The model weights stayed the same.

### Single-stream generation

The native chat fixture asks for a comparison of B-trees and LSM trees. The structured fixture asks for a numbered
JSON array. Both builds reached the 1,200-token chat cap and the 8,192-token JSON cap. The JSON result measures the
start of an array with regular fields and counters. See the [two-client test](#two-concurrent-requests)
for complete, validated lists.

| Decode only | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Chat · tokens/s | 62.6589 | 159.3480 | 159.3730 | 62.5349 |
| Chat · generation ms | 19,151.3 | 7,530.7 | 7,529.5 | 19,189.3 |
| Chat · passes | 413 | 272 | 272 | 414 |
| Chat · ms/pass | 46.37 | 27.69 | 27.68 | 46.35 |
| Chat · passes/s | 21.57 | 36.12 | 36.12 | 21.57 |
| JSON · tokens/s | 258.486 | 749.291 | 749.065 | 260.986 |
| JSON · generation ms | 31,692.2 | 10,933.0 | 10,936.3 | 31,388.6 |
| JSON · passes | 639 | 272 | 272 | 633 |
| JSON · ms/pass | 49.60 | 40.19 | 40.21 | 49.59 |
| JSON · passes/s | 20.16 | 24.88 | 24.87 | 20.17 |

A verification pass scores proposed output tokens. Chat went from an average of 413.5 to 272 passes and the JSON sample
from 636 to 272. The new engine needed fewer passes and spent less time on each one.

### Cold prompt processing

The README labels each row by the length of the prompt body. Framing and a unique prefix add 162 tokens. Each of the
20 reads reported zero reused tokens. Rates count input tokens per second inside the engine. First-token times include
the client's wait from submission through the first generated token, with the model already loaded.

| Input tokens | A1 | B1 | B2 | A2 | First token A → B | Speedup in input rate |
|---|---:|---:|---:|---:|---:|---:|
| 16,546 | 3,319.16 | 5,801.54 | 5,805.61 | 3,319.16 | 5.03 → 2.89 s | 1.75× |
| 32,930 | 2,869.47 | 5,442.08 | 5,435.79 | 2,869.97 | 11.53 → 6.09 s | 1.90× |
| 65,698 | 2,247.70 | 4,680.01 | 4,675.35 | 2,247.47 | 29.29 → 14.09 s | 2.08× |
| 80,162 | 2,050.97 | 4,383.55 | 4,375.66 | 2,050.86 | 39.14 → 18.35 s | 2.14× |
| 131,234 | 1,565.85 | 3,583.67 | 3,584.65 | 1,565.74 | 83.88 → 36.68 s | 2.29× |

<details>
<summary>Raw engine and client timings for all 20 cold reads</summary>

```csv
run,input_tokens,reused_tokens,engine_ms,first_token_s
A1,16546,0,4985,5.03401
A1,32930,0,11476,11.5259
A1,65698,0,29229,29.2849
A1,80162,0,39085,39.1383
A1,131234,0,83810,83.8786
B1,16546,0,2852,2.88971
B1,32930,0,6051,6.08973
B1,65698,0,14038,14.0826
B1,80162,0,18287,18.3311
B1,131234,0,36620,36.6838
B2,16546,0,2850,2.88647
B2,32930,0,6058,6.09624
B2,65698,0,14052,14.0973
B2,80162,0,18320,18.3639
B2,131234,0,36610,36.6741
A2,16546,0,4985,5.0331
A2,32930,0,11474,11.5244
A2,65698,0,29232,29.2881
A2,80162,0,39087,39.1408
A2,131234,0,83816,83.8854
```

</details>

## Short writing prompt

The early writing test used a short lighthouse prompt. It reported prompt tokens divided by the time to the first
streamed event. That time includes HTTP handling, scheduling and starting generation, so even a small fixed cost
matters on this 179-token input. The [long-prompt table](#cold-prompt-processing) uses engine read time.

We replayed the prompt on both builds with the same high-effort profile used above. The original low-effort,
temperature-zero runs used different sampling and random prefixes. Only the new runs enter the comparison.
All eight measured requests used zero cached tokens and reached the 700-token limit, including reasoning.
The benchmark measures output speed. Stories can end mid-sentence at the limit.

| Writing over HTTP | A1 | B1 | B2 | A2 | Average A → B |
|---|---:|---:|---:|---:|---:|
| Output tokens/s | 54.2 | 126.3 | 126.2 | 54.1 | 54.1 → 126.2 |
| First event, ms | 203.2 | 104.5 | 104.4 | 203.2 | 203.2 → 104.4 |
| Input tokens ÷ first-event seconds | 881.0 | 1,713.7 | 1,714.5 | 881.0 | 881.0 → 1,714.1 |

<details>
<summary>Individual writing trials, in seconds since submission</summary>

```csv
run,trial,input_tokens,cached_tokens,output_tokens,reasoning_tokens,first_event_s,last_event_s,finish
A1,1,179,0,700,344,0.20374908,13.40264315,length
A1,2,179,0,700,344,0.20259476,12.83308958,length
B1,1,179,0,700,344,0.10456036,5.44931623,length
B1,2,179,0,700,344,0.10434056,5.84691655,length
B2,1,179,0,700,344,0.10450908,5.45042511,length
B2,2,179,0,700,344,0.10430024,5.84887436,length
A2,1,179,0,700,344,0.20354174,13.39383278,length
A2,2,179,0,700,344,0.20280823,12.87574126,length
```

</details>

Use the [HTTP settings](#http-requests), seed 1234 and a 700-token cap. Send one warm-up and two measured requests
in separate sessions per server. Replace `N` below with 714982356, 318723659 and 925461387 in that order.
Each pass reports the median of its two measured trials. Count the first reasoning or text chunk as the first event.
For generation, divide completion tokens minus one by seconds from the first to last event.

```text
[run N] Write a vivid 350-word short story about a lighthouse keeper who finds a message in a bottle.
```

## Two concurrent requests

The previous README compared two builds that already used TP2. That comparison is block 1 below.
Block 2 covers the next update. Each block used its own A, B, B, A sequence on the same hardware.
The four readings are elapsed seconds for the pair. The last column combines the two streams.

| Builds and workload | A1 | B1 | B2 | A2 | Combined tokens/s A → B |
|---|---:|---:|---:|---:|---:|
| 1 · Chats | 17.5654 | 16.5126 | 16.3189 | 17.4920 | 273.9 → 292.5 |
| 1 · JSON lists | 24.8011 | 22.6689 | 22.6257 | 24.7838 | 720.4 → 788.6 |
| 2 · Chats | 16.4100 | 16.4180 | 16.5049 | 16.3679 | 292.9 → 291.7 |
| 2 · JSON lists | 22.6353 | 21.6284 | 21.7276 | 22.6844 | 788.2 → 823.9 |

1. [Integrated](https://github.com/martonsagi/basalt-p2p/commit/639e95ea3686e490e178c8f09217d8bfc74c5e71)
   → [active prefix and paired drafts](https://github.com/martonsagi/basalt-p2p/commit/f901d7465df4f75e5e39dd89e5922cf816122de3).
2. [Active prefix and paired drafts](https://github.com/martonsagi/basalt-p2p/commit/f901d7465df4f75e5e39dd89e5922cf816122de3)
   → [variable-width counters](https://github.com/martonsagi/basalt-p2p/commit/470f8fbda314f89bae44f006768089ff61753652).

The chat pair produced 4,801 total completion tokens. The two JSON lists produced 17,860. The client timed each pair
from the first submission to the last completion. Divide the total tokens across both passes by the sum of those two
durations. Every list passed field-by-field checks. Two concurrent chats changed little in the second comparison.
Repetitive records saw the largest gains in both comparisons.

<details>
<summary>Single-stream results for the same two updates</summary>

Chat and prefill were already close to their current speeds in the first TP2 comparison.
In the second comparison, support for counters that grow in width raised native JSON generation
from 702.3 to 749.4 tokens/s. Each row reports tokens/s in run order with the [native benchmark](#reproduction).

| Block and workload | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| 1 · Chat | 159.363 | 159.335 | 159.377 | 159.399 |
| 1 · Numbered JSON | 702.458 | 702.332 | 701.154 | 702.013 |
| 1 · 16K prefill | 5,811.73 | 5,803.58 | 5,815.82 | 5,811.73 |
| 1 · 32K prefill | 5,433.99 | 5,426.83 | 5,425.04 | 5,440.28 |
| 1 · 64K prefill | 4,673.02 | 4,675.35 | 4,674.68 | 4,674.02 |
| 1 · 80K prefill | 4,378.04 | 4,376.85 | 4,377.09 | 4,375.18 |
| 1 · 128K prefill | 3,584.94 | 3,583.38 | 3,583.57 | 3,583.57 |
| 2 · Chat | 159.337 | 159.286 | 159.363 | 159.348 |
| 2 · Numbered JSON | 702.344 | 749.257 | 749.545 | 702.278 |
| 2 · 16K prefill | 5,813.77 | 5,797.48 | 5,807.65 | 5,793.42 |
| 2 · 32K prefill | 5,437.58 | 5,435.79 | 5,439.38 | 5,425.04 |
| 2 · 64K prefill | 4,684.35 | 4,676.01 | 4,676.68 | 4,677.01 |
| 2 · 80K prefill | 4,379.48 | 4,379.00 | 4,376.85 | 4,375.89 |
| 2 · 128K prefill | 3,587.59 | 3,586.22 | 3,584.45 | 3,582.40 |

</details>

### Overlapping prompts

On build `470f8fbda`, a second request shared a system prompt with an active request. It reused 79,968 of 79,986
tokens and streamed its first token in **0.289 s**. In a separate case, the second request changed a code at the end
of the user text. It reused 79,872 tokens, started in **0.305 s** and returned the new code. Each is one observation
with two active slots. Use the [cold table](#cold-prompt-processing) for a new prompt.

## Reproduction

The model pack is `Muse-Glimmer-1.5-30B-NVFP4.basalt` with SHA-256
`81e22de281e86879333edc91f5a0b1c9e0bbd98c58f9a6da013921260cab385e`.
Check out the revisions linked above and [build](building.md) each one separately.
The profiling driver came from [a87cc773a6](https://github.com/martonsagi/basalt-p2p/commit/a87cc773a647e32024fed6e30e3fe3d9d956938a)
with a local high-effort profile. The driver read the modified fixtures from its own `data/bench/museglimmer` directory
and disabled community submissions. Check `engine_info.commit` for the tested engine. The top-level commit identifies the driver.

The packaged benchmark defaults use different sampling settings. To match the profile in a private benchmark build,
use `sampling_keys(1.0, o.seed)` for the two decode requests and for generation after prefill in
[`bench_sessions.cpp`](../src/program/bench_sessions.cpp). Set the sampler keys to `top_p=0.95 top_k=64`.
In the [Glimmer fixtures](../data/bench/museglimmer), change the effort marker
`34956,300,9762,38,220,36,1574` to `34956,300,9762,38,220,6506,1574` once per file.
This encodes reasoning strength 256 in place of 8. The fixtures keep their original length.
Use this profile for local comparison only. Community submissions require the stock preset.

| Fixture | High-effort SHA-256 |
|---|---|
| `conv.ids` | `8e5d5972f8729639fdc3973e62dd52aa0fa94c6713e16e93fb2be4e361f4f9b8` |
| `prefill.ids` | `58d77eb96c900921cc2aac4e89e8184a11ce12c895556f943434bbe9f99567f4` |
| `prose.ids` | `81e23734783734082a3cc9e9b54976b1f9f1b66b25d0482b9763f0e8a218f0c4` |
| `struct.ids` | `2f8007841a2d71002994ed9b2448596d53cdbf5c4dfe51e010267a382d421843` |

Use the same profiled driver and fixture directory for both engines. In the following command, `MODE` is
`split` for A and `tensor` for B. Set `ENGINE` to the corresponding absolute binary path, `PACK` to the model
and `RUN` to a new log directory for each pass. Preserve the test order.

```sh
bin/basalt-bench --engine "$ENGINE" --model "$PACK" --seed 7 --gpu 0,1 --gpu-mode "$MODE" \
  --kv nvfp4 --max-context 1048576 --max-running 4 --spec 16 --vision -o json \
  -t conv,struct -p 16384,32768,65536,80000,131072 --logs "$RUN"
```

### HTTP requests

Use the matching server files for each build and fresh caches per pass. Stream each request to
`/v1/chat/completions` with a single user message, `stream_options.include_usage` enabled and the sampling
settings above. Leave the [three controls](../README.md#controls-and-rollback) on where available.
For the paired workloads below, run the JSON pair first. Give each prompt a distinct `x-session-id`,
warm each with a one-token completion and reuse that ID only for its timed request. Start both requests together.
Check the finish reasons and validate the JSON records before comparing rates.

### Two JSON lists

Use seed 7 and a 16,384-token cap per request. Use this prompt for the first list. For the second, replace `id*37` with `id*23`. Each list must contain 200 objects.

```text
Output a JSON array of 200 objects, no prose, no fence. Keys in order: "id" (1..200), "name" ("item_"+id), "category" (cycle alpha,beta,gamma,delta), "value" (id*37), "active" (true if id even), "tags" (["t1","t2"]). Start with [ end with ].
```

### Two chats

Use seeds 41 and 7 respectively, with a 3,072-token cap per request.

```text
Explain how a compiler turns a nested loop into machine code for a curious CS student. Use one concrete example and cover optimization. About 240 words.
```

```text
A warehouse needs at least 137 items. Boxes of 23 cost 46 credits, boxes of 9 cost 17 credits. Minimize total cost, then minimize surplus. Determine the least cost and the counts of each box. Explain your reasoning briefly and check the result.
```
