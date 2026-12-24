# Basalt P2P benchmark workloads

The [results in the fork README](../README.md#measured-results) compare two checkpoints on the same hardware.
A is [639e95ea36](https://github.com/martonsagi/basalt-p2p/commit/639e95ea3686e490e178c8f09217d8bfc74c5e71).
B is [f901d7465d](https://github.com/martonsagi/basalt-p2p/commit/f901d7465df4f75e5e39dd89e5922cf816122de3).
Both used P2P and an unchanged undervolt with a driver limit of 180 W on each card.
The four passes ran in A, B, B, A order.

## Test setup

Linux, driver 610.57.04, CUDA 13.3, two RTX 5060 Ti 16 GB GPUs in order 0,1 with equal tensor shares and no weight spill.
Glimmer 30B NVFP4, NVFP4 KV, DFlash 2 with 16 draft tokens, vision enabled, four slots and a configured context
of 1,048,576 positions. Sampling used temperature 1.0, top-p 0.95, top-k 64 and high reasoning effort.

| Raw measurement in run order | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| Chat pair, 4,801 tokens, wall seconds | 17.5654 | 16.5126 | 16.3189 | 17.4920 |
| JSON pair, 17,860 tokens, wall seconds | 24.8011 | 22.6689 | 22.6257 | 24.7838 |
| Native conversation, tokens/s | 159.363 | 159.335 | 159.377 | 159.399 |
| Native structured, tokens/s | 702.458 | 702.332 | 701.154 | 702.013 |
| Cold 16,384, input tokens/s | 5,811.73 | 5,803.58 | 5,815.82 | 5,811.73 |
| Cold 32,768, input tokens/s | 5,433.99 | 5,426.83 | 5,425.04 | 5,440.28 |
| Cold 65,536, input tokens/s | 4,673.02 | 4,675.35 | 4,674.68 | 4,674.02 |
| Cold 80,000, input tokens/s | 4,378.04 | 4,376.85 | 4,377.09 | 4,375.18 |
| Cold 131,072, input tokens/s | 3,584.94 | 3,583.38 | 3,583.57 | 3,583.57 |

Each HTTP pass used a fresh cache. Before timing each pair, the client warmed each request with a one-token completion. Two clients streamed concurrently
through `/v1/chat/completions`. The chat pair combined a compiler explanation and a packing problem
(seeds 41 and 7, limit 3,072 each). The JSON pair generated two 200-object lists (seed 7, limit 16,384 each).
Aggregate throughput divides both streams' completion tokens, including reasoning, by elapsed wall time across both
requests. The two passes per build used fixed prompts, so results can vary with workload.

The native tests measure decode separately from prompt processing. Both engines used the same high-effort
benchmark harness with `-t conv,struct -p 16384,32768,65536,80000,131072 --seed 7`. All 20 prompt reads started
without prefix reuse. The stock benchmark defaults differ from this profile.

## Repeating the HTTP workloads

Use the [NVFP4 pack](models/museglimmer.md#pack) with SHA-256
`81e22de281e86879333edc91f5a0b1c9e0bbd98c58f9a6da013921260cab385e`.
Run the JSON pair first, then the chat pair. Give each prompt a distinct `x-session-id` and reuse that ID
only between its warm-up and timed request. Send one user message with `stream` and `stream_options.include_usage`
enabled. Let the reasoning temperature inherit the response temperature. Keep the three [Glimmer controls](../README.md#controls-and-rollback)
on. Record the time from launching the pair until both streams finish. Check both finish reasons and validate
the JSON records before comparing rates. Each HTTP rate in the README uses the sum of tokens divided by the sum of
elapsed seconds for the two passes of the same build. Native rates are the arithmetic mean of the two runs.

### Two JSON lists

Use this prompt for the first list. For the second, replace `id*37` with `id*23`. Each list must contain 200 objects.

```text
Output a JSON array of 200 objects, no prose, no fence. Keys in order: "id" (1..200), "name" ("item_"+id), "category" (cycle alpha,beta,gamma,delta), "value" (id*37), "active" (true if id even), "tags" (["t1","t2"]). Start with [ end with ].
```

### Two chats

```text
Explain how a compiler turns a nested loop into machine code for a curious CS student. Use one concrete example and cover optimization. About 240 words.
```

```text
A warehouse needs at least 137 items. Boxes of 23 cost 46 credits, boxes of 9 cost 17 credits. Minimize total cost, then minimize surplus. Determine the least cost and the counts of each box. Explain your reasoning briefly and check the result.
```
