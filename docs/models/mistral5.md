# Mistral 5 Nano

Mistral's **Mistral 5 Nano Preview** ([Hugging Face](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview),
under the Mistral 5 Ecosystem Open-Weight License, a modified MIT: see the checkpoint's `LICENSE.md` for its commercial
terms): 95B parameters, about 7B active a token, text and images. Runs with the same command as any model:
`basalt serve PACK`. What it supports next to the others: [models](index.md).

## Pack

The pack is [jesdga/Mistral-5-Nano-Basalt](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) on Hugging Face:

```sh
hf download jesdga/Mistral-5-Nano-Basalt Mistral-5-Nano-Preview-MXFP4.basalt --local-dir models
```

Or build it yourself from Mistral's consolidated release (`consolidated-*.safetensors`, `params.json`, `tekken.json`):

```sh
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir ./Mistral-5-Nano-Preview
python3 tools/convert/convert.py \
  --checkpoint ./Mistral-5-Nano-Preview \
  --out models/Mistral-5-Nano-Preview-MXFP4.basalt \
  --workers 16
```

`--no-vision` leaves the image encoder out. The pack is 55.15 GiB with vision.

- Routed experts: MXFP4 as released (the release's E2M1 values and power-of-two scales, packed bit-exact), each expert
  one blob of its up rows and its down rows (no gate).
- Projections the release stores with power-of-two scales per 32 values (attention, shared experts, dense MLPs, the
  indexer's queries, the MTP input projection): MXFP8 with those scales, one rounding from BF16. The DeltaProduct
  projections and the output head: MXFP8 with the smallest power-of-two scale per 32 values, one rounding from BF16.
- Routers, latent projections, decay and beta projections, the indexer's keys and head weights, the token embedding and
  the vision tower: BF16 as stored. Norms, convolutions, residual logits and router biases: F32.
- The tokenizer (Tekken) and the model's settings come from `tekken.json` and `params.json`.

## Architecture

The `mistral5` architecture (code in `src/models/mistral5`):

- **Residual:** three streams. Each sublayer reads a normed mix of them and writes its update back through learned
  read, write and retain weights (a stream forgets at most a tenth a sublayer).
- **Sublayers:** 72 in a fixed pattern: 32 DeltaProduct mixers, 8 sparse attention layers, 28 expert layers (each run
  right after the mixer before it) and 4 dense MLPs.
- **DeltaProduct:** a linear-attention state per head, three Householder steps a token, a short causal convolution in
  front, a gated group norm behind. Its state is the cache: its size does not grow with the context.
- **Sparse attention:** 16 query heads of 256 over one key and value row a position, no rotary positions. A small
  indexer (4 heads of 128) scores every earlier position and the attention reads the best 2,048 of them.
- **Experts:** 512 a layer, sigmoid router, top 10. The experts work in a latent of 768 values: the input projected down,
  each chosen expert's up rows, a capped squared ReLU, its down rows, the weighted sum normed and projected back up,
  beside a shared expert.
- **Head:** the final norm and an untied output head. A one-request decode window that needs only a greedy pick, a list of
  at most 64 tokens, or a `min_p` of 0.001 or more with no `top_k` and no `top_p`, scores every row from a 2-bit copy (240 MiB
  on the card), then exactly the rows that can be picked, with a margin ([precision](../precision/mistral5.md)).
  Other requests, batch windows, log probabilities and grammar redraws read the whole head. The start skips the copy where
  the experts, or a given `--expert-cache`, would not fit beside it.
- **Drafter:** the release's MTP block: the anchor's embedding beside the model's last state, one attention and expert
  layer of its own, the same head; it chains up to three drafts.
- **Vision:** Pixtral: 30 layers of 2,048 wide on 14 x 14 patches with 2D rotary positions; each 2 x 2 block of patches
  merged to one row and projected to the model's width. A picture's rows stand in for its `[IMG]` tokens, one row of
  `[IMG_BREAK]` closing each line and `[IMG_END]` closing the picture. Pictures keep their aspect ratio, up to 1,540
  pixels a side.

## Prompt and decode

- **Prompt:** a read longer than 320 rows on one card or with off-card experts, or 32 rows on fully resident TP2 runs in chunks
  of up to 16,384 rows. A pass takes the rows of up to three full chunks, in as many chunks as the room beside the buffers
  (counted as they are allocated) holds residual streams for, about 0.56 GiB a full chunk; when a full chunk cannot fit,
  more, smaller chunks share it. Each layer stages its experts once for the pass while each chunk keeps its own residual
  streams and positions. If even one chunk cannot fit, the engine halves its width and tries to fit the extra streams
  again at that width.
  A final tail of up to 320 rows on one card or with off-card experts, or 32 rows on fully resident TP2 stays on the decode windows.
  A last piece above that, of up to 4,096 rows, is not counted among the three chunks: it joins the read's last pass as one more
  chunk, with a stream of its own sized to it (at most about 0.14 GiB), so it does not make a pass, and a sweep of the staging, of its own.
  With more than one slot the chunks end at multiples of 16,384 positions wherever the read starts. While no slot decodes, the server
  hands the read over a pass at a time rather than a chunk at a time, so its chunks share passes as with one slot.
  The MXFP8 projections are W8A8 products on the FP8 block-scaled tensor cores (activations rounded to E4M3 per 32 values); the experts are grouped by expert on the
  int8 tensor cores against their MXFP4 bytes in place; the DeltaProduct state is kept as the rows go. Shorter reads run
  as decode windows.
- **Decode:** windows of up to 16 rows by default; one configured slot drafting three tokens verifies up to 32 rows
  in one-card, tensor, and peer modes. The projections read their weights once a window, the experts run grouped by
  expert, the attention splits each row's chosen keys in chunks and merges them, so a row's result does not depend on the
  rows beside it: drafting gives plain decoding's tokens. Where the fused greedy pick cannot run (a device
  without thread-block clusters), the drafter takes the same pick unfused instead of failing the window.

## Memory

The projections, the head and the caches sit on the main card. The embedding stays in RAM. With ample RAM, the card
can cache copies of experts held in RAM (about 270 of 512 a layer on a 32 GB card). With less RAM, the shared expert
tier can give some experts a permanent home on the card.

If the startup log shows expert homes on the main card and long prompts fall back to decode windows, a smaller
`--expert-cache` can leave room for prompt staging. This can move more experts to the file tier and slow decode.

- **Decode:** the card computes its resident experts from a table of their weights. When all experts are on the main
  card, windows skip the host hand-off and the copy of routing choices to the CPU. If the tier gives up slots,
  subsequent windows resume the hand-off as needed. Fully resident windows count one hit per selected
  expert per verification row, including rejected rows. The host path counts each distinct expert once
  per layer and window. Absolute lookup counts can therefore differ with drafting. Rows routed to the CPU pool go
  through mapped memory while the card computes its own. When there is room for copies, experts a conversation keeps
  routing to can replace cached copies of experts it stopped using.
  For sustained drafting on one discrete GPU with a single slot and automatic placement, spare VRAM can
  temporarily hold the drafter's remaining RAM experts, then those of up to four early routed layers.
  Each layer switches over after its copies finish. Prompt staging, KV pressure and sleep return the space.
  Fixed expert placement, file-backed experts and `--reproducible` disable these copies.
- **Prompt:** when peer prefill runs a single chunk on both cards, each card computes its resident experts and
  only host weights need staging. Otherwise the main card stages off-card experts two layers ahead of the products.
  Experts on a second card travel directly when peer access and a test copy succeed,
  otherwise through a page-locked host buffer. When direct peer copies are active, staging uses `cudaMalloc` memory outside
  the borrowed arena when free memory above the tier floor allows it, falling back to the borrowed arena when memory is tight.
  During long reads, small device writes help keep peer memory clocks up between transfers.
  The expert hidden rows reuse the mixer's projection buffer, and DeltaProduct and
  sparse attention share scratch because only one runs in each block. The buffers and staging can borrow VRAM from
  cached copies until decode starts. Expert homes stay in place. If even a 512-row chunk cannot fit, the engine
  returns the borrowed memory and reads the remaining rows in smaller decode windows. This is slower and logs a warning.
  When experts keep homes on the main card, the tier reserves room for at least an 8,192-row chunk plus the staging of
  the experts off the card (two layers' copies ahead), as DeepSeek41 and ERNIE55 do for their homes, and
  elastic KV growth tries to leave that room free above `--vram-reserve-mib` (less what an open prompt's buffers already
  hold), shrinking cached copies first, and uses that room down to `--vram-reserve-mib` rather than refusing a
  conversation when no borrowable copies remain;
  16,384-row chunks run when more free memory is available. On a card where the reserve does not fit beside every
  expert, fewer experts keep VRAM homes and the rest move to RAM or the file tier; `--expert-cache` still caps the homes
  exactly. A card holding only copies keeps no such room: a prompt borrows the copies.
  For text-only loads with one GPU and one running slot, if even two layers of staging cannot fit after loading the weights,
  the planner skips the prompt reserve and can keep expert homes for decode. Prompts then use decode windows.
  The context budget and VRAM floor still apply. With `--vision dynamic`, the planner keeps the staging reserve
  because the image encoder can borrow VRAM from expert copies but cannot borrow it from fixed homes.
- **Repeated documents** can use one extra checkpoint in a single text session with room for at least four checkpoints
  (`--prompt-cache` at least 4) and `--prompt-cache-root` from 1 to 256. On the first read of a single user turn, the
  server saves the prefix through the newline before a final line of 4 to 64 tokens that contains `?` or starts
  with `Task:`, `Query:` or `Request:` followed by one space and text, as in `Task: Return the invoice total.` The prefix must
  span at least 384 tokens from the user marker and the newline must end a token. After restoring a system prompt of
  at least 256 tokens, the server saves a repeated prefix of at least 256 more tokens when the changed suffix is
  1 to 128 tokens long. A later question can reuse that prefix if the tokens match exactly. This uses an existing cache slot and can change
  prompt chunk boundaries, so reproducible mode skips the extra checkpoint.
- **Edits near the end of a document** can reuse an earlier pass with `--late-edit-checkpoint` (off by default).
  This requires the repeated-document settings above, a spare checkpoint block, no separate system checkpoint
  and no RAM or disk conversation tier. On a first read from the start, the server can save one completed pass
  covering at least 32,768 tokens with 8,192 to 49,152 tokens left before the question. This adds a synchronous
  copy of the running state to host memory even if the document is never edited. The server also keeps the
  prefix IDs. After an edit beyond that point the unchanged prefix can be restored and the revised document
  reused for another question. With the option off, ordinary document checkpoints work as before.
- **Context memory** includes a KV row and an indexer row for each sparse attention layer at each position. The
  DeltaProduct state has a fixed size per slot. With `--kv nvfp4` the target uses NVFP4 on both cards.
  MTP keeps its own KV rows in BF16 in tensor mode and uses NVFP4 with an NVFP4 target in peer mode
  and on one card. Run `--gpu-plan` with the intended `--spec`, `--max-context` and `--max-running`
  to include the per-slot state, the shared context and the scratch space on each card.
  With one slot on one card or with a tensor pair, automatic expert copies can use the space for cells
  beyond the default context until the conversation needs it. Startup checks that the full context fits.
  Fixed placements and expert homes still reserve the full amount.
- **Host KV (`--kv-resident host`):** keeps the small indexer keys in VRAM and backs the larger SDSA KV rows in pinned host
  RAM mapped via NVIDIA host NUMA VMM, staging them incrementally during prompt prefill. At `--max-context 1048576` with
  `--kv fp8`, this shrinks the KV pool from `5,581` to `1,361 MiB` (`-4.12 GiB`), freeing VRAM for more resident expert homes
  (e.g., `133` -> `185` experts/layer on a 32 GiB card). Tradeoff: reads over PCIe add latency during long-context prefill
  and decode (~`10%` prefill and ~`14–31%` decode slower depending on placement and context length), so use it when you need
  more VRAM for experts or longer contexts rather than peak single-slot speed.
- **Reserve:** 512 MiB of the card stay free beside the copies (`--vram-reserve-mib`), for the kernels loaded at their
  first launch, the prompt products' pools and the graphs. When RAM holds all experts and only some copies fit back
  after a prompt, the tier leaves room for kernel modules without reserving the session a second time.

### Lending VRAM

With one running slot and a segmented, unfrozen expert cache, the server advertises `vram.elastic` in
`GET /v1/status`. Send `{"reserve_mib": 5376}` to [`POST /v1/vram`](../running.md#lending-vram-post-v1vram)
to ask for 5376 MiB of free space on the main card. Wait for the resize to apply before starting the other
workload. Send `{"reserve_mib": null}` after it finishes to return to the startup reserve.

Raising the reserve above the startup value first backs the slot's full context. A large context leaves fewer
expert copies to lend and can make the request too large. While the reserve is raised, prompt staging borrows
from the remaining copies one layer at a time. Long prompts can slow down or fall back to decode windows.
The reserve is a free-memory target at resize time. Other processes can use that memory.

## Chat format

The v15 Mistral format: `[SYSTEM_PROMPT]`, the tools as JSON in `[AVAILABLE_TOOLS]` and the reasoning effort in
`[MODEL_SETTINGS]` before the first user turn, `[INST]` user turns, the reply's reasoning between `[THINK]` and `[/THINK]`,
tool calls as `[TOOL_CALLS]name[ARGS]{json}`, and tool results in `[TOOL_RESULTS]`. Earlier replies keep their reasoning.
Consecutive user messages are one `[INST]` turn and consecutive assistant messages one reply, their texts a blank line
apart. A user turn of text and then one picture is rendered with the picture first. A system message after the first is a
`[SYSTEM_PROMPT]` of its own in its place, also after a reply, where the release's tokenizer refuses one. After a tool
result, where the tokenizer refuses one too, it is a user message.

- Reasoning effort: `low`, `high` (the default) and `max`. `minimal` is `low`, `medium` is `high`, `xhigh` is `max`. The
  model always reasons first; `none` asks for `low`.
- Tool calls: one `[TOOL_CALLS]name[ARGS]{json}` per call, several in one reply; the reply's thinking comes back as
  `reasoning_content` and the calls as `tool_calls`, whole or streamed. `tool_choice` `required` or a named function opens the
  call for the model; `none` leaves the tools out of the prompt. When the request offers no tools, a call stays in the
  thinking or answer as text. In a stream, each call is sent when the next call
  starts or the reply ends. At a normal stop, missing or malformed arguments, including non-finite numbers and a key
  repeated in one object, fall back to answer text, as does a call naming no tool of the request. If all calls were
  rejected and one swallowed a second `[TOOL_CALLS]` and `[ARGS]` control-token
  header, the server leaves the rejected calls out of the retry prompt, keeps the preceding reasoning and prose,
  and asks the model to try again once. Neither fragment runs. A valid call anywhere in the reply prevents the retry.
  The retry needs room for the note and at least 64 more tokens, with no forced call or stop strings.
  If the retry stops or hits the token limit without an answer or a call, the original rejected text appears once.
  If the server already closed the thinking block, it keeps the text fallback. Quoting the same characters
  as ordinary text is fine.
  The server drops a call cut short by the token cap. A call with no parameters needs an explicit `{}`.
  While a call is buffered, Chat Completions sends empty deltas and Messages sends `ping` events to keep the stream alive.
- Structured output: a `json_schema` response format writes the request's schema into `[MODEL_SETTINGS]` beside the effort,
  and `json_object` the schema of any object or array, as the release's tokenizer does. The grammar holds the reply to the
  format as before.
- Stops: `</s>` ends a reply. Sampling options are the server's (`temperature`, `top_p`, `min_p`, `seed`, penalties, `logit_bias`,
  `stop`); greedy is `temperature` 0.

## Vision

`--vision dynamic` is the one image mode: the encoder runs in the engine, on the main card, with its weights (3.1 GiB) staged in
page-locked RAM; a picture borrows up to 0.85 GiB of the card from the expert copies while it is encoded and gives them back
when the answer starts. `--vision cpu` and a GPU number (the sidecar) are refused; without `--vision` a request with an image
gets a 400. A picture is read at its own aspect ratio, up to 1,540 pixels a side, one row of the model's width for each 28 x 28
pixel cell, so a 448 x 336 picture is 192 rows plus 12 line breaks, and a 1,316 x 1,080 one about 1,900.

Checked on a short set of pictures (shapes and colours, printed text, a chart, a CPU graph, a diagram, a 56-pixel square): every
answer names what the picture shows; two pictures in one turn keep their order; a picture in an earlier turn is answered from two
turns later; decode speed after the pictures is within a few percent of what it was before them. `tools/mistral5_vision_gate.py`
runs them against a server; the encoder's rows against a float32 reference of the tower
([precision](../precision/mistral5.md#where-each-stage-rounds)) with `tools/mistral5_vision_parity.py`.

## Long prompts

A passphrase hidden in numbered filler text and asked for at the end came back exactly at about 100K, 250K and 1,035,000
tokens of prompt (at 10%, 50% and 90% of the filler at the first two, 30% at the last), greedy, with `--max-context` set to the
length. `tools/mistral5_long_gate.py` runs it against a server. The DeltaProduct layers carry no cache that grows with the
context, and each sparse attention layer reads its best 2,048 keys, so a long read costs the cells above and a prompt-read
rate that falls with the length.

## Two cards

With one verified peer matching the build's compute capability, `peer-prefill` defaults to `on`. For reads that fit one
prompt chunk (up to 16,384 rows), the peer computes its own routed experts and writes the FP32 results into their
original choice slots on the main GPU. When there is room on the peer, it stores the results locally and sends
complete rows in a separate scatter on the same stream. A single scratch buffer serves successive slices. With
less room the down product writes directly to the main card. The main GPU combines the rows in the usual order.
Larger passes reuse staged weights across chunks. Insufficient peer scratch space or an unverified link also
selects staging. To always stage weights,
set `"peer-prefill": "off"` on the model in Config and restart the server. Prompt memory loans can change
expert cache residency and sampled continuations.

On a tensor pair with P2P, NVFP4 KV and experts in RAM, the same switch controls how a single request reads a prompt.
A multi-slot server can group up to two grid intervals while no other request runs. A short tail can ride with the
last group. A new request may wait until the end of that group. With several requests running, the usual 16,384-row
grid applies. With a wide verification window the server can also read up to 1,536 rows in windows, so it only fetches
the selected experts. On very long reads, the tensor indexer can score a group of rows against successive key ranges
and merge the selected positions. This reuses the existing prompt buffers. If the candidate lists do not
fit, the indexer keeps its original row grouping. Set `peer-prefill` to `off` to restore the previous prompt
schedule on a tensor pair. The token sequence at a fixed seed can change when a different kernel reads the prompt.

`--gpu-mode peer` puts the experts on up to five peer cards beside the main one; the speed tables below use one peer. With
one peer it holds every layer's experts it has room for. With two or more, each peer holds a share of every layer's experts, the
bytes it would hold in a block of layers, so a layer's work runs on all the peers at once. A layer split (`--gpu-mode split`) is not available, and a start that asks for it or for a seventh card is refused.
A peer trades activations with the main card over PCIe on every token, so its link sets what it adds: the tables below have
both cards on PCIe 5.0 x8, where the peer adds about 7% to conversation decode, and a [community run](../community.md) with the
peer on PCIe 4.0 x4 (6.8 GB/s) decoded 17% slower than the main card alone.

`--gpu 0,1 --gpu-mode tensor` splits every layer between two cards ([tensor mode](../configuration/gpus.md#tensor-mode)): half
the DeltaProduct heads and half the sparse attention's query heads on each (the KV and indexer rows whole on both), half the
MLP and shared-expert rows, the latent up-projection by its inner dimension, and the output head in 128-row stripes. The
draft head is split the same way, its spare context rows on the second card. Each routed expert lives whole on one card or
the other (the hot ones, half the drafter's layer on each), every expert stays in pinned RAM, and the first card's CPU pool
computes the ones neither card holds. Both cards read every token; the sums cross over P2P, or pinned host memory when CUDA
reports no peer access (`--diag-tensor-link host|p2p` picks one). The slots share a context pool. Use `--max-running` to
set the number of simultaneous requests. `--vision` loads the image encoder on demand when the pack includes it
(`"vision": "dynamic"` in a server preset). Leave `--kv-pool` unset and use the shipped subset vocabulary with MTP.
Use separate conversation directories to keep each preset's cache available. Switching between tensor and peer placement, KV formats or
drafter layouts starts a fresh disk cache. Live expert promotion can change seeded replies even within one mode.

On a P2P tensor pair with NVFP4 KV, `compact-sampling` defaults to `on`. When a request runs alone,
each vocabulary shard can rescore candidates within seven logits of its best score using the same margin
as the single-card sampler. This covers plain `min_p` at or above `exp(-7)` with `top_p` set to 1,
no `top_k` limit and no penalties, masks or biases. Requests for logits keep the full projection.
A lone request can also try the compact sampler on a multi-slot server. If its scratch space runs out
or its candidate list is too long, the general sampler handles that draw. The sampling settings stay
the same. Use `"compact-sampling": "off"` in Config and reload to restore the previous tensor path.

`mistral5_tp2_parity <pack>` checks it against one card (it skips without two GPUs).

On Windows the RAM experts are pinned through host VMM, and the shared mapping's limit follows the cards' free memory
(`(free - 512 MiB) x 24`). A peer filled to its reserve leaves room for only part of the RAM tier, and the layers left pageable
are copied to the main card at about half the rate in every prompt chunk and keep their experts on the CPU in decode. So with
one peer and the default `--peer-reserve-mib`, the start leaves the peer enough extra headroom for the limit to cover the RAM
tier, or as much of it as the host budget allows (the log line `peer headroom for prompt copies: N MiB extra`). On two 16 GB
cards that is about 550 MiB, 174 fewer experts on the peer. An explicit `--peer-reserve-mib` is used as given.

With ample RAM the main card holds copies only, made from RAM. Beside a peer, RAM also holds the hottest experts the peer homes, as many a
layer as the main card has copy slots and the free RAM at the start has room for, so every copy slot fills and the main card serves more
lookups itself. That takes more RAM (the start line "RAM expert tier" gives it); a start with less free RAM holds fewer, and says so.

## Flags

- `--max-context N`: default 32,768, 1,024 up to 1,048,576 (the model's training length; there is no scaling to go past it).
- `--spec N` sets the MTP window. The default 4 means an anchor and three drafts. Values below 2 skip the drafter.
  A single slot on one card or a tensor pair can verify longer greedy lookups when the KV pages are already mapped.
- `--series-draft on` is the default with NVFP4 KV and three drafts on a peer or tensor pair. A request running
  alone can verify up to 31 proposed tokens from repeated records, copied fields or numbered sequences. The
  grammar checks a constrained proposal before verification. Only tokens accepted by the target are emitted.
  This reserves a larger verification buffer on multi-slot servers and can change sampled replies at the same seed.
  Choose `off` in Config and restart the model to restore ordinary lookup and the original buffer size.
- `--kv fp8|int8|nvfp4` selects the target attention cache format. The default is FP8.
- `--diag-tensor-link host|p2p`: with `--gpu-mode tensor`, the link the two cards' sums use (default: P2P when both cards
  have peer access, else host memory).

## Speed

`basalt-bench`, `--kv int8`, `--seed 1`, the default `--max-context`, one request at a time, each row a cold engine (the mean of
two runs). RTX 5090 at 400 W alone, and with an RTX 5060 Ti at 180 W as a peer (`--gpu 0,1 --gpu-mode peer`).
Decode, tok/s (the fixtures are `conv`, `struct` and `prose`):

| Cards | Drafter | Conversation | Structured output | Prose |
| --- | --- | ---: | ---: | ---: |
| 5090 | off (`--spec 0`) | 269 | 269 | 271 |
| 5090 | MTP (`--spec 4`, the default) | 401 | 1,770 | 372 |
| 5090 + 5060 Ti | off (`--spec 0`) | 255 | 255 | 252 |
| 5090 + 5060 Ti | MTP (`--spec 4`, the default) | 366 | 1,222 | 367 |

Prompt read, tok/s (the same tool and flags, the default drafter, `-p 16384` and `-p 65536`):

| Cards | 16K tokens | 64K tokens |
| --- | ---: | ---: |
| 5090 | 14,565 | 15,986 |
| 5090 + 5060 Ti | 13,730 | 15,894 |

The 5090 alone is the faster choice on this PC, whose RAM holds every expert: the smaller second card slows decode and the 16K
read. Drafted conversation rows move by about 5% between two runs.

The 5060 Ti alone (`--gpu 1`, same flags) decodes 87 / 86 / 87 tok/s without the drafter and 115 / 503 / 109 with it, and reads a
16K prompt at 5,627 tok/s.
