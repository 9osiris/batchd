batchd - continuous batching for llm inference [educational project]

disclaimer:
this is a scheduler, not a model server. there is no real model in
here, the "model" is a hash function that returns a deterministic
token, and the steps are logical, not wall clock. i built it to
understand how continuous batching actually works, not to serve
anything. dont use it for real inference.

why i made this:
every model i care about runs more than one sequence at a time, and
the naive way is to run them one after another and waste the whole
batch on padding. the real servers admit sequences as they arrive,
prefill them in chunks against a token budget, then decode one token
per step for everything running at once. the interesting part is the
kv memory: blocks are the currency, a long prompt eats a bunch of
them, and when decode needs one more block and none is free,
something has to get evicted and recomputed. i wrote the scheduler
first, then found the livelock the honest way: my first version let
prefill preempt too, and two long sequences kept evicting each other
forever, neither one ever decoding past its first token. prefill now
waits for a roomier step and only decode preempts, which is how the
real systems avoid it. c++ because the inference lane is c++ now:
tokkit turns text into tokens, flash mixes them, kvblocks caches the
keys and values, batchd is the scheduler that decides which
sequences get to run together. decode runs before prefill each step
now, so a big prefill chunk cant eat the whole step budget and
starve decode: the old order is still there behind
--no-decode-priority if you want to see the difference. the tight
bench tells it plainly, 128-token budget and 64 blocks: decode
priority on finishes in 368 steps at tpot 1.00 with 769 preemptions,
off it takes 437 steps at tpot 1.19 with 1054. ttft still fights
tpot, a long prompt still waits for its turn, but decode never
stalls behind a prefill anymore.

the guide:
build it:
  make

run the tests:
  make test

watch a small workload step by step:
  ./batchd demo

bench a bigger workload:
  ./batchd bench --seqs 64 --prompt 128
  ./batchd bench --seqs 64 --prompt 128 --max-batch-tokens 128 --max-blocks 64
  ./batchd bench --seqs 64 --prompt 128 --shared-prefix 64

check the invariants on a fixed workload:
  ./batchd verify

flags:
  demo takes --max-batch-tokens and --max-blocks.
  bench takes --seqs, --prompt, --max-tokens, --max-batch-tokens,
  --max-blocks, --seed, --shared-prefix. prompt lengths jitter around
  the base so the batch is uneven, like real traffic, and stay
  deterministic per seed. --shared-prefix N makes groups of four
  share the first N tokens of their prompt, like a common system
  prompt, so bench shows what prefix caching is worth. both take
  --no-decode-priority, which runs prefill before decode like the
  old versions did, so you can see what decode priority buys.

how it works:
  a step has a token budget. waiting sequences get admitted while the
  running batch has room, then decode runs first: one token per
  running sequence that already prefilled, skipping the ones that
  just got their first token. prefill then runs in submit order,
  chunked to whatever budget is left, and a sequence that finishes
  prefill emits its first token in the same step. decode first is
  the default and is what keeps tpot at 1.0 even while long prompts
  are prefilling; turn it off with --no-decode-priority and prefill
  runs first instead, the old order, where a big prefill chunk eats
  the budget and decode waits. kv blocks are 16 tokens each by default. a
  sequence that needs a block for decode and finds none free preempts
  the youngest other running sequence, which goes back to waiting
  with its progress wiped and recomputes when admitted again.
  metrics are per sequence: ttft is steps from arrival to first
  token, tpot is steps per output token after the first. run() caps
  at 100000 steps so a stuck config (chunked prefill off and the
  budget smaller than the longest prompt, or blocks too small to hold
  one prompt) stops instead of spinning forever.

prefix sharing:
  sequences that start with the same prompt (a system prompt, a
  few-shot header) can share the kv blocks for that start instead of
  each allocating their own. submit takes a prefix length and a
  prefix id, sequences with the same id share the first prefix_len
  tokens. only whole blocks are shared, the tail of a prefix that
  does not fill a block stays private, and the same id with a
  different length is a different prefix. the first sequence to
  prefill past the shared part registers those blocks in a cache,
  later sequences with the same id attach to it, skip computing the
  shared tokens, and hold the blocks by refcount. the entry frees
  when the last sequence lets go, either by finishing or by being
  preempted. a preempted sequence drops its hold and re-attaches
  when it is admitted again, if the entry is still alive. a sequence
  whose whole prompt is shared gets its first token without any
  prefill compute. bench --shared-prefix 64 on 64 seqs skips 3072
  prompt tokens (4832 computed instead of 7904) with 48 cache hits.

decode priority:
  decode runs before prefill each step, so the one token per
  decoding sequence comes out of the budget first and prefill gets
  the rest. the config flag is decode_priority, on by default, and
  demo and bench take --no-decode-priority for the old order. a
  sequence whose whole prompt was cached still gets its first token
  for free from the prefill pass, decode skips it until then. the
  fixed workload in verify covers both orders: a 4-token prompt
  decoding 8 tokens next to a 200-token prefill under a 16-token
  budget finishes on step 7 with priority on, step 18 with it off.
  tight bench (--max-batch-tokens 128 --max-blocks 64, 64 seqs):
  368 steps, mean tpot 1.00, 769 preemptions with priority on,
  437 steps, mean tpot 1.19, 1054 preemptions with it off. fewer
  steps and fewer preemptions because sequences that decode on time
  finish sooner and free their blocks earlier.

follow-ups:
  priority lanes for short prompts.
