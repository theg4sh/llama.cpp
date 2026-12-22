# Speculative Decoding

llama.cpp supports speculative decoding, a technique that can significantly accelerate token generation by predicting multiple tokens ahead of the main model.

[Speculative decoding](https://en.wikipedia.org/wiki/Transformer_(deep_learning)#Speculative_decoding) leverages the fact that computing n tokens in a batch (as in prompt processing) is more efficient than computing n sequentially (as in response generation). By generating draft tokens quickly and then verifying them with the target model in a single batch, this approach can achieve substantial speedups when the draft predictions are frequently correct.

## Implementations

The `llama-server` application supports several implementations of speculative decoding. An implementation with draft model can be mixed with an implementation without draft model.

### Draft Model (`draft`)

A much smaller model (called the _draft model_) generates drafts.
A draft model is the most used approach in speculative decoding.

### EAGLE-3 (`draft-eagle3`)

EAGLE-3 uses a small draft model that reads the target model's hidden states to predict the next tokens, so it
reaches higher acceptance than a standalone draft model of the same size. The draft is a one-layer transformer
trained for a specific target model; it shares the target model's tokenizer and, optionally, uses a reduced draft
vocabulary with its own `lm_head`, which is mapped back using a `d2t` table.

Convert the EAGLE-3 checkpoint with `--target-model-dir` so it inherits the target's tokenizer and the layer
indices to read. Both the SpecForge `LlamaForCausalLMEagle3` and the vLLM/AngelSlim `Eagle3LlamaForCausalLM`
checkpoint formats are supported (for example [`AngelSlim/Qwen3-4B_eagle3`](https://huggingface.co/AngelSlim/Qwen3-4B_eagle3)
for `Qwen/Qwen3-4B`):

```bash
python convert_hf_to_gguf.py AngelSlim/Qwen3-4B_eagle3 \
    --target-model-dir Qwen/Qwen3-4B --outtype bf16 --outfile Qwen3-4B-eagle3.gguf

llama-server -m Qwen3-4B.gguf -md Qwen3-4B-eagle3.gguf --spec-type draft-eagle3
```

Supported EAGLE-3 draft models include:

- [yuhuili/EAGLE3-LLaMA3.1-Instruct-8B](https://huggingface.co/yuhuili/EAGLE3-LLaMA3.1-Instruct-8B)
- [yuhuili/EAGLE3-LLaMA3.3-Instruct-70B](https://huggingface.co/yuhuili/EAGLE3-LLaMA3.3-Instruct-70B)
- [RedHatAI/gemma-4-31B-it-speculator.eagle3](https://huggingface.co/RedHatAI/gemma-4-31B-it-speculator.eagle3)
- [RedHatAI/gemma-4-26B-A4B-it-speculator.eagle3](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-speculator.eagle3)
- [Tengyunw/qwen3_8b_eagle3](https://huggingface.co/Tengyunw/qwen3_8b_eagle3)
- [Tengyunw/qwen3_30b_moe_eagle3](https://huggingface.co/Tengyunw/qwen3_30b_moe_eagle3)
- [AngelSlim/Qwen3-1.7B_eagle3](https://huggingface.co/AngelSlim/Qwen3-1.7B_eagle3)
- [AngelSlim/Qwen3-4B_eagle3](https://huggingface.co/AngelSlim/Qwen3-4B_eagle3)
- [AngelSlim/Qwen3-8B_eagle3](https://huggingface.co/AngelSlim/Qwen3-8B_eagle3)
- [AngelSlim/Qwen3-14B_eagle3](https://huggingface.co/AngelSlim/Qwen3-14B_eagle3)
- [AngelSlim/Qwen3-32B_eagle3](https://huggingface.co/AngelSlim/Qwen3-32B_eagle3)
- [AngelSlim/Qwen3-a3B_eagle3](https://huggingface.co/AngelSlim/Qwen3-a3B_eagle3)
- [RedHatAI/gpt-oss-20b-speculator.eagle3](https://huggingface.co/RedHatAI/gpt-oss-20b-speculator.eagle3)
- [lmsys/EAGLE3-gpt-oss-120b-bf16](https://huggingface.co/lmsys/EAGLE3-gpt-oss-120b-bf16)
- [nvidia/gpt-oss-120b-Eagle3-long-context](https://huggingface.co/nvidia/gpt-oss-120b-Eagle3-long-context)

For the full and up-to-date list of supported models, see #18039.

### DFlash (`draft-dflash`)

DFlash produces an entire block of draft tokens in a single forward pass (block diffusion) and
injects the target model's hidden states into the draft model's attention, instead of drafting one
token at a time. This keeps the draft model small while making drafting GPU-friendly. Unlike EAGLE-3
(a single-layer autoregressive draft), the DFlash draft uses several transformer layers but emits a
whole block per draft step.

The draft is a small block-diffusion model trained for a specific target (for example
`z-lab/Qwen3-4B-DFlash` for `Qwen/Qwen3-4B`). Convert it with `--target-model-dir` so it inherits the
target's tokenizer and token embeddings:

```bash
python convert_hf_to_gguf.py z-lab/Qwen3-4B-DFlash \
    --target-model-dir Qwen/Qwen3-4B --outtype bf16 --outfile Qwen3-4B-DFlash.gguf

llama-server -m Qwen3-4B.gguf -md Qwen3-4B-DFlash.gguf \
    --spec-type draft-dflash --spec-draft-n-max 15 -fa on --jinja
```

`--spec-draft-n-max` is clamped to the draft model's trained block size.

DFlash2, DSpark and LiliCorr drafts are DFlash backbones with a head on the block, and the head is read from the draft model.
`draft-dflash` runs each of them with the driver of its head.
The other spec types must match the head of the draft model: `draft-dspark` needs the Markov head, `draft-dflash2` the candidate selector and `draft-lilicorr` the candidate scorer. On a mismatch, speculative decoding is not initialized.
Without `--spec-type`, the type is detected from the draft model.

See:

- #22105

### DFlash2 (`draft-dflash2`)

[DFlash2](https://inco.ai/blog/dflash2/) adds a local convolution to the DFlash layers and a _candidate selector_ on the block.

DFlash2 drafts convert like DFlash drafts, with `--target-model-dir`:

```bash
python convert_hf_to_gguf.py <dflash2-draft-dir> \
    --target-model-dir <target-model-dir> --outtype bf16 --outfile DFlash2.gguf

llama-server -m target.gguf -md DFlash2.gguf \
    --spec-type draft-dflash2 --spec-draft-n-max 7 -fa on --jinja
```

`--spec-draft-p-min P` truncates the draft at the first step whose selector probability falls below `P`.

With `--spec-draft-sampling probabilistic`, the draft samples the path at the request's temperature
and the target verifies it by rejection sampling.

See:

- #27816, #30663

### DSpark (`draft-dspark`)

[DSpark](https://arxiv.org/pdf/2607.05147) extends DFlash with a semi-autoregressive _Markov head_: the draft still emits a whole
block per forward pass, but each block position's logits are biased by a low-rank term keyed on
the previous token, chained in-graph across the block. This keeps drafting at one decode per
block while recovering some of the left-to-right signal that pure block diffusion loses.

The draft is a small DeepSpec checkpoint trained for a specific target (for example
[`deepseek-ai/dspark_qwen3_4b_block7`](https://huggingface.co/deepseek-ai/dspark_qwen3_4b_block7)
for `Qwen/Qwen3-4B`). Convert it with `--target-model-dir` so it inherits the target's tokenizer
and token embeddings:

```bash
python convert_hf_to_gguf.py deepseek-ai/dspark_qwen3_4b_block7 \
    --target-model-dir Qwen/Qwen3-4B --outtype bf16 --outfile Qwen3-4B-DSpark.gguf

llama-server -m Qwen3-4B.gguf -md Qwen3-4B-DSpark.gguf \
    --spec-type draft-dspark --spec-draft-n-max 7 -fa on --jinja
```

`--spec-draft-n-max` is clamped to the draft model's trained block size.

`--spec-draft-p-min P` truncates each drafted block at the first position whose predicted
acceptance (from the draft's confidence head) falls below `P` (default 0 = disabled).
Values above 0 require a draft with a confidence head.

Inkling 2 ships its DSpark drafter as `mtp.safetensors` in the model directory. Export it from a local
checkpoint with `--dspark`; the converter also reads the target's lm head and embedding norm from there:

```bash
python convert_hf_to_gguf.py /path/to/Inkling-2-Mini --dspark --outtype bf16 --outfile Inkling-2-Mini-DSpark.gguf

llama-server -m Inkling-2-Mini.gguf -md Inkling-2-Mini-DSpark.gguf \
    --spec-type draft-dspark --spec-draft-n-max 3 -fa on --jinja
```

The Inkling 2 drafter supports `--spec-draft-sampling probabilistic`:
at a positive request temperature, each drawn token conditions the next one, and the target verifies the draft by
rejection sampling.

Currently only drafts with a Qwen3 backbone are supported; support for other backbones
(e.g. Gemma4) is planned.

DSpark drafts exported in the [speculators](https://github.com/vllm-project/speculators) format
(for example [`RedHatAI/gemma-4-31B-it-speculator.dspark`](https://huggingface.co/RedHatAI/gemma-4-31B-it-speculator.dspark))
convert the same way.

See:

- #25173

### LiliCorr (`draft-lilicorr`)

[LiliCorr](https://arxiv.org/pdf/2608.20530) puts a _candidate scorer_ on the DFlash block: a small transformer over the top-k candidates
of each block position, conditioned on the target's hidden state at the last position, scores the paths through the block like the DFlash2 selector.

LiliCorr drafts (`LiLiCorrDraftModel`) convert with `--target-model-dir`:

```bash
python convert_hf_to_gguf.py <lilicorr-draft-dir> \
    --target-model-dir <target-model-dir> --outtype bf16 --outfile LiliCorr.gguf

llama-server -m target.gguf -md LiliCorr.gguf --spec-type draft-lilicorr -fa on --jinja
```

`--spec-draft-p-min P` truncates the draft at the first step whose scorer probability falls below `P`.

See:

- #30506

### Experimental graph words (`hyperword`)

```sh
llama-server -m model.gguf --spec-type hyperword --spec-hyperword-history 4096 --spec-draft-n-max 8
```

This opt-in drafter learns variable-length words from committed prompt tokens. It needs no draft model. Each token starts as a leaf. When the same adjacent pair of stack entries occurs again, the drafter joins them into a reusable word. A word can itself be a child of a later join. Every join consumes a stack entry, so the history bounds the work and storage even for runs of one repeated token.

Each slot keeps its own dictionary in memory. After prompt evaluation and before sampling, the server warms the dictionary from the committed context, including cached prompt tokens. It also warms the dictionary when it resumes a paused generation. Use `--log-verbosity 5` to see the retained token count for each sequence. Warmup runs automatically with `--spec-type hyperword` and needs no extra model pass.

On each draft the drafter checks the retained IDs against the prompt and processes only new tokens if the prefix still matches. It rebuilds from the current prompt after an edit, rollback or eviction. A new request can reuse a matching prefix in the same slot. Callers that skip `common_speculative_begin` build the dictionary on the first draft. Unverified proposals never enter the dictionary. The server never writes this live dictionary to the corpus cache.

`--spec-hyperword-history N` limits the retained history to 4 through 32768 tokens per slot (default 4096). When full, the dictionary discards the oldest tokens in steps of one eighth of the limit, rounded down to at least one token. For example, after appending token 4097 it retains 3585 tokens. A larger history can discover longer repetitions at the cost of more memory and longer prefix checks. The draft history cannot extend beyond the active prompt.

The last prompt token and the newly sampled token form a lookup key. For each key the dictionary links earlier occurrences with a full continuation of the configured hyperword maximum (at most 512 committed tokens). One 16-bit link per retained token costs 8 KiB at the default history. The drafter checks up to eight recent occurrences and ranks them by matching suffix length, up to 32 IDs including the sampled token. More recent occurrences win ties.

If the two best continuations do not overlap, the drafter takes their common prefix. This can cross several word boundaries. If fewer than two continuations qualify or the two overlap, it uses the longest joined word previously seen after that key, breaking ties by recency. The initial draft can be empty.

When budget remains, the drafter looks for repeated records spaced 8 to 128 tokens apart. It compares up to 32 aligned positions in the current record and the two previous records. At least four fifths of the columns must agree across all three. Wherever the older records agree, the current record must match them too.

The drafter can copy a fixed part of a record or reuse a field that has already appeared in the current record. For example, if earlier rows used `a ... a` and `b ... b`, seeing `c` in the same position can support proposing another `c` later in that row. A field without a unique value stops the extension. The first longer proposal that preserves the entire initial draft wins. It must end before its source reaches the sampled token. Every proposal still needs target verification. The extra buffer uses 512 bytes per slot.

If there is still room, a distinctive match can extend the proposal from an earlier passage. Require at least 16 matching tokens including the sample and a lead of at least four over the runner-up. A missing runner-up scores zero.

For a match of 4 to 15 tokens with a lead of at least two, the drafter also checks for a short edit. Skip one to three tokens independently on either side of the change and require 12 consecutive matching tokens just before the gaps. The earlier continuation must end before the earliest possible new fragment.

The entire source continuation up to the configured ceiling must be in the warm prompt, even when the remaining budget is smaller. It must agree with every token proposed so far. The drafter then copies up to the current budget. The other rules still learn from generated tokens.

Warmup sets that boundary, including the recomputed context on resume. Without a warmup call, the first valid draft uses the current context as its prompt. Once initialized, a reset after a zero budget or an invalid ID clears the boundary until the next warmup. When the history slides, only an unchanged overlap of the warm prefix can retain this evidence. A rewind or rewrite that forces a rebuild without moving the window forward clears it until the next warmup.

Adaptive drafting is enabled by default for hyperwords. Each two-token context starts at the configured ceiling. Full acceptance raises its limit by one up to the ceiling. Partial acceptance moves it halfway toward the verified count, with a minimum of one. A complete miss also skips the next occurrence of that context. An extension for a key without a dictionary entry leaves no feedback. A new request or a dictionary rebuild clears this feedback. Use `--no-spec-hyperword-adaptive` to disable this feedback. Both modes use the same selection rule.

Only ordinary vocabulary IDs reach the target. It can verify multiple positions in one batch. The graph lives in the drafter and leaves GGUF weights, vocabulary and KV positions unchanged. Low acceptance or graph construction costs can make this slower than serial decoding.

When the unified KV cache fills, the server can pause a text request and retain the prompt for recomputation. In hyperword mode it packs that replay buffer in blocks of at most 512 IDs. Each final stack entry is one 32-bit literal or a backward distance and length. The earlier phrase already occurs in the decoded prefix, so the buffer needs no separate dictionary. Blocks with no repeated pair use one literal per token. Invalid IDs cause a raw fallback for the whole prompt.

The scheduler always counts original positions. Resumption expands the buffer once before ordinary decoding, including copies that overlap their source. This saves host storage while paused. It does not reduce the active KV allocation. The replay block size is independent of the draft history.

#### Using a project corpus and MTP

```sh
llama-server -m model.gguf --spec-type hyperword --spec-hyperword-corpus ./project/src --spec-hyperword-cache ./project.hw --spec-hyperword-n-max 8 --spec-hyperword-n-min 3
```

`--spec-hyperword-n-max N` sets a separate ceiling up to 512 tokens. Negative values inherit `--spec-draft-n-max` and zero disables hyperword proposals. `--spec-hyperword-n-min N` defaults to one. Zero also allows any nonempty proposal. If the live draft is too short, the drafter tries the corpus. If that also falls short, the next configured drafter can try. Only a live proposal can update its own adaptive limit.

`--spec-hyperword-corpus PATH` indexes a text file or directory at startup without consuming prompt or KV positions. The scan visits up to 4096 directory entries, reads up to 16 MiB and retains up to 4 MiB of text. It skips hidden entries and common build directories. The read-only index is shared across slots. No vote crosses a document boundary. A four-token key needs at least two thirds of the votes for its next token. A three-token fallback needs at least two votes and three quarters of the total.

`--spec-hyperword-cache PATH` stores the tokenized source and lookup tables. Use a dedicated file outside the corpus and keep it as private as the source. A valid cache bypasses the source scan. Delete it to refresh the index after edits. On a missing or invalid cache the server rebuilds from the supplied corpus or uses live history alone if no corpus is available.

On a model with MTP, `--spec-type draft-mtp,hyperword --spec-draft-n-max 2 --spec-hyperword-n-max 4` lets MTP start a proposal and hyperword add up to four more tokens. The live tail and its four-token key must occur together in the recent 512-token window. The corpus can also supply a tail. This example proposes up to six tokens in total. The combined draft must fit the remaining slot budget and the replay limit of 16. Use `--spec-type hyperword,draft-mtp` for fallback instead of extending MTP.

The server also supports `--spec-draft-lm-head-vocab N` for a separate short list of output rows on compatible Qwen35MoE and Qwen4Exp models with built-in MTP. It requires backend draft sampling, `-np 1` and a contiguous 248320-row Q6_K output matrix of width 2048. Choose a multiple of 256 rows or zero to disable it. `--spec-draft-lm-head-type` accepts `q6_k` (default) or `q4_0`.

#### Checking the hyperword implementation

Run from the repository root. The [test](../tests/test-hyperword.cpp) uses a locally generated two-layer fixture. Coq is optional for building and running llama.cpp.

```sh
cmake -S . -B build -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build -j 4 --target test-llama-archs test-hyperword llama-server llama-cli
ctest --test-dir build -R '^test-hyperword$' --output-on-failure
```

The [executable specification](../tests/Hyperword.v) proves lossless stack compression, ordered bounded expansion, sequential equivalence for compositional actions, and the origin and length of joined words. `push_same_rules` shows that context selection leaves the shared stack and pair rules unchanged. `resume_exact` proves that resuming a retained prefix gives the same scan result as processing the whole input for a given context. The verification theorem shows that the tokens returned by one match-based verification step form a nonempty prefix of serial output for any proposed word. This requires identical target decisions for the same accepted prefix in batch and serial execution. Floating-point differences, synthetic acceptance, and the implementation of the backend are outside that theorem.

`Consensus.safe` and `Consensus.longest` establish that the initial consensus is the longest prefix shared by the two selected continuations within budget. `Fields.unique` proves that field resolution succeeds exactly when the candidate list is nonempty and all candidates agree. `Fields.preserves` proves that extending a bounded draft preserves its prefix and budget. `Fields.accepted_prefix` proves that one verification with the same target IDs keeps all prior matches.

`Ranking.qualified` proves the winning position and score margin among the supplied candidates. `Ranking.safe` and `Ranking.fills` check preservation of the prior draft, its matching prefix and the budget. `Ranking.origin` shows that every changed draft has a concrete source in the retained prompt and that the measured suffix occurs before this source and at the current decision. `Prompt.carried` proves that a retained prefix after a rebuild comes from the previous warm prefix. `Prompt.copied` relates the entire new draft to the original input after window shifts. `Ranking.support` checks the evidence and separation of the two fragments around an edit. These theorems make no prediction about future target IDs or latency. To compare C++ results against the specification with Rocq and Stdlib, generate equations from the built test and check them in a separate directory. This example assumes Linux with tmpfs at `/tmp`.

```sh
(
    set -eu
    test "$(stat -f -c %T /tmp)" = tmpfs
    work=$(mktemp -d /tmp/llama-hyperword-XXXXXXXX)
    trap 'rm -r -- "$work"' EXIT
    export TMPDIR="$work"
    cp tests/Hyperword.v "$work/"
    build/bin/test-hyperword --coq > "$work/Cases.v"
    cd "$work"
    rocq compile -q Hyperword.v
    rocq compile -q Cases.v
    rocq check -silent -o Hyperword Cases
)
```

[Hyperword.smt2](../tests/Hyperword.smt2) checks reference and probe arithmetic, copy indices, stack coverage, clipping, target progress, in-place compaction, eviction bounds, table capacity, context offsets and adaptive limits. Run the file in Z3 and Bitwuzla. Each solver should give eleven alternating sat and unsat pairs. In Rocq, `Packed.prompt_exact` checks expansion of legal references. The `Packed.scan_replay` theorem proves the scan has an earlier source for every final join and can reconstruct the whole prompt using one item per final stack entry. The native tests cover collisions, overlapping repeats, incompressible prompts, negative IDs, block boundaries, slot reuse and double expansion. They also compare incremental drafts with fresh scans after appends, rollbacks and edits and check feedback isolation across contexts and slots.

[HyperwordVocab.smt2](../tests/HyperwordVocab.smt2) adds nine pairs for occurrence links, suffix and prefix offsets, first disagreement, index capacity, eligible starts, ranking, feedback storage and overlap. [HyperwordTemplate.smt2](../tests/HyperwordTemplate.smt2) adds nine pairs for aligned reads, field references, conflicting values, support, length and feedback. [HyperwordSource.smt2](../tests/HyperwordSource.smt2) adds six pairs for score separation, source indices, prefix preservation, edit alignment, corpus feedback and MTP tail bounds. [HyperwordPrompt.smt2](../tests/HyperwordPrompt.smt2) checks saturating eviction, prompt eligibility, overlap during rebuilds, absolute source positions and resets in five pairs. Run all five files with [these solver commands](../RESEARCH_HISTORY.md#bit-vector-proofs-with-z3-and-bitwuzla-2026-12-20).

The equations cover all nonempty binary prompts up to length nine with either next token, four clipping cases before and after extension, all nine possible agreement lengths for two eight-token sources, two field resolutions, six source choices and nine gap combinations. This is a finite comparison with the C++ program. The universal proofs apply to the Rocq definitions.

### n-gram Cache (`ngram-cache`)

An n-gram is a sequence of n tokens. The n-gram cache implementation maintains statistics about short n-gram sequences.
A draft is computed using probabilities derived from these statistics. External statistics can also be loaded from files for improved accuracy.

See:

- #5479, #6828, #6848

### n-gram Map (`ngram-simple`, `ngram-map-*`)

These implementations search the token history for patterns and use matching sequences as draft candidates.
They require no additional model but rely on patterns that have already appeared in the generated text.
An example to use this approach can be the rewriting of source code by a LLM.

#### n-gram Map (`ngram-simple`)

This mode searches backward for the current key. It counts matches with at least the smaller of N and M tokens following the key. Once it finds `--spec-ngram-simple-min-hits` matches, it drafts up to M tokens from the nearest eligible match.

```
llama-server [...] --spec-type ngram-simple --spec-draft-n-max 64
```

#### n-gram Map Key (`ngram-map-k`)

The map indexes each occurrence of a key with a complete continuation of length M. The key must occur at least `--spec-ngram-map-k-min-hits` times (default 1). The continuations can differ. The draft uses the latest complete prompt occurrence, or the first indexed occurrence in generated text.

**Example:**
```
llama-server [...] --spec-type ngram-map-k --spec-draft-n-max 64
```

#### n-gram Map Key-4-Values (`ngram-map-k4v`)

This mode tracks up to four distinct continuations per key. After `--spec-ngram-map-k4v-min-hits` complete occurrences of the key, it drafts the most common tracked continuation if it occurs at least twice as often as all alternatives combined.

Both modes use a bounded, four-way hash table. A full bucket can skip a new key. Lookups compare the full token sequence before drafting. A new prompt starts a fresh index.

Both maps shorten a partially accepted draft to the accepted prefix on the next match. After a full rejection they retry with one token. When fewer than half the tokens are accepted for three consecutive drafts, the sequence-wide limit halves on each further poor result, starting with the third. A fully accepted draft doubles the sequence limit and allows the matching continuation to grow to twice the accepted length, capped at M.

**Example:** Server options to be used if there are a lot of longer repetitions.
```
llama-server [...] --spec-type ngram-map-k4v --spec-ngram-map-k4v-size-n 8 --spec-ngram-map-k4v-size-m 8 --spec-ngram-map-k4v-min-hits 2 --spec-draft-n-max 64
```

### n-gram Mod (`ngram-mod`)

Add basic ngram hasher for speculative decoding:

- For each ngram, compute a hash using LCG
- For each computed hash, store the next token
- During speculation, iteratively compute the rolling hash of the last n tokens and pick the next token from the storage

Some characteristics:

- Lightweight (~16 MB)
- Constant memory and complexity
- Can generate variable draft lengths (i.e. m is not fixed)

Currently, a single hash pool is shared across all server slots, so different requests can benefit from each other.

**Sample usage:**

```
# notes:
# - small `n` are not recommended
# - MoEs require long drafts
# - dense models: can reduce `--spec-ngram-mod-n-min` and `--spec-ngram-mod-n-max`

llama-server ... --spec-type ngram-mod --spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64
```

Applications:

- Iterating over a block of text/code (e.g. in [llama.vim](https://github.com/ggml-org/llama.vim))
- Reasoning models (when they have to repeat their thinking in the final answer)
- Summarization

Example Video:

- See #19164

### Differences between ngram-simple, ngram-map and ngram-mod

- ngram-simple looks for a previous matching n-gram and inserts the following m-gram.
- ngram-map-k looks for a previous matching n-gram and inserts the following m-gram but uses an internal hash-map of n-grams in the current context window.
- ngram-mod uses a hash pool which is shared across all server slots. The hash pool is a map from n-gram hash to the next token (not the next m-gram as in ngram-map).

## Command-Line Options

If a draft model is combined with a draftless decoding the draftless decoding has higher precedence.

### Backend Sampling

Use `--backend-sampling` to run supported target-model samplers on the model backend. Draft-model sampling uses the backend by default and can be controlled with `--spec-draft-backend-sampling` and `--no-spec-draft-backend-sampling`.

Unsupported samplers and device layouts fall back to CPU sampling. Tensor split mode does not support backend sampling. A fixed seed produces repeatable random draws, but stochastic CPU and backend sampling can still select different tokens because floating-point operations can differ between implementations and devices. Use greedy sampling when exact output matching is required.

### Synthetic Acceptance

`llama-server` and `llama-cli` can replace normal speculative verification with synthetic decisions for benchmarking. The generated output is not valid model output because accepted draft tokens do not have to match the target model.

Use exactly one of these options:

- `--spec-synth-rates P0,P1,...` sets unconditional per-position acceptance probabilities. Entry `i` is the probability that the first `i+1` draft tokens are all accepted. The number of entries must match the effective maximum draft length. Values must be finite, within `[0, 1]`, and monotonically non-increasing.
- `--spec-synth-len L` sets the target mean acceptance length, including the target token. For `K` maximum draft tokens, `L` must be within `[1, K+1]`. The server finds a constant conditional probability `p` such that `p + p^2 + ... + p^K = L - 1`, then uses unconditional rates `[p, p^2, ..., p^K]`.

### General Speculative Parameters

```
--spec-type [none|draft-simple|draft-eagle3|draft-dflash|draft-dflash2|draft-dspark|draft-lilicorr|draft-mtp|ngram-cache|ngram-simple|ngram-map-k|ngram-map-k4v|ngram-mod]
                                        comma-separated list of types of speculative decoding to use
                                        (default: none)
                                        (env: LLAMA_ARG_SPEC_TYPE)
--spec-default                          use default speculative decoding config
                                        (enables ngram-mod)
```

### Draft Model Parameters

```
--spec-draft-model, -md, --model-draft  FNAME
                                        draft model for speculative decoding (default: unused)
                                        (env: LLAMA_ARG_SPEC_DRAFT_MODEL)
--spec-draft-hf, -hfd, -hfrd, --hf-repo-draft  <user>/<model>[:quant]
                                        HuggingFace repository for the draft model
                                        (env: LLAMA_ARG_SPEC_DRAFT_HF_REPO)
--spec-draft-n-max                      N
                                        number of tokens to draft for speculative decoding (default: 3)
                                        (env: LLAMA_ARG_SPEC_DRAFT_N_MAX)
--spec-draft-n-min                      N
                                        minimum number of draft tokens to use for speculative decoding (default: 0)
                                        (env: LLAMA_ARG_SPEC_DRAFT_N_MIN)
--spec-draft-n-ubatch                   N
                                        physical maximum batch size of the draft context, use a smaller value to spare VRAM (default: 0 - same as --n-ubatch)
                                        (env: LLAMA_ARG_SPEC_DRAFT_N_UBATCH)
--spec-draft-p-split, --draft-p-split   P
                                        speculative decoding split probability (default: 0.10)
                                        (env: LLAMA_ARG_SPEC_DRAFT_P_SPLIT)
--spec-draft-p-min, --draft-p-min       P
                                        minimum speculative decoding probability (greedy) (default: 0.00)
                                        (env: LLAMA_ARG_SPEC_DRAFT_P_MIN)
--spec-draft-ngl, -ngld, --gpu-layers-draft, --n-gpu-layers-draft  N
                                        max. number of draft model layers to store in VRAM, either an exact number, 'auto', or 'all' (default: auto)
                                        (env: LLAMA_ARG_N_GPU_LAYERS_DRAFT)
--spec-draft-device, -devd, --device-draft  <dev1,dev2,..>
                                        comma-separated list of devices to use for offloading the draft model
                                        (use --list-devices to see available devices)
```

### Draft Model CPU Scheduling Parameters

```
--spec-draft-threads, -td, --threads-draft  N
                                        number of CPU threads to use during generation
--spec-draft-threads-batch, -tbd, --threads-batch-draft  N
                                        number of threads to use during batch and prompt processing (default: same as --threads-draft)
--spec-draft-cpu-mask, -Cd, --cpu-mask-draft  M
                                        Draft model CPU affinity mask. Complements cpu-range-draft
--spec-draft-cpu-range, -Crd, --cpu-range-draft  lo-hi
                                        Ranges of CPUs for affinity. Complements --cpu-mask-draft
--spec-draft-cpu-strict, --cpu-strict-draft  <0|1>
                                        Use strict CPU placement for draft model (default: same as --cpu-strict)
--spec-draft-prio, --prio-draft  N
                                        set draft process/thread priority : 0-normal, 1-medium, 2-high, 3-realtime
--spec-draft-poll, --poll-draft  <0|1>
                                        Use polling to wait for draft model work (default: same as --poll)
--spec-draft-cpu-mask-batch, -Cbd, --cpu-mask-batch-draft  M
                                        Draft model CPU affinity mask for batch. Complements cpu-range-batch-draft
--spec-draft-cpu-range-batch, -Crbd, --cpu-range-batch-draft  lo-hi
                                        Ranges of CPUs for affinity for batch. Complements --cpu-mask-batch-draft
--spec-draft-cpu-strict-batch, --cpu-strict-batch-draft  <0|1>
                                        Use strict CPU placement for draft model batch (default: --cpu-strict-draft)
--spec-draft-prio-batch, --prio-batch-draft  N
                                        set draft process/thread priority for batch : 0-normal, 1-medium, 2-high, 3-realtime
--spec-draft-poll-batch, --poll-batch-draft  <0|1>
                                        Use polling to wait for draft model work for batch (default: --poll-draft)
```

### Draft Model KV Cache and Tensor Override Parameters

```
--spec-draft-type-k, -ctkd, --cache-type-k-draft  TYPE
                                        KV cache data type for K for the draft model
                                        allowed values: f32, f16, bf16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1
                                        (env: LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K)
--spec-draft-type-v, -ctvd, --cache-type-v-draft  TYPE
                                        KV cache data type for V for the draft model
                                        allowed values: f32, f16, bf16, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1
                                        (env: LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V)
--spec-draft-override-tensor, -otd, --override-tensor-draft  <tensor name pattern>=<buffer type>,...
                                        override tensor buffer type for draft model
--spec-draft-cpu-moe, -cmoed, --cpu-moe-draft
                                        keep all Mixture of Experts (MoE) weights in the CPU for the draft model
                                        (env: LLAMA_ARG_SPEC_DRAFT_CPU_MOE)
--spec-draft-n-cpu-moe, --spec-draft-ncmoe, -ncmoed, --n-cpu-moe-draft  N
                                        keep the MoE weights of the first N layers in the CPU for the draft model
                                        (env: LLAMA_ARG_SPEC_DRAFT_N_CPU_MOE)
```

### n-gram Mod Parameters

```
--spec-ngram-mod-n-match                N
                                        ngram-mod lookup length (default: 24)
--spec-ngram-mod-n-min                  N
                                        minimum number of ngram tokens to use for ngram-based speculative decoding (default: 48)
--spec-ngram-mod-n-max                  N
                                        maximum number of ngram tokens to use for ngram-based speculative decoding (default: 64)
```

### n-gram Simple Parameters

```
--spec-ngram-simple-size-n              N
                                        ngram size N for ngram-simple speculative decoding, length of lookup n-gram (default: 12)
--spec-ngram-simple-size-m              N
                                        ngram size M for ngram-simple speculative decoding, length of draft m-gram (default: 48)
--spec-ngram-simple-min-hits            N
                                        minimum hits for ngram-simple speculative decoding (default: 1)
```

### n-gram Map Key Parameters

```
--spec-ngram-map-k-size-n               N
                                        ngram size N for ngram-map-k speculative decoding, length of lookup n-gram (default: 12)
--spec-ngram-map-k-size-m               N
                                        ngram size M for ngram-map-k speculative decoding, length of draft m-gram (default: 48)
--spec-ngram-map-k-min-hits             N
                                        minimum hits for ngram-map-k speculative decoding (default: 1)
```

### n-gram Map Key-4-Values Parameters

```
--spec-ngram-map-k4v-size-n             N
                                        ngram size N for ngram-map-k4v speculative decoding, length of lookup n-gram (default: 12)
--spec-ngram-map-k4v-size-m             N
                                        ngram size M for ngram-map-k4v speculative decoding, length of draft m-gram (default: 48)
--spec-ngram-map-k4v-min-hits           N
                                        minimum hits for ngram-map-k4v speculative decoding (default: 1)
```

### `--spec-type TYPE`

Specifies a comma-separated list of speculative decoding types to use.

| Type | Description |
|------|-------------|
| `none` | No speculative decoding (default) |
| `draft-simple` | Use a simple draft model for speculation |
| `draft-eagle3` | Use an EAGLE-3 draft model that reads the target's hidden states |
| `draft-dflash` | Use a DFlash block-diffusion draft model that emits a block per step (also DFlash2, DSpark and LiliCorr drafts, resolved from the model) |
| `draft-dflash2` | Use a DFlash2 draft model (DFlash + local convolution + candidate selector) |
| `draft-dspark` | Use a DSpark draft model (DFlash backbone + semi-autoregressive Markov head) |
| `draft-lilicorr` | Use a LiliCorr draft model (DFlash + candidate scorer conditioned on the target's hidden state) |
| `draft-mtp` | Use Multi Token Prediction (MTP) heads from the main model |
| `ngram-cache` | Use n-gram cache lookup |
| `ngram-simple` | Use simple n-gram pattern matching |
| `ngram-map-k` | Use n-gram pattern matching with n-gram-keys |
| `ngram-map-k4v` | Use n-gram pattern matching with n-gram-keys and up to four m-gram values (experimental) |
| `ngram-mod` | Use basic ngram hasher for speculative decoding with shared pool |

**Example:** Server-instance used to refactor source code.
```bash
./llama-server [...] --spec-type ngram-simple
```

**Example:** Multiple speculative implementations.
```bash
./llama-server [...] --spec-type ngram-mod,ngram-map-k4v
```

### `--spec-ngram-*-size-n N`

Sets the size N of the lookup n-gram for n-gram map based speculative decoding.
The n-gram size N determines how many tokens in a row to look back when searching for matching patterns.

Each n-gram implementation has its own parameter:

- `--spec-ngram-simple-size-n` for `ngram-simple`
- `--spec-ngram-map-k-size-n` for `ngram-map-k`
- `--spec-ngram-map-k4v-size-n` for `ngram-map-k4v`
- `--spec-ngram-mod-n-match` for `ngram-mod`

### `--spec-ngram-*-size-m M`

Sets the size M of the draft m-gram for n-gram map based speculative decoding.
The m-gram size determines how many tokens to draft when a match is found.
Larger values can provide more speedup but may reduce acceptance rate.

Each n-gram implementation has its own parameter:

- `--spec-ngram-simple-size-m` for `ngram-simple`
- `--spec-ngram-map-k-size-m` for `ngram-map-k`
- `--spec-ngram-map-k4v-size-m` for `ngram-map-k4v`

### `--spec-ngram-*-min-hits H`

This option defines how often a key has to appear in the token history to be used as a draft (default is 1).

Each n-gram implementation has its own parameter:

- `--spec-ngram-simple-min-hits` for `ngram-simple`
- `--spec-ngram-map-k-min-hits` for `ngram-map-k`
- `--spec-ngram-map-k4v-min-hits` for `ngram-map-k4v`

## Statistics
Each speculative decoding implementation prints statistics.

```
draft acceptance rate = 0.57576 (  171 accepted /   297 generated)
statistics ngram_simple: #calls = 15, #gen drafts = 5, #acc drafts = 5, #gen tokens = 187, #acc tokens = 73
statistics draft: #calls = 10, #gen drafts = 10, #acc drafts = 10, #gen tokens = 110, #acc tokens = 98
```

```
draft acceptance rate = 0.70312 (   90 accepted /   128 generated)
statistics ngram_mod: #calls = 810, #gen drafts = 15, #acc drafts = 15, #gen tokens = 960, #acc tokens = 730, dur(b,g,a) = 0.149, 0.347, 0.005 ms
```

```
statistics ngram_map_k: #calls(b,g,a) = 6 1690 26, #gen drafts = 26, #acc drafts = 26, #gen tokens = 1248, #acc tokens = 968, dur(b,g,a) = 2.234, 1.427, 0.016 ms
```


- `#calls(b,g,a)`: number of calls of begin (new prompt), generation and accumulation of this implementations
- `#gen drafts`: number of drafts generated by this implementation
- `#acc drafts`: number of drafts accepted (partially) by the main model
- `#gen tokens`: number of tokens generated by this implementation (including rejected tokens)
- `#acc tokens`: number of tokens accepted by the main model
- `dur(b,g,a): durations of begin (new prompt), generation and accumulation (process acceptance).

## Benchmarking

To measure the end-to-end effect of speculative decoding (throughput, latency, and draft acceptance) across diverse prompts, see the SPEED-Bench client in [tools/server/bench/speed-bench](../tools/server/bench/speed-bench/README.md).
It runs against a running `llama-server` and can compare a baseline run against a speculative-decoding run.
