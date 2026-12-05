# Fine-tuning: specialized variants

The shipped `needle3.cact` is a general tool-caller. A deployed app is not
general: it has a fixed toolset, a fixed environment vocabulary, and prompts it
has seen in production. Fine-tuning teaches those in, and the goal here is
narrower than the usual "train a model":

> improve generalized accuracy while keeping the weights **statically
> compiled** and the file **smallish**.

Everything below exists to make that a two-command loop, one of which is
`go build`.

```
prompts.json ──► needle-train ──► tuned-8.cact + tuned-8.cact.meta.json
                                        + tuned_gen.go   ──► go build
```

## The one command

```sh
go run ./cmd/needle-train \
    -tools tools.json -out model/tuned.cact -gen model/tuned_gen.go -pkg model \
    -layers 8 -epochs 30 -eval prompts.json
```

It writes the specialized archive next to a recipe (`.meta.json`) and a
generated Go file, then scores the result against the base model with the pure
engine. Point an engine at the embedded bytes and nothing else changes:

```go
agent, err := pure.New(needle.Options{Weights: model.Tuned8L, Tools: tools})
```

| step | runs in | needs Python | notes |
|---|---|---|---|
| review, split, write JSONL | `finetune` (Go) | no | `finetune.Dataset` |
| `cactus finetune data.jsonl` | cactus-compute `[train]` | **yes** | LoRA → `adapter.safetensors` |
| `cactus build --lora … --layers N` | cactus-compute | **yes** | merge + slice → `.cact` |
| inspect, recipe, generated embed | `finetune` (Go) | no | `finetune.Inspect`, `GenerateGo` |
| accuracy report | `engine/pure` (Go) | no | `finetune.Eval` |

So a checkout with no Python can still review datasets (`-check`), split them,
and score archives somebody else trained (`-eval-only`). Training is the only
step that leaves Go, which is why `-dry-run` prints the exact `cactus` command
lines instead of failing.

## Data: prompts in, outcomes expected

A dataset is a list of examples. An example is **positive** when it expects
tool calls and **negative** when it expects none, so an off-topic prompt is
just:

```json
{"query": "what a lovely day", "answers": []}
```

A positive carries the ordered outcome, plus the reasoning line that teaches
grounding:

```json
{"query": "dim the kitchen to 10",
 "answers": [{"name": "set_lights",
              "arguments": {"room": "kitchen", "brightness": 10}}],
 "reasoning": "'kitchen' -> room; 'to 10' -> brightness"}
```

Three on-disk forms, auto-detected by `finetune.Parse`:

| form | use |
|---|---|
| `{"tools": […], "examples": […]}` | hand-edited: the catalogue is written once |
| `[{…}, {…}]` | a bare array of examples |
| `{"query": …}\n{"query": …}` | JSONL — what the trainer actually reads |

JSONL is canonical: `needle-train` always flattens to it (each line carries its
own tool catalogue, since the trainer consumes one line at a time). Parsing
that file back hoists an identical per-line catalogue into `Dataset.Tools`, so
round-tripping does not lose the schema.

The same data as Go literals, for a dataset that lives in code or is generated
from production logs:

```go
d := finetune.Dataset{Tools: []finetune.Tool{{
	Name:        "set_lights",
	Description: "Turn a room's lights on or off.",
	Parameters: map[string]any{
		"type":       "object",
		"properties": map[string]any{"room": map[string]any{"type": "string"}},
		"required":   []string{"room"},
	},
}}}
d.Pos("dim the kitchen to 10", "'kitchen' -> room; 'to 10' -> brightness",
	finetune.CallOf("set_lights", "room", "kitchen", "brightness", 10))
d.Neg("what a lovely day", "")
```

`Dataset.Split(seed, frac)` is stratified and deterministic, so the same seed
gives the same hold-out and `-eval` compares like with like across runs.

## Review before training

Training a few hundred prompts costs minutes and a gigabyte; discovering
afterwards that an answer named a tool that does not exist costs the whole
afternoon. `Dataset.Review` catches what the trainer would otherwise swallow:

| finding | severity | why it matters |
|---|---|---|
| answer names an unknown tool | error | the trainer skips the example silently |
| argument is not a property of that tool | error | the model learns a schema the engine will reject |
| required argument omitted | error | unless the schema gives it a `default`, then a note |
| wrong JSON type, or a value outside an `enum` | error | the app gets a string where it wants a number |
| empty query, duplicate tool, non-object parameter schema | error | unusable rows |
| argument value does not appear in the query | note | grounding: the model invents values it never saw inline |
| no negative examples | note | refusals degrade, and accuracy looks fine right up to production |
| negative share far from ~⅛ | note | too few: answers everything; too many: calls everything |
| example longer than `-max-len` | note | the trainer truncates without complaining |

`-check` runs this and stops, exit 2 on an error — cheap enough to put in CI
next to `go vet`. `Checks.Tokens` is the hook to plug a real tokenizer into the
length check.

## What the trainer actually does

Verified against cactus-compute 4.3.1 and the trainer's own startup banner:

- **LoRA, not full-rank**: rank 16, alpha 32, applied to five weight groups
  (`q_proj`, `k_proj`, `v_proj`, `gate_proj`, `out_proj`); the base weights stay
  frozen. A rank-32 tune is the knob to turn when the misses are argument
  values rather than tool choice.
- **Numerics match the export** (`CQ W4 STE + A8`), so what is trained is what
  ships — no quantization shock after merging.
- **`cactus build` merges the adapter** into the base tensors, slices the
  depth ladder if `--layers` is given, writes the archive in **CQ4**, and copies
  the base tokenizer blob.
- **The confidence head does not survive** a local build: `Response.Confidence`
  is not populated (`confidence reports None`). Platform fine-tunes do get a
  calibrated head. Route on measured accuracy, or keep the base archive for
  anything gated on confidence.

The last point is the reason a fine-tuned artifact must be a *merged* `.cact`
rather than a base plus adapter: the C ABI in `engine/cgo/needle.h` offers
`needle_load(cact, n)`, `needle_init(system, tools_json, tool_index_path)` and
friends, and **has no LoRA entry point**. So `cactus build` is not a
convenience step in this library, it is the only path the cgo engine can take.
`engine/pure` is dtype- and width-agnostic in its dequantizer (2, 3 and 4-bit
CQ all decode), so a CQ4 fine-tune loads there with no changes.

## Size: why `-layers` is the interesting knob

Two size effects cancel each other out, and the net is surprising:

1. When an adapter is merged, the local export path writes CQ4 where the
   shipped archive is mostly CQ2, which *grows* a full-depth archive by roughly
   1.8×. (`cactus build` with no `--lora` recognizes the base and re-emits it
   unchanged, so the growth is a cost of merging, not of building.)
2. `--layers N` slices the 20-layer ladder by endpoint-preserving bisection
   (order `0,19,9,14,4,6,11,16,2,7,…`), and each removed layer takes its
   attention, MLP, lane and engram tables with it. The engram tables are large —
   about 3.8 MB each at CQ2 — so surviving sites decide most of the file.

At 8 layers the slice keeps ladder slots `0,4,6,9,11,14,16,19`, i.e. engram
sites 11 and 19 of five, which is why the archive comes out *smaller than the
CQ2 base*:

| archive | layers | width | size | measured |
|---|---|---|---|---|
| `model/needle3.cact` (shipped) | 20 | CQ2 dominant | 33.7 MiB | yes |
| `cactus build`, no adapter | 20 | as published | 35.3 MB | yes |
| `cactus build --layers 8` | 8 | CQ4 | **27.4 MB**, 245 tensors | yes |
| `cactus build --layers 4` | 4 | CQ4 | **15.4 MB**, 133 tensors | yes |
| full-depth fine-tune (adapter merged) | 20 | CQ4 | ≈63 MB | estimated from width |

The sliced rows were built on this machine from the base checkpoint with no
adapter, so they isolate the depth effect from the merge. `needle-train` prints
the size of whatever it builds, and `finetune.Inspect` reads it back off the
file, so a table like this never goes stale quietly.

So `-layers 8` is the interesting default for a specialized build: less than
the base file, and with the prompts of the deployment domain trained in. Ask
for several depths in one run (`-layers 4,8,20`) and the same adapter yields a
menu — only the weights differ, so one dataset serves every size budget. The
numbers above are what the build writes; `needle-train` prints the real size
and `finetune.Inspect` reads it back off the file rather than trusting a guess.

`finetune.Inspect` is deliberately paranoid about this: it reports the dominant
CQ width and warns when a CQ4 archive lands near twice the base size, and warns
when the archive carries no confidence head. Those warnings are copied into the
recipe, so the artifact carries its own caveats into the binary.

## Accuracy: reading the eval

```sh
needle-train -eval-only -base model/needle3.cact -weights model/tuned-8.cact prompts.json
```

```
needle3.cact (base)  12/13 exact (92.3%)  tools 13/13  args 0.96  refused 1/3
  … misses listed with wanted and got outcomes
tuned-8.cact         13/13 exact (100.0%) tools 13/13  args 1.00  refused 3/3
  vs needle3.cact (base): +1 exact (gained 7, lost none)
```

- **exact** is the metric that matters and the one upstream scores: the ordered
  list of calls and every argument must match. A model that picks the right tool
  with the wrong brightness is wrong.
- **tools** separates capability from grounding: if this is low, the dataset is
  too small or the tool descriptions are the problem.
- **args** (F1 over `tool.key=value` triples) gives partial credit, which is how
  you see grounding improving before exact does.
- **refused** is the negative-example score, and the one a dataset without
  negatives quietly loses.
- **gained / lost** are the per-example flips against the previous model — a
  fine-tune that fixes three prompts and breaks one is a different proposition
  from one that fixes three and breaks three.

Scale guidance from upstream, matching what the numbers above look like in
practice: a few hundred rows move tool selection, thousands are needed to move
argument grounding reliably. Loss starts near 1.0 and only the reasoning plus
the call contribute to it.

## The generated artifact

`-gen model/tuned_gen.go -pkg model -layers 8 -var Tuned` writes:

```go
// Code generated by needle-train. DO NOT EDIT.
// Dataset: prompts.json
// Adapter: needle_lora.safetensors
// Trainer: cactus-compute 4.3.1
// Built:   2026-12-04T22:41:07Z

package model

import (
	_ "embed"

	finetune "github.com/lixquid/go-needle3/finetune"
)

// Tuned8L holds the specialized Needle 3 weights described by Tuned8LInfo.
//
//go:embed tuned-8.cact
var Tuned8L []byte

// Tuned8LInfo is the recipe behind Tuned8L: what it was trained on, how deep it
// was sliced, and whether it kept the calibrated confidence head.
var Tuned8LInfo = finetune.Artifact{
	Archive:   "tuned-8.cact",
	Base:      "needle3.cact (embedded)",
	Dataset:   "prompts.json",
	Examples:  210,
	Negatives: 26,
	Epochs:    30,
	LoraRank:  16,
	Layers:    8,
	Bits:      4,
	Size:      27262976,
	Digest:    "9f3ac1…",
	Notes: []string{
		"no confidence head: Response.Confidence will not be populated",
	},
}
```

The point of `Tuned8LInfo` is that a binary compiled in December can still
explain itself in April: which dataset, which depth, whether confidence means
anything. `Tuned8LInfo.String()` is one line, for a `-version` flag or a log
line at startup, and the same struct is written as `.meta.json` next to the
archive for version control and for a human browsing the repo.

With several depths, each gets its own file and name: `tuned_gen-4.go` /
`Tuned4L`, `tuned_gen-8.go` / `Tuned8L`. `-gen` must sit in the same directory
as the archive, because `//go:embed` cannot reach a parent directory — the CLI
says so rather than generating a file `go build` will reject.

## Running the loop for real

Training is the only step that leaves Go, and it is the one that wants memory.
The Go half — review, split, inspect, generate, evaluate — runs anywhere; the
trainer wants **4 GB free (8 GB comfortable)** and about **1.5 GB of disk** for
the training extras (measured: 902 MB of venv, 242 MB for the base checkpoint,
~60 MB per built archive).

```sh
# once
python3 -m venv "$HOME/cv"             # keep the venv off a noexec /tmp
"$HOME/cv/bin/pip install 'cactus-compute[train]'"
go build -o "$HOME/bin/needle-train" ./cmd/needle-train

# needs no Python at all
needle-train -tools tools.json -check prompts.json
needle-train -tools tools.json -dry-run -layers 8 -out model/tuned.cact prompts.json

# the loop
needle-train -tools tools.json -out model/tuned.cact -gen model/tuned_gen.go \
    -pkg model -layers 4,8,20 -epochs 30 -eval prompts.json
```

which wraps exactly two commands, for when you want to run them by hand:

```sh
cactus finetune model/tuned.train.jsonl --epochs 30 --batch-size 16 \
    --lora-rank 16 --lora-alpha 32 --max-len 1024 --seed 0
cactus build --lora needle_lora.safetensors --layers 8 --out model/tuned-8.cact
```

On a box smaller than that, do the steps in separate commands: `-check`, then
train, then `-eval-only` — XLA's compilation is the peak, and the pure engine
holds ~1.1 GB dequantized afterwards, so base and tuned should never be resident
together (`needle-train` closes each agent before loading the next; budget about
3 s per prompt per model).

Four numbers are worth recording from the first real run, all printed by the
tool and all kept in the recipe sidecar:

| number | where it comes from |
|---|---|
| adapter size | `cactus finetune`'s output path, recorded as `Adapter` |
| archive size, depth, dominant width | `finetune.Inspect`, logged at build time |
| exact / tools / args F1 / refused | the `-eval` summary, stored as `EvalSummary` |
| what the tune broke | the `gained` / `lost` flip line |

and one more that needs a C toolchain: `go test ./...` against `engine/cgo` on a
tuned archive. That is the single place this library cannot verify itself
without `libneedle.a`, and CI (LLVM, static libc++) is where it gets checked.

## What has been measured

On a 4-core, 2 GB container — `/tmp` mounted `noexec`, no C compiler installed,
so `engine/cgo` does not build locally and every cgo statement here is a reading
of `needle.h` rather than a test run:

- **Building works and is memory-light.** `cactus build` from the base
  checkpoint wrote 27.4 MB at `--layers 8` and 15.4 MB at `--layers 4`, both
  CQ4 — the table above is those runs.
- **The pure engine loads a sliced CQ4 archive unchanged**, which is the
  cross-check that `engine/pure`'s dequantizer and `finetune.Inspect` agree with
  what the build writes.
- **Depth costs accuracy on untuned weights.** On a 13-prompt smart-home set:

  | weights | exact | tools | args F1 | mean confidence |
  |---|---|---|---|---|
  | `needle3.cact`, 20 layers | 6/13 (46.2%) | 53.8% | 0.564 | 0.201 |
  | `--layers 8`, untuned | 2/13 (15.4%) | 53.8% | 0.475 | 0.417 |

  Two readings. The base model is genuinely weak on a domain it was not trained
  for — 30% exact on positives — which is the opening the fine-tune is meant to
  fill. And confidence *rose* while accuracy fell, so the head's calibration
  deserves no more trust on a sliced archive than it does on a locally merged
  one.
- **Training did not finish here.** `cactus finetune` printed its banner —
  `rank 16 alpha 32 5 weight groups`, `CQ W4 STE + A8`, `9 steps` — and the
  container killed it during XLA compilation. The adapter's size and the tuned
  accuracy are therefore the two numbers still to fill in, with the commands
  above.

## Where this goes next

- **Runtime loading of an artifact.** `Options.Weights` already accepts any
  bytes, so shipping a tuned `.cact` as a file (or an Android/iOS asset, or an
  HFS bundle) instead of embedding it is mostly a packaging decision. The
  embedded path stays the default because it keeps the single-binary story.
- **Merging `adapter.safetensors` in Go.** Reading safetensors is trivial and
  the LoRA merge is `W + (alpha/rank)·B·A`; doing it in Go would let a rebuild
  at a new depth skip Python entirely, and would let the pure engine apply an
  adapter without a merge at all. Cost: the adapter's FP32 tensors in RAM.
- **A per-depth accuracy matrix, tuned.** The untuned depth cost is measured
  above; the interesting curve is `-layers 4,8,20` scored *after* fine-tuning,
  where the claim under test is that a tuned 8-layer archive beats the shipped
  20-layer base on a narrow domain at four-fifths the size. One command, three
  archives, three evals.
- **Data generation.** `cactus generate-data --augment prompts.jsonl` grows a
  hand-written seed set with paraphrases (needs an OpenRouter key); the output
  is the same JSONL, so `needle-train -check` is the gate before spending GPU
  or CPU cycles on it.
