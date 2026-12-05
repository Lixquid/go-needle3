// Package finetune is the Go half of building a *specialized* Needle 3
// variant: a set of positive and negative prompts with their expected tool
// calls, turned into a fine-tuned .cact that is compiled into the binary
// exactly like the base model.
//
// The training itself is upstream's (the Python cactus-compute package runs
// LoRA on the frozen base); this package owns everything around it, so a Go
// developer never hand-writes a training file nor guesses whether the tuned
// weights are any good:
//
//	step                              who
//	author prompts + expected calls   finetune.Dataset (Go literals or a data file)
//	validate them against the tools   Dataset.Review (grounding, enums, refusals…)
//	train + build the artefact        cmd/needle-train, shelling out to `cactus`
//	measure the accuracy gain         finetune.Eval against either engine
//	compile it in                     the generated //go:embed file
//
// The data format is the one the trainer reads — one JSON object per line with
// query / tools / answers / reasoning (+ an optional system) — so a dataset
// written here feeds `cactus finetune` untouched, and
// `cactus generate-data --output data.jsonl` feeds straight back in.
//
// The Python ↔ Go cheat sheet for this package:
//
//	python                                 go
//	data.jsonl                             finetune.ParseFile("data.jsonl")
//	{"answers": []}                        Example.Negative() — an off-topic prompt
//	cactus finetune data.jsonl             finetune.Cactus{}.Finetune(...)
//	cactus build --lora a --layers 8       finetune.Cactus{}.Build(...)
//	cactus build --lora a --out t.cact     finetune.Cactus{}.Artifact(...)
//	cactus.Cactus(weights="tuned.cact")    needle.Options{Weights: model.Tuned}
package finetune

import (
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math/rand"
	"os"
	"sort"

	needle "github.com/lixquid/go-needle3"
)

// Call is one expected outcome: the tool to pick and the arguments to fill.
// It is an alias of needle.Call, so an expectation and a model's answer are
// the same type and compare directly in Eval.
type Call = needle.Call

// CallOf builds an expected outcome from a tool name and alternating
// key/value pairs:
//
//	finetune.CallOf("set_lights", "room", "kitchen", "brightness", 10)
//
// It panics on an odd count or a non-string key, because datasets are written
// as literals where an error return only adds noise; Review catches
// everything else against the tool schemas.
func CallOf(name string, kv ...any) Call {
	if len(kv)%2 != 0 {
		panic(fmt.Sprintf("finetune: CallOf(%q) wants key/value pairs, got %d trailing arguments", name, len(kv)))
	}
	args := make(map[string]any, len(kv)/2)
	for i := 0; i < len(kv); i += 2 {
		k, ok := kv[i].(string)
		if !ok {
			panic(fmt.Sprintf("finetune: CallOf(%q) argument name must be a string, got %T", name, kv[i]))
		}
		args[k] = kv[i+1]
	}
	return Call{Name: name, Arguments: args}
}

// Tool is a training-file tool: the name, description and JSON-schema
// parameters the engine consumes at inference, without needle.Tool's Go-only
// Fn handler (a func cannot be marshalled, which is why this package has its
// own tool form rather than aliasing needle.Tool). Use ToolsOf and NeedleTools
// to move between the two; the rendered JSON is byte-identical to the tools
// array the engines put in the prompt.
type Tool struct {
	Name        string
	Description string
	Parameters  map[string]any
}

// ToolsOf converts a live agent's toolset into training-file tools.
func ToolsOf(ts ...needle.Tool) []Tool {
	out := make([]Tool, 0, len(ts))
	for _, t := range ts {
		out = append(out, Tool{Name: t.Name, Description: t.Description, Parameters: t.Parameters})
	}
	return out
}

// NeedleTools converts training-file tools back into a toolset for
// needle.Options.Tools (the Fn handlers are left nil, for Eval does not
// execute calls).
func NeedleTools(ts []Tool) []needle.Tool {
	out := make([]needle.Tool, 0, len(ts))
	for _, t := range ts {
		out = append(out, needle.Tool{Name: t.Name, Description: t.Description, Parameters: t.Parameters})
	}
	return out
}

// wire normalizes a tool for serialization: a nil schema becomes the empty
// object the engine renders for it, so a dataset file says what the prompt
// says.
func (t Tool) wire() toolWire {
	params := t.Parameters
	if params == nil {
		params = map[string]any{"type": "object"}
	}
	return toolWire{Name: t.Name, Description: t.Description, Parameters: params}
}

type toolWire struct {
	Name        string         `json:"name"`
	Description string         `json:"description,omitempty"`
	Parameters  map[string]any `json:"parameters"`
}

func toolsFromWire(tw []toolWire) []Tool {
	if len(tw) == 0 {
		return nil
	}
	out := make([]Tool, 0, len(tw))
	for _, w := range tw {
		out = append(out, Tool{Name: w.Name, Description: w.Description, Parameters: w.Parameters})
	}
	return out
}

// Example is one training turn: what the user said and the calls the model
// should answer with — one line of the trainer's JSONL.
type Example struct {
	// Query is the user prompt, e.g. "dim the kitchen to 10".
	Query string `json:"query"`
	// Tools is the catalogue offered for this turn. When empty the example
	// inherits the dataset's Tools, which keeps a hand-maintained file free
	// of repeated schemas.
	Tools []Tool `json:"tools,omitempty"`
	// Answers is the expected outcome. An empty (or nil) list makes this a
	// *negative* example: the right answer is "no call", which is what stops
	// a tuned model calling a tool on everything.
	Answers []Call `json:"answers"`
	// Reasoning is one short line deriving each argument from its span in the
	// query, e.g. "'kitchen' -> room; 'to 10' -> brightness". Optional, but
	// the model emits a reasoning line before the call, so examples without
	// one teach tool selection and little argument grounding.
	Reasoning string `json:"reasoning,omitempty"`
	// System is an optional per-example environment-facts turn, matching
	// Options.System at inference.
	System string `json:"system,omitempty"`
}

// Negative reports whether the expected outcome is "no tool call".
func (e Example) Negative() bool { return len(e.Answers) == 0 }

// MarshalJSON renders the trainer's line form, always emitting answers as an
// array so a refusal reads as "answers": [] rather than null.
func (e Example) MarshalJSON() ([]byte, error) {
	ans := e.Answers
	if ans == nil {
		ans = []Call{}
	}
	tw := make([]toolWire, 0, len(e.Tools))
	for _, t := range e.Tools {
		tw = append(tw, t.wire())
	}
	if tw == nil {
		tw = []toolWire{}
	}
	return marshalCompact(struct {
		Query     string     `json:"query"`
		Tools     []toolWire `json:"tools"`
		Answers   []Call     `json:"answers"`
		Reasoning string     `json:"reasoning,omitempty"`
		System    string     `json:"system,omitempty"`
	}{e.Query, tw, ans, e.Reasoning, e.System})
}

// marshalCompact renders v as compact JSON without HTML escaping, so an arrow
// or an ampersand in a reasoning line stays readable — and diffable — in the
// file the trainer reads.
func marshalCompact(v any) ([]byte, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return nil, err
	}
	return bytes.TrimRight(buf.Bytes(), "\n"), nil
}

// withTools returns a copy carrying an explicit catalogue.
func (e Example) withTools(tools []Tool) Example {
	e.Tools = tools
	return e
}

// Dataset is a fine-tuning set: a default tool catalogue plus the examples.
// The zero value is usable; fill the fields or build with Pos/Neg.
type Dataset struct {
	// Tools is the catalogue inherited by examples that carry none of their
	// own, and the one Eval binds an agent to.
	Tools []Tool
	// Examples are the training turns, in file order.
	Examples []Example
}

// Pos adds a positive example: a prompt and the calls it must produce. The
// reasoning line may be "".
func (d *Dataset) Pos(query, reasoning string, calls ...Call) *Dataset {
	d.Examples = append(d.Examples, Example{Query: query, Answers: calls, Reasoning: reasoning})
	return d
}

// Neg adds a negative example: a prompt in the same domain that should
// produce no call at all (the trainer's "answers": []). Upstream's generator
// emits about one in eight; a set with too few of them tunes a model that
// calls a tool on everything.
func (d *Dataset) Neg(query, reasoning string) *Dataset {
	d.Examples = append(d.Examples, Example{Query: query, Reasoning: reasoning})
	return d
}

// Len returns the number of examples.
func (d Dataset) Len() int { return len(d.Examples) }

// Positives returns the count of examples expecting at least one call.
func (d Dataset) Positives() int {
	n := 0
	for _, e := range d.Examples {
		if !e.Negative() {
			n++
		}
	}
	return n
}

// Negatives returns the count of examples expecting no call.
func (d Dataset) Negatives() int { return d.Len() - d.Positives() }

// ToolsFor returns the catalogue an example is trained against: its own Tools
// when it carries them, the dataset's otherwise.
func (d Dataset) ToolsFor(e Example) []Tool {
	if len(e.Tools) > 0 {
		return e.Tools
	}
	return d.Tools
}

// WriteJSONL writes the canonical trainer form: one JSON object per line, each
// carrying its resolved tool catalogue so a single line still makes sense to
// the trainer on its own.
func (d Dataset) WriteJSONL(w io.Writer) error {
	bw := bufio.NewWriter(w)
	enc := json.NewEncoder(bw)
	// Not escaping HTML keeps an arrow in a reasoning line readable in the
	// file the trainer reads.
	enc.SetEscapeHTML(false)
	for _, e := range d.Examples {
		if err := enc.Encode(e.withTools(d.ToolsFor(e))); err != nil {
			return fmt.Errorf("finetune: encode example: %w", err)
		}
	}
	return bw.Flush()
}

// JSONL returns the canonical trainer form.
func (d Dataset) JSONL() ([]byte, error) {
	var buf bytes.Buffer
	if err := d.WriteJSONL(&buf); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

// datasetFile is the hand-editable form: the catalogue once, then the
// examples. Parse accepts it and WriteJSON emits it, so a maintained dataset
// does not repeat every schema.
type datasetFile struct {
	Tools    []toolWire `json:"tools,omitempty"`
	Examples []Example  `json:"examples"`
}

// WriteJSON writes the hand-editable object form, indented.
func (d Dataset) WriteJSON(w io.Writer, indent string) error {
	f := datasetFile{Examples: d.Examples}
	if f.Examples == nil {
		f.Examples = []Example{}
	}
	if len(d.Tools) > 0 {
		f.Tools = make([]toolWire, 0, len(d.Tools))
		for _, t := range d.Tools {
			f.Tools = append(f.Tools, t.wire())
		}
	}
	enc := json.NewEncoder(w)
	enc.SetIndent("", indent)
	enc.SetEscapeHTML(false)
	return enc.Encode(f)
}

// JSON returns the hand-editable object form.
func (d Dataset) JSON() ([]byte, error) {
	var buf bytes.Buffer
	if err := d.WriteJSON(&buf, "  "); err != nil {
		return nil, err
	}
	return bytes.TrimRight(buf.Bytes(), "\n"), nil
}

// ParseFile reads a dataset file in any accepted form (see Parse).
func ParseFile(path string) (Dataset, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return Dataset{}, fmt.Errorf("finetune: read dataset: %w", err)
	}
	d, err := Parse(data)
	if err != nil {
		return Dataset{}, fmt.Errorf("%s: %w", path, err)
	}
	return d, nil
}

// Parse reads a dataset from any accepted form:
//
//	{"tools": [...], "examples": [{...}, ...]}   hand-editable wrapper
//	[{...}, {...}]                               bare array of examples
//	{...}\n{...}\n                               JSONL, the trainer's form
//
// JSONL is the canonical form and the one the trainer reads; the wrapper forms
// exist so a maintained dataset does not repeat its tool schemas. Blank lines
// and // or # comments are ignored in JSONL mode. When every JSONL line carries
// the same catalogue it is hoisted into Dataset.Tools and dropped from the
// examples, so a round trip through the wrapper form stays stable.
func Parse(data []byte) (Dataset, error) {
	trimmed := bytes.TrimLeft(data, " \t\r\n")
	if len(trimmed) == 0 {
		return Dataset{}, errors.New("empty dataset")
	}
	switch trimmed[0] {
	case '[':
		var ex []Example
		if err := json.Unmarshal(trimmed, &ex); err != nil {
			return Dataset{}, fmt.Errorf("dataset array: %w", err)
		}
		return Dataset{Examples: ex}, nil
	case '{':
		var wrap struct {
			Tools    []toolWire `json:"tools"`
			Examples *[]Example `json:"examples"`
		}
		// A JSONL file fails here (or has no "examples" key), and falls
		// through to the line reader.
		if err := json.Unmarshal(trimmed, &wrap); err == nil && wrap.Examples != nil {
			return Dataset{Tools: toolsFromWire(wrap.Tools), Examples: *wrap.Examples}, nil
		}
	}
	return parseJSONL(data)
}

// lineWire is one JSONL record as read.
type lineWire struct {
	Query     string     `json:"query"`
	Tools     []toolWire `json:"tools"`
	Answers   []Call     `json:"answers"`
	Reasoning string     `json:"reasoning"`
	System    string     `json:"system"`
}

func parseJSONL(data []byte) (Dataset, error) {
	var d Dataset
	var shared []byte // canonical catalogue, while every line agrees
	agreed := true
	for i, raw := range bytes.Split(data, []byte("\n")) {
		line := bytes.TrimSpace(stripComment(raw))
		if len(line) == 0 {
			continue
		}
		var w lineWire
		if err := json.Unmarshal(line, &w); err != nil {
			return Dataset{}, fmt.Errorf("line %d: %w", i+1, err)
		}
		e := Example{Query: w.Query, Answers: w.Answers, Reasoning: w.Reasoning, System: w.System}
		if len(w.Tools) > 0 {
			e.Tools = toolsFromWire(w.Tools)
			canon, err := json.Marshal(w.Tools)
			if err != nil {
				return Dataset{}, fmt.Errorf("line %d: tools: %w", i+1, err)
			}
			if shared == nil {
				shared = canon
			} else if agreed && !bytes.Equal(shared, canon) {
				agreed = false
			}
		}
		d.Examples = append(d.Examples, e)
	}
	if len(d.Examples) == 0 {
		return Dataset{}, errors.New("no examples")
	}
	if shared != nil && agreed {
		var tw []toolWire
		if err := json.Unmarshal(shared, &tw); err != nil {
			return Dataset{}, fmt.Errorf("tools: %w", err)
		}
		d.Tools = toolsFromWire(tw)
		for i := range d.Examples {
			d.Examples[i].Tools = nil
		}
	}
	return d, nil
}

// stripComment blanks a comment line in JSONL mode.
func stripComment(line []byte) []byte {
	s := bytes.TrimLeft(line, " \t")
	if bytes.HasPrefix(s, []byte("//")) || bytes.HasPrefix(s, []byte("#")) {
		return nil
	}
	return line
}

// Split divides the set into a training part and a held-out part for Eval. It
// is deterministic for a given seed and stratified, so a 10% hold-out still
// contains refusals to score; file order is preserved inside both parts. frac
// is the held-out share, clamped to [0, 0.5].
func (d Dataset) Split(seed int64, frac float64) (train, holdout Dataset) {
	if frac < 0 {
		frac = 0
	}
	if frac > 0.5 {
		frac = 0.5
	}
	train.Tools, holdout.Tools = d.Tools, d.Tools

	// Pick the held-out indices, a share of each sign, by shuffled order.
	rng := rand.New(rand.NewSource(seed))
	held := make([]bool, len(d.Examples))
	for _, pick := range [][]int{indicesOf(d, false), indicesOf(d, true)} {
		if len(pick) == 0 {
			continue
		}
		perm := rng.Perm(len(pick))
		n := int(float64(len(pick))*frac + 0.5)
		if n >= len(pick) {
			n = len(pick) - 1 // keep at least one training example
		}
		for _, k := range perm[:n] {
			held[pick[k]] = true
		}
	}
	for i, e := range d.Examples {
		if held[i] {
			holdout.Examples = append(holdout.Examples, e)
		} else {
			train.Examples = append(train.Examples, e)
		}
	}
	return train, holdout
}

// indicesOf returns the example indices of one sign (negative when neg is
// true), in file order.
func indicesOf(d Dataset, neg bool) []int {
	var out []int
	for i, e := range d.Examples {
		if e.Negative() == neg {
			out = append(out, i)
		}
	}
	sort.Ints(out)
	return out
}
