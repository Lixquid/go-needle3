package finetune

// The trained artefact's recipe.
//
// A .cact carries no metadata: the header says how the tensors are laid out
// and nothing about which prompts produced them. So the recipe lives beside the
// file — a JSON sidecar for humans and version control, and a generated Go file
// for the binary — and says what the compiled-in weights are, which dataset
// made them, and whether the confidence head survived the build.

import (
	"encoding/json"
	"fmt"
	"go/format"
	"os"
	"sort"
	"strings"
)

// Artifact records how a specialized archive was built and what came out.
type Artifact struct {
	// Names: the archive itself, the base it was fine-tuned from, the dataset
	// that drove it and the adapter in between.
	Archive string `json:"archive,omitempty"`
	Base    string `json:"base,omitempty"`
	Dataset string `json:"dataset,omitempty"`
	Adapter string `json:"adapter,omitempty"`

	// Dataset shape, so a reader can tell a 40-prompt tune from a 4,000-prompt
	// one without opening the file.
	Examples  int `json:"examples,omitempty"`
	Positives int `json:"positives,omitempty"`
	Negatives int `json:"negatives,omitempty"`

	// Training settings worth recording; only the ones the caller set.
	Epochs    int     `json:"epochs,omitempty"`
	LoraRank  int     `json:"lora_rank,omitempty"`
	LoraAlpha float64 `json:"lora_alpha,omitempty"`
	MaxLen    int     `json:"max_len,omitempty"`
	Seed      int     `json:"seed,omitempty"`
	Cactus    string  `json:"cactus,omitempty"`

	// What the build produced, read back off the archive rather than assumed.
	Layers int      `json:"layers,omitempty"`
	Bits   int      `json:"bits,omitempty"`
	Heads  []string `json:"heads,omitempty"`
	Size   int64    `json:"size,omitempty"`
	Digest string   `json:"digest,omitempty"`
	MaxSeq int      `json:"max_seq_len,omitempty"`
	KVBits int      `json:"kv_bits,omitempty"`

	// Built is when the archive was produced, as an RFC 3339 timestamp (a
	// string, so a recipe reads the same in JSON, in Go and in a diff).
	Built string `json:"built,omitempty"`
	// Notes carries anything the build wants the reader to know, typically the
	// archive's own warnings (a CQ4 export, a dropped confidence head).
	Notes []string `json:"notes,omitempty"`
	// EvalSummary is the last accuracy line measured for this artefact, if
	// any: it is what justifies compiling it in.
	EvalSummary string `json:"eval_summary,omitempty"`
}

// FromArchive fills the produced-by-the-build fields from an inspected .cact.
func (a *Artifact) FromArchive(arc Archive) {
	a.Layers = arc.Layers
	a.Bits = arc.DominantCQBits
	a.Heads = append([]string(nil), arc.Heads...)
	a.Size = int64(arc.Bytes)
	a.Digest = arc.Digest
	a.MaxSeq = arc.MaxSeqLen
	a.KVBits = arc.KVBits
	a.Notes = append(a.Notes, arc.Warnings()...)
}

// FromDataset records the shape of the set behind the tune.
func (a *Artifact) FromDataset(d Dataset) {
	a.Examples = d.Len()
	a.Positives = d.Positives()
	a.Negatives = d.Negatives()
}

// HasCalibratedConfidence reports whether Response.Confidence means anything
// for these weights: a local fine-tune drops the head, so only a platform
// fine-tune or the base model scores a call.
func (a Artifact) HasCalibratedConfidence() bool {
	for _, h := range a.Heads {
		if h == "confidence" {
			return true
		}
	}
	return false
}

func (a Artifact) String() string {
	var b strings.Builder
	name := a.Archive
	if name == "" {
		name = "weights"
	}
	fmt.Fprintf(&b, "%s: %d layers", name, a.Layers)
	if a.Bits > 0 {
		fmt.Fprintf(&b, ", CQ%d", a.Bits)
	}
	if a.Size > 0 {
		fmt.Fprintf(&b, ", %.1f MB", float64(a.Size)/(1024*1024))
	}
	if a.Examples > 0 {
		fmt.Fprintf(&b, ", from %d examples (%d refusals)", a.Examples, a.Negatives)
	}
	if a.Epochs > 0 {
		fmt.Fprintf(&b, ", %d epochs", a.Epochs)
	}
	if !a.HasCalibratedConfidence() {
		b.WriteString(", no confidence head")
	}
	return b.String()
}

// WriteMeta writes the recipe as JSON beside the archive.
func WriteMeta(path string, a Artifact) error {
	data, err := json.MarshalIndent(a, "", "  ")
	if err != nil {
		return fmt.Errorf("finetune: encode recipe: %w", err)
	}
	data = append(data, '\n')
	if err := os.WriteFile(path, data, 0o644); err != nil {
		return fmt.Errorf("finetune: write recipe: %w", err)
	}
	return nil
}

// ReadMeta reads a recipe written by WriteMeta.
func ReadMeta(path string) (Artifact, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return Artifact{}, fmt.Errorf("finetune: read recipe: %w", err)
	}
	var a Artifact
	if err := json.Unmarshal(data, &a); err != nil {
		return Artifact{}, fmt.Errorf("%s: %w", path, err)
	}
	return a, nil
}

// GoGen describes a generated Go file that embeds an archive.
type GoGen struct {
	// Package is the Go package to emit, e.g. "model".
	Package string
	// VarName names the embedded byte slice, e.g. "Tuned". The recipe goes in
	// VarName + "Info" unless MetaVarName says otherwise.
	VarName string
	// MetaVarName overrides the recipe variable's name.
	MetaVarName string
	// EmbedPath is the .cact path as the //go:embed directive must see it:
	// relative to the generated file. Keep it in the same directory and Go's
	// embed rules do the rest.
	EmbedPath string
	// Artifact is the recipe to compile in next to the bytes.
	Artifact Artifact
	// Doc adds lines to the variable's doc comment.
	Doc []string
	// FinetuneModulePath overrides the import path of this package, for a fork.
	FinetuneModulePath string
}

// DefaultFinetunePackagePath is the import path GenerateGo uses for the recipe
// type.
const DefaultFinetunePackagePath = "github.com/lixquid/go-needle3/finetune"

// GenerateGo renders the file: an embedded byte slice plus the recipe that
// produced it, so a binary carries its specialized weights and the provenance
// that explains them. The output is gofmt-formatted.
func GenerateGo(g GoGen) ([]byte, error) {
	if g.Package == "" {
		return nil, fmt.Errorf("finetune: GenerateGo needs a Package")
	}
	if g.VarName == "" {
		return nil, fmt.Errorf("finetune: GenerateGo needs a VarName")
	}
	if g.EmbedPath == "" {
		return nil, fmt.Errorf("finetune: GenerateGo needs an EmbedPath")
	}
	metaVar := g.MetaVarName
	if metaVar == "" {
		metaVar = g.VarName + "Info"
	}
	mod := g.FinetuneModulePath
	if mod == "" {
		mod = DefaultFinetunePackagePath
	}
	// Emitting into this package itself must not import itself.
	qualifier := "finetune."
	if g.Package == "finetune" {
		qualifier = ""
	}

	var b strings.Builder
	b.WriteString("// Code generated by needle-train. DO NOT EDIT.\n")
	if a := g.Artifact; a.Dataset != "" || a.Cactus != "" || a.Built != "" {
		if a.Dataset != "" {
			fmt.Fprintf(&b, "// Dataset: %s\n", a.Dataset)
		}
		if a.Adapter != "" {
			fmt.Fprintf(&b, "// Adapter:  %s\n", a.Adapter)
		}
		if a.Cactus != "" {
			fmt.Fprintf(&b, "// Trainer:  cactus-compute %s\n", a.Cactus)
		}
		if a.Built != "" {
			fmt.Fprintf(&b, "// Built:    %s\n", a.Built)
		}
	}
	b.WriteString("\npackage " + g.Package + "\n\n")

	if g.Package == "finetune" {
		b.WriteString("import _ \"embed\"\n\n")
	} else {
		fmt.Fprintf(&b, "import (\n\t_ \"embed\"\n\n\t%s %q\n)\n\n", "finetune", mod)
	}

	fmt.Fprintf(&b, "// %s holds the specialized Needle 3 weights described by %s.\n", g.VarName, metaVar)
	for _, line := range g.Doc {
		fmt.Fprintf(&b, "// %s\n", line)
		if strings.TrimSpace(line) == "" {
			b.WriteString("//\n")
		}
	}
	fmt.Fprintf(&b, "//\n//go:embed %s\nvar %s []byte\n\n", g.EmbedPath, g.VarName)

	fmt.Fprintf(&b, "// %s is the recipe behind %s: what it was trained on, how deep it was\n", metaVar, g.VarName)
	fmt.Fprintf(&b, "// sliced, and whether it kept the calibrated confidence head.\n")
	fmt.Fprintf(&b, "var %s = %sArtifact{\n", metaVar, qualifier)
	a := g.Artifact
	str := func(field, v string) {
		if v != "" {
			fmt.Fprintf(&b, "\t%s: %q,\n", field, v)
		}
	}
	num := func(field string, v int) {
		if v != 0 {
			fmt.Fprintf(&b, "\t%s: %d,\n", field, v)
		}
	}
	str("Archive", a.Archive)
	str("Base", a.Base)
	str("Dataset", a.Dataset)
	str("Adapter", a.Adapter)
	num("Examples", a.Examples)
	num("Positives", a.Positives)
	num("Negatives", a.Negatives)
	num("Epochs", a.Epochs)
	num("LoraRank", a.LoraRank)
	if a.LoraAlpha != 0 {
		fmt.Fprintf(&b, "\tLoraAlpha: %v,\n", a.LoraAlpha)
	}
	num("MaxLen", a.MaxLen)
	num("Seed", a.Seed)
	str("Cactus", a.Cactus)
	num("Layers", a.Layers)
	num("Bits", a.Bits)
	num("Size", int(a.Size))
	str("Digest", a.Digest)
	num("MaxSeq", a.MaxSeq)
	num("KVBits", a.KVBits)
	if len(a.Heads) > 0 {
		fmt.Fprintf(&b, "\tHeads: []string{%s},\n", quotedList(a.Heads))
	}
	if len(a.Notes) > 0 {
		fmt.Fprintf(&b, "\tNotes: []string{\n")
		for _, n := range a.Notes {
			fmt.Fprintf(&b, "\t\t%s,\n", strconvQuote(n))
		}
		b.WriteString("\t},\n")
	}
	str("EvalSummary", a.EvalSummary)
	str("Built", a.Built)
	b.WriteString("}\n")

	out, err := format.Source([]byte(b.String()))
	if err != nil {
		return []byte(b.String()), fmt.Errorf("finetune: generated code does not parse: %w", err)
	}
	return out, nil
}

func quotedList(ss []string) string {
	out := make([]string, 0, len(ss))
	for _, s := range ss {
		out = append(out, strconvQuote(s))
	}
	return strings.Join(out, ", ")
}

func strconvQuote(s string) string { return fmt.Sprintf("%q", s) }

// SortedNotes is a helper for deterministic recipe output when notes were
// gathered from several places.
func (a *Artifact) sortNotes() {
	if len(a.Notes) > 1 && !sort.StringsAreSorted(a.Notes) {
		sort.Strings(a.Notes)
	}
}
