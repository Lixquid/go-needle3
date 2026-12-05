package finetune

// Driving the Python trainer from Go.
//
// Training is upstream's job: the cactus-compute package runs LoRA on the
// frozen 20-layer base and `cactus build` merges the adapter, slices a
// subnetwork, quantises and repackages a .cact. Nothing here reimplements it;
// this file builds the exact command lines, runs them with the loss output
// streamed through, and reports which file came out — so a Go project's build
// step is one program with Go flags instead of a shell script of Python flags.
//
// The flags mirror cactus-compute 4.3.1. A zero field means "leave it to the
// trainer", so a caller only spells out what they are changing.

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"os"
	"os/exec"
	"strconv"
	"strings"
)

// Cactus locates the Python CLI.
type Cactus struct {
	// Bin is the executable: a name on PATH or a path to a venv's launcher
	// (on this machine /home/you/.venv/bin/cactus). Empty means "cactus".
	Bin string
	// Dir is the working directory for the commands, which is where the
	// trainer puts its --checkpoint-dir downloads and default outputs. Empty
	// means the current directory.
	Dir string
	// Env is extra environment for the commands (CACTUS_HF_REPO,
	// OPENROUTER_API_KEY, …), appended to the current process environment.
	Env []string
	// Stdout and Stderr receive the trainer's output, defaulting to this
	// process's own: training prints a loss per epoch and it is worth
	// watching. Set them to io.Discard to run quietly.
	Stdout io.Writer
	Stderr io.Writer
}

func (c Cactus) bin() string {
	if c.Bin == "" {
		return "cactus"
	}
	return c.Bin
}

// Available reports whether the CLI can be found. It is a LookPath check only:
// training also needs the [train] extra, which LookPath cannot see.
func (c Cactus) Available() bool {
	_, err := exec.LookPath(c.bin())
	return err == nil
}

// Version runs `cactus --version` and returns its trimmed output.
func (c Cactus) Version(ctx context.Context) (string, error) {
	out, err := c.run(ctx, nil, "--version")
	if err != nil {
		return "", err
	}
	return strings.TrimSpace(out), nil
}

// DefaultAdapterName is what the trainer writes when --out is omitted.
const DefaultAdapterName = "needle_lora.safetensors"

// TrainOptions are the `cactus finetune` knobs.
type TrainOptions struct {
	// Out is the adapter path. Empty lets the trainer choose
	// <CheckpointDir>/needle_lora.safetensors, and Finetune reports the path
	// it resolved.
	Out string
	// Epochs, BatchSize, LoraRank, LoraAlpha, MaxLen, ValSplit and Seed map to
	// the trainer's flags of the same name; zero omits each.
	Epochs    int
	BatchSize int
	LoraRank  int
	LoraAlpha float64
	MaxLen    int
	ValSplit  float64
	Seed      int
	// LR is the learning rate, as text so 1e-4 stays 1e-4.
	LR string
	// Checkpoint is the base checkpoint (a needle3.safetensors). Empty lets the
	// trainer download it from Hugging Face into CheckpointDir.
	Checkpoint string
	// CheckpointDir is where the trainer caches the base checkpoint.
	CheckpointDir string
	// Generate asks the trainer to synthesize extra examples with a hosted
	// model (needs an API key); zero omits it.
	Generate int
	// Model and Workers accompany Generate.
	Model   string
	Workers int
}

// FinetuneArgs builds the `cactus finetune` argument list for a data file. It
// is exported so the exact command line can be tested, printed by a dry run,
// and reproduced by hand.
func FinetuneArgs(dataPath string, o TrainOptions) []string {
	args := []string{"finetune", dataPath}
	add := func(flag, value string) {
		if value != "" {
			args = append(args, "--"+flag, value)
		}
	}
	addInt := func(flag string, v int) {
		if v != 0 {
			add(flag, strconv.Itoa(v))
		}
	}
	addFloat := func(flag string, v float64) {
		if v != 0 {
			add(flag, strconv.FormatFloat(v, 'g', -1, 64))
		}
	}
	addInt("epochs", o.Epochs)
	addInt("batch-size", o.BatchSize)
	addInt("lora-rank", o.LoraRank)
	addFloat("lora-alpha", o.LoraAlpha)
	addInt("max-len", o.MaxLen)
	addFloat("val-split", o.ValSplit)
	addInt("seed", o.Seed)
	add("lr", o.LR)
	add("checkpoint", o.Checkpoint)
	add("checkpoint-dir", o.CheckpointDir)
	addInt("generate", o.Generate)
	add("model", o.Model)
	addInt("workers", o.Workers)
	add("out", o.Out)
	return args
}

// Finetune runs `cactus finetune` on a JSONL data file and returns the adapter
// path it produced.
func (c Cactus) Finetune(ctx context.Context, dataPath string, o TrainOptions) (string, error) {
	if _, err := os.Stat(dataPath); err != nil {
		return "", fmt.Errorf("finetune: data file: %w", err)
	}
	if _, err := exec.LookPath(c.bin()); err != nil {
		return "", fmt.Errorf("finetune: %s not found: install it with pip install \"cactus-compute[train]\" "+
			"or point Cactus.Bin at the venv launcher (%w)", c.bin(), err)
	}
	args := FinetuneArgs(dataPath, o)
	if _, err := c.run(ctx, nil, args...); err != nil {
		return "", fmt.Errorf("finetune: %s %s: %w", c.bin(), strings.Join(args, " "), err)
	}
	out := o.Out
	if out == "" {
		dir := o.CheckpointDir
		if dir == "" {
			dir = "checkpoints"
		}
		out = dir + string(os.PathSeparator) + DefaultAdapterName
	}
	if _, err := os.Stat(out); err != nil {
		return out, fmt.Errorf("finetune: expected the adapter at %s but it is not there: %w", out, err)
	}
	return out, nil
}

// BuildOptions are the `cactus build` knobs.
type BuildOptions struct {
	// Lora is the adapter to merge. Empty builds a plain archive of the base
	// (useful as an apples-to-apples control at a given depth).
	Lora string
	// Layers slices the ladder to that depth (2..20). Zero keeps the full
	// twenty layers. One training run therefore serves every device budget:
	// build the depths you deploy and embed the one that fits.
	Layers int
	// Out is the .cact to write. Required.
	Out string
	// Platform also downloads that platform's engine beside the archive,
	// turning Out into a folder. Usually empty for a Go build.
	Platform string
	// Upload publishes the archive when CACTUS_HF_REPO is set.
	Upload bool
	// Checkpoint is the positional checkpoint argument; empty uses the cached
	// base.
	Checkpoint string
}

// BuildArgs builds the `cactus build` argument list.
func BuildArgs(o BuildOptions) []string {
	args := []string{"build"}
	if o.Checkpoint != "" {
		args = append(args, o.Checkpoint)
	}
	if o.Lora != "" {
		args = append(args, "--lora", o.Lora)
	}
	if o.Layers > 0 {
		args = append(args, "--layers", strconv.Itoa(o.Layers))
	}
	if o.Platform != "" {
		args = append(args, "--platform", o.Platform)
	}
	if o.Upload {
		args = append(args, "--upload")
	}
	if o.Out != "" {
		args = append(args, "--out", o.Out)
	}
	return args
}

// Build runs `cactus build`, producing the merged, sliced, quantised .cact at
// o.Out. It returns the archive inspected from disk, so a caller can check the
// depth and width it actually got and read the head warning before compiling
// the file into a binary.
func (c Cactus) Build(ctx context.Context, o BuildOptions) (Archive, error) {
	if o.Out == "" {
		return Archive{}, fmt.Errorf("finetune: Build needs Options.Out")
	}
	args := BuildArgs(o)
	if _, err := c.run(ctx, nil, args...); err != nil {
		return Archive{}, fmt.Errorf("finetune: %s %s: %w", c.bin(), strings.Join(args, " "), err)
	}
	a, err := InspectFile(o.Out)
	if err != nil {
		return Archive{}, err
	}
	return a, nil
}

// GenerateOptions are the `cactus generate-data` knobs: grow a small
// hand-written set with a hosted model (needs OPENROUTER_API_KEY).
type GenerateOptions struct {
	// Tools is a JSON file of tool definitions; empty reads stdin.
	Tools string
	// Augment seeds generation from an existing JSONL set.
	Augment string
	// NumSamples, BatchSize, Workers, Model map to the trainer's flags.
	NumSamples int
	BatchSize  int
	Workers    int
	Model      string
	// Out is --output; empty means needle_data.jsonl.
	Out string
}

// GenerateDataArgs builds the argument list.
func GenerateDataArgs(o GenerateOptions) []string {
	args := []string{"generate-data"}
	add := func(flag, value string) {
		if value != "" {
			args = append(args, "--"+flag, value)
		}
	}
	addInt := func(flag string, v int) {
		if v != 0 {
			add(flag, strconv.Itoa(v))
		}
	}
	add("tools", o.Tools)
	add("augment", o.Augment)
	addInt("num-samples", o.NumSamples)
	addInt("batch-size", o.BatchSize)
	addInt("workers", o.Workers)
	add("model", o.Model)
	add("output", o.Out)
	return args
}

// GenerateData runs `cactus generate-data`.
func (c Cactus) GenerateData(ctx context.Context, o GenerateOptions) error {
	args := GenerateDataArgs(o)
	if _, err := c.run(ctx, nil, args...); err != nil {
		return fmt.Errorf("finetune: %s %s: %w", c.bin(), strings.Join(args, " "), err)
	}
	return nil
}

// run executes one command, streaming its output and returning the combined
// text along with any error, whose message carries the tail of the output.
func (c Cactus) run(ctx context.Context, stdin io.Reader, args ...string) (string, error) {
	cmd := exec.CommandContext(ctx, c.bin(), args...)
	cmd.Dir = c.Dir
	if len(c.Env) > 0 {
		cmd.Env = append(os.Environ(), c.Env...)
	}
	var combined bytes.Buffer
	cmd.Stdout = io.MultiWriter(c.StdoutOrDefault(), &combined)
	cmd.Stderr = io.MultiWriter(c.StderrOrDefault(), &combined)
	if stdin != nil {
		cmd.Stdin = stdin
	}
	err := cmd.Run()
	if err != nil {
		return combined.String(), fmt.Errorf("%w%s", err, tailOf(combined.String()))
	}
	return combined.String(), nil
}

// StdoutOrDefault returns the sink for a command's stdout.
func (c Cactus) StdoutOrDefault() io.Writer {
	if c.Stdout != nil {
		return c.Stdout
	}
	return os.Stdout
}

// StderrOrDefault returns the sink for a command's stderr.
func (c Cactus) StderrOrDefault() io.Writer {
	if c.Stderr != nil {
		return c.Stderr
	}
	return os.Stderr
}

// tailOf quotes the last lines of output, which is where a Python traceback
// earns its keep.
func tailOf(s string) string {
	s = strings.TrimRight(s, "\n")
	if s == "" {
		return ""
	}
	lines := strings.Split(s, "\n")
	const keep = 6
	if len(lines) > keep {
		lines = append([]string{"…"}, lines[len(lines)-keep:]...)
	}
	return "\noutput:\n  " + strings.Join(lines, "\n  ")
}
