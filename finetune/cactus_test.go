package finetune

import (
	"context"
	"os"
	"reflect"
	"strings"
	"testing"
)

func TestFinetuneArgsMatchTheCLISurface(t *testing.T) {
	got := FinetuneArgs("data.jsonl", TrainOptions{
		Epochs:    20,
		BatchSize: 8,
		LoraRank:  32,
		MaxLen:    256,
		ValSplit:  0.1,
		Seed:      7,
		LR:        "1e-4",
		Out:       "adapter.safetensors",
	})
	want := []string{
		"finetune", "data.jsonl",
		"--epochs", "20",
		"--batch-size", "8",
		"--lora-rank", "32",
		"--max-len", "256",
		"--val-split", "0.1",
		"--seed", "7",
		"--lr", "1e-4",
		"--out", "adapter.safetensors",
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("FinetuneArgs =\n  %v\nwant\n  %v", got, want)
	}
	// Zero values must not appear: the trainer's own defaults are the point.
	if got := FinetuneArgs("d.jsonl", TrainOptions{}); !reflect.DeepEqual(got, []string{"finetune", "d.jsonl"}) {
		t.Errorf("FinetuneArgs with no options = %v, want just the subcommand and file", got)
	}
}

func TestBuildArgsMatchTheCLISurface(t *testing.T) {
	got := BuildArgs(BuildOptions{Lora: "a.safetensors", Layers: 8, Out: "tuned.cact"})
	want := []string{"build", "--lora", "a.safetensors", "--layers", "8", "--out", "tuned.cact"}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("BuildArgs = %v, want %v", got, want)
	}
	if got := BuildArgs(BuildOptions{Out: "tuned.cact"}); !reflect.DeepEqual(got, []string{"build", "--out", "tuned.cact"}) {
		t.Errorf("BuildArgs without an adapter = %v, want a plain archive", got)
	}
	if got := BuildArgs(BuildOptions{Checkpoint: "needle3.safetensors", Layers: 2, Out: "tiny.cact"}); !reflect.DeepEqual(got,
		[]string{"build", "needle3.safetensors", "--layers", "2", "--out", "tiny.cact"}) {
		t.Errorf("BuildArgs = %v, want the checkpoint as the positional argument", got)
	}
}

func TestGenerateDataArgs(t *testing.T) {
	got := GenerateDataArgs(GenerateOptions{Augment: "prompts.jsonl", NumSamples: 500, Out: "grown.jsonl"})
	want := []string{"generate-data", "--augment", "prompts.jsonl", "--num-samples", "500", "--output", "grown.jsonl"}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("GenerateDataArgs = %v, want %v", got, want)
	}
}

func TestBuildRequiresAnOutput(t *testing.T) {
	if _, err := (Cactus{}).Build(context.Background(), BuildOptions{}); err == nil {
		t.Fatal("Build without Out should fail before running anything")
	} else if !strings.Contains(err.Error(), "Out") {
		t.Fatalf("Build error = %v, want it to name Out", err)
	}
}

func TestCactusAvailable(t *testing.T) {
	if (Cactus{Bin: "cactus-that-does-not-exist"}).Available() {
		t.Errorf("Available() = true for a missing binary")
	}
	if !(Cactus{Bin: "go"}).Available() {
		t.Skipf("test host has no `go` on PATH")
	}
}

func TestFinetuneMissingBinaryNamesThePipInstall(t *testing.T) {
	dir := t.TempDir()
	data := dir + "/data.jsonl"
	if err := os.WriteFile(data, []byte("{}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	_, err := (Cactus{Bin: "cactus-that-does-not-exist"}).Finetune(context.Background(), data, TrainOptions{})
	if err == nil {
		t.Fatal("Finetune with a missing CLI should fail")
	}
	if !strings.Contains(err.Error(), "cactus-compute[train]") {
		t.Errorf("error = %v, want the install hint", err)
	}
	// A missing data file is reported before the CLI is even looked for.
	if _, err := (Cactus{Bin: "cactus"}).Finetune(context.Background(), dir+"/absent.jsonl", TrainOptions{}); err == nil ||
		!strings.Contains(err.Error(), "absent.jsonl") {
		t.Errorf("Finetune on a missing data file = %v, want the path named", err)
	}
}

func TestTailOfKeepsTheEndOfOutput(t *testing.T) {
	var b strings.Builder
	for i := 0; i < 20; i++ {
		b.WriteString("epoch line\n")
	}
	got := tailOf(b.String())
	if !strings.HasPrefix(got, "\noutput:\n  …") {
		t.Errorf("tailOf = %q, want an elided head", got)
	}
	if strings.Contains(got, "epoch line\n  epoch line\n  epoch line\n  epoch line\n  epoch line\n  epoch line\n  epoch line") {
		t.Errorf("tailOf kept too many lines: %q", got)
	}
	if tailOf("") != "" {
		t.Errorf("tailOf(\"\") should be empty")
	}
}
