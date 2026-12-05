package main

import (
	"bytes"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/lixquid/go-needle3/finetune"
)

// writeDataset drops a small smart-home dataset and its toolset into dir and
// returns their paths.
func writeDataset(t *testing.T, dir string) (dataset, tools string) {
	t.Helper()
	dataset = filepath.Join(dir, "prompts.json")
	tools = filepath.Join(dir, "tools.json")
	body := `{
  "examples": [
    {"query": "dim the kitchen to 10", "answers": [{"name": "set_lights", "arguments": {"room": "kitchen", "brightness": 10}}],
     "reasoning": "'kitchen' -> room; 'to 10' -> brightness"},
    {"query": "make the study 21 degrees", "answers": [{"name": "set_climate", "arguments": {"room": "study", "temperature": 21}}],
     "reasoning": "'study' -> room; '21 degrees' -> temperature"},
    {"query": "cool the lounge to 18", "answers": [{"name": "set_climate", "arguments": {"room": "lounge", "temperature": 18, "mode": "cool"}}],
     "reasoning": "'lounge' -> room; '18' -> temperature; 'cool' -> mode"},
    {"query": "kill the lights in the cellar", "answers": [{"name": "set_lights", "arguments": {"room": "cellar", "on": false}}],
     "reasoning": "'cellar' -> room; 'kill' -> on:false"},
    {"query": "what a lovely day", "answers": []}
  ]
}`
	if err := os.WriteFile(dataset, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	toolsBody := `[{"name":"set_lights","description":"lights","parameters":{"type":"object","properties":{"room":{"type":"string"},"on":{"type":"boolean"},"brightness":{"type":"integer"}},"required":["room"]}},
{"name":"set_climate","description":"climate","parameters":{"type":"object","properties":{"room":{"type":"string"},"temperature":{"type":"number"},"mode":{"type":"string","enum":["heat","cool","auto"]}},"required":["room","temperature"]}}]`
	if err := os.WriteFile(tools, []byte(toolsBody), 0o644); err != nil {
		t.Fatal(err)
	}
	return dataset, tools
}

func runCLI(t *testing.T, args ...string) (code int, stdout, stderr string) {
	t.Helper()
	var out, errb bytes.Buffer
	code = runMain(args, &out, &errb)
	return code, out.String(), errb.String()
}

func TestCheckAcceptsAGoodDataset(t *testing.T) {
	dir := t.TempDir()
	dataset, tools := writeDataset(t, dir)
	code, stdout, stderr := runCLI(t, "-tools", tools, "-check", dataset)
	if code != 0 {
		t.Fatalf("check exit = %d, stdout=%q stderr=%q", code, stdout, stderr)
	}
	if !strings.Contains(stdout, "ready for training") {
		t.Errorf("stdout = %q", stdout)
	}
}

func TestCheckRejectsADatasetWithoutTools(t *testing.T) {
	dir := t.TempDir()
	dataset, _ := writeDataset(t, dir)
	code, _, stderr := runCLI(t, "-check", dataset)
	if code != 2 {
		t.Fatalf("exit = %d, want 2 for a dataset with no catalogue", code)
	}
	if !strings.Contains(stderr, "no tools") {
		t.Errorf("stderr = %q, want the review's complaint", stderr)
	}
}

func TestCheckCatchesASchemaViolation(t *testing.T) {
	dir := t.TempDir()
	dataset, tools := writeDataset(t, dir)
	data, _ := os.ReadFile(dataset)
	// A temperature given as a string: the trainer would happily learn it and
	// the engine would hand the app a string where a number belongs.
	body := strings.Replace(string(data), `"temperature": 21`, `"temperature": "21"`, 1)
	if err := os.WriteFile(dataset, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	code, _, stderr := runCLI(t, "-tools", tools, "-check", dataset)
	if code != 2 {
		t.Fatalf("exit = %d, want 2; stderr=%q", code, stderr)
	}
	if !strings.Contains(stderr, "expected number, got string") {
		t.Errorf("stderr = %q, want the type complaint", stderr)
	}
}

func TestDryRunPrintsTheCactusCommands(t *testing.T) {
	dir := t.TempDir()
	dataset, tools := writeDataset(t, dir)
	out := filepath.Join(dir, "model", "tuned.cact")
	code, stdout, stderr := runCLI(t,
		"-tools", tools, "-dry-run", "-out", out, "-layers", "8",
		"-gen", filepath.Join(dir, "model", "tuned_gen.go"), "-pkg", "model", dataset)
	if code != 0 {
		t.Fatalf("dry run exit = %d, stderr=%q", code, stderr)
	}
	if !strings.Contains(stderr, "cactus finetune") || !strings.Contains(stderr, "--epochs 10") {
		t.Errorf("stderr = %q, want the finetune command line", stderr)
	}
	if !strings.Contains(stderr, "cactus build") || !strings.Contains(stderr, "--layers 8") {
		t.Errorf("stderr = %q, want the build command line", stderr)
	}
	if !strings.Contains(stdout, "var Tuned8L []byte") || !strings.Contains(stdout, "//go:embed tuned-8.cact") {
		t.Errorf("stdout = %q, want the generated file's shape", stdout)
	}
	// A dry run writes the JSONL the trainer will read, and nothing else.
	if _, err := os.Stat(filepath.Join(dir, "model", "tuned.train.jsonl")); err != nil {
		t.Errorf("dry run should still write the JSONL: %v", err)
	}
	if _, err := os.Stat(filepath.Join(dir, "model", "tuned_gen.go")); !os.IsNotExist(err) {
		t.Errorf("dry run wrote %v", err)
	}
}

func TestTrainNeedsThePythonCLI(t *testing.T) {
	dir := t.TempDir()
	dataset, tools := writeDataset(t, dir)
	code, _, stderr := runCLI(t,
		"-tools", tools, "-cactus", "cactus-not-installed",
		"-out", filepath.Join(dir, "tuned.cact"), dataset)
	if code != 1 {
		t.Fatalf("exit = %d, want 1 when the trainer is missing", code)
	}
	if !strings.Contains(stderr, `cactus-compute[train]`) {
		t.Errorf("stderr = %q, want the pip install hint", stderr)
	}
}

func TestSkipTrainStopsAfterTheJSONL(t *testing.T) {
	dir := t.TempDir()
	dataset, tools := writeDataset(t, dir)
	jsonl := filepath.Join(dir, "train.jsonl")
	code, _, stderr := runCLI(t, "-tools", tools, "-skip-train", "-jsonl", jsonl,
		"-out", filepath.Join(dir, "tuned.cact"), "-holdout", "0.2", "-seed", "3", dataset)
	if code != 0 {
		t.Fatalf("exit = %d, stderr=%q", code, stderr)
	}
	data, err := os.ReadFile(jsonl)
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimRight(string(data), "\n"), "\n")
	// 20% of 5 is one held out, so four lines remain for training.
	if len(lines) != 4 {
		t.Errorf("wrote %d training lines, want 4:\n%s", len(lines), data)
	}
	back, err := finetune.Parse(data)
	if err != nil {
		t.Fatalf("the JSONL we wrote does not parse back: %v", err)
	}
	if len(back.Tools) != 2 {
		t.Errorf("the catalogue was not carried into the JSONL: %+v", back.Tools)
	}
}

func TestGenMustSitBesideTheArchive(t *testing.T) {
	dir := t.TempDir()
	dataset, tools := writeDataset(t, dir)
	code, _, stderr := runCLI(t, "-tools", tools, "-dry-run",
		"-out", filepath.Join(dir, "model", "tuned.cact"),
		"-gen", filepath.Join(dir, "gen.go"), dataset)
	if code != 2 {
		t.Fatalf("exit = %d, want 2 for a -gen outside the archive directory", code)
	}
	if !strings.Contains(stderr, "parent directory") {
		t.Errorf("stderr = %q, want the //go:embed explanation", stderr)
	}
}

func TestMissingArguments(t *testing.T) {
	if code, _, _ := runCLI(t); code != 2 {
		t.Errorf("no arguments: exit = %d, want 2", code)
	}
	if code, _, _ := runCLI(t, "-check", "a.json", "b.json"); code != 2 {
		t.Errorf("two datasets: exit = %d, want 2", code)
	}
	if code, _, _ := runCLI(t, "-check", "/nonexistent/prompts.jsonl"); code != 2 {
		t.Errorf("missing file: exit = %d, want 2", code)
	}
}

func TestParseDepths(t *testing.T) {
	cases := []struct {
		in      string
		want    []int
		wantErr bool
	}{
		{"", []int{0}, false},
		{"8", []int{8}, false},
		{"20,4,8", []int{4, 8, 20}, false},
		{"8, 8 ,4", []int{4, 8}, false},
		{"1", nil, true},
		{"21", nil, true},
		{"eight", nil, true},
		{",", nil, true},
	}
	for _, tc := range cases {
		got, err := parseDepths(tc.in)
		if tc.wantErr {
			if err == nil {
				t.Errorf("parseDepths(%q) = %v, want an error", tc.in, got)
			}
			continue
		}
		if err != nil {
			t.Errorf("parseDepths(%q): %v", tc.in, err)
			continue
		}
		if !reflect.DeepEqual(got, tc.want) {
			t.Errorf("parseDepths(%q) = %v, want %v", tc.in, got, tc.want)
		}
	}
}

func TestArtifactAndGenNaming(t *testing.T) {
	cases := []struct {
		out   string
		depth int
		want  string
	}{
		{"tuned.cact", 0, "tuned.cact"},
		{"tuned.cact", 8, "tuned-8.cact"},
		{"model/tuned", 4, "model/tuned-4"},
		{"model/tuned.bin", 20, "model/tuned-20.bin"},
	}
	for _, tc := range cases {
		if got := artifactPath(tc.out, tc.depth); got != tc.want {
			t.Errorf("artifactPath(%q, %d) = %q, want %q", tc.out, tc.depth, got, tc.want)
		}
	}
	if p, v := genName("model/tuned_gen.go", "Tuned", 0); p != "model/tuned_gen.go" || v != "Tuned" {
		t.Errorf("genName full depth = %s, %s", p, v)
	}
	if p, v := genName("model/tuned_gen.go", "Tuned", 8); p != "model/tuned_gen-8.go" || v != "Tuned8L" {
		t.Errorf("genName 8L = %s, %s", p, v)
	}
}

func TestGenPackageInference(t *testing.T) {
	cases := map[string]string{
		"model/tuned_gen.go": "model",
		"assets_2/tuned.go":  "assets_2",
		"9lives/x.go":        "_lives", // a leading digit is not a legal identifier
		"weird-dir/tuned.go": "weird_dir",
	}
	for path, want := range cases {
		if got := genPackage("", path); got != want {
			t.Errorf("genPackage(%q) = %q, want %q", path, got, want)
		}
	}
	if got := genPackage("custom", "model/x.go"); got != "custom" {
		t.Errorf("-pkg must win: %q", got)
	}
	if got := genPackage("", "tuned.go"); got != "main" {
		t.Errorf("a file at the module root should default to main, got %q", got)
	}
}

func TestEvalOnlyNeedsWeights(t *testing.T) {
	dir := t.TempDir()
	dataset, tools := writeDataset(t, dir)
	code, _, stderr := runCLI(t, "-tools", tools, "-eval-only", "-no-base", dataset)
	if code != 2 {
		t.Fatalf("exit = %d, want 2 when -weights is empty", code)
	}
	if !strings.Contains(stderr, "-weights") {
		t.Errorf("stderr = %q, want it to name -weights", stderr)
	}
}

func TestEvalOnlyWritesNothing(t *testing.T) {
	dir := t.TempDir()
	dataset, tools := writeDataset(t, dir)
	// The archive does not exist, so the run fails at load — after the point
	// where a training run would have written its JSONL.
	code, _, stderr := runCLI(t, "-tools", tools, "-quiet", "-eval-only", "-no-base",
		"-out", filepath.Join(dir, "tuned.cact"), "-weights", filepath.Join(dir, "absent.cact"), dataset)
	if code != 1 {
		t.Fatalf("exit = %d, want 1 for an unreadable archive; stderr=%q", code, stderr)
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 2 {
		var names []string
		for _, e := range entries {
			names = append(names, e.Name())
		}
		t.Errorf("eval-only left %v in the directory, want only the two input files", names)
	}
}

func TestNumbersList(t *testing.T) {
	if got := numbersList(nil); got != "none" {
		t.Errorf("numbersList(nil) = %q", got)
	}
	if got := numbersList([]int{3, 9}); got != "3,9" {
		t.Errorf("numbersList = %q", got)
	}
}
