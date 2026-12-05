// Command needle-train turns a set of positive and negative prompts into a
// specialized Needle 3 archive that a Go binary compiles in.
//
// It is the one program in the loop that touches Python: it reviews the
// dataset, writes the JSONL the trainer reads, shells out to
// `cactus finetune` and `cactus build`, inspects what came out, and (with
// -eval) measures the accuracy gain with the pure-Go engine — so the answer to
// "did the fine-tune help?" arrives from the same command that made the
// weights. Reviewing, splitting and scoring need no Python at all.
//
// Usage:
//
//	needle-train [flags] <dataset.json|dataset.jsonl>
//
// A normal run:
//
//	needle-train -out model/tuned.cact -gen model/tuned_gen.go -pkg model \
//	    -layers 8 -epochs 30 -eval prompts.jsonl
//
// which writes model/tuned-8.cact and its .meta.json recipe, plus a
// model/tuned_gen.go holding:
//
//	//go:embed tuned-8.cact
//	var Tuned8L []byte
//
// Point an engine at it and the binary carries its tuned model exactly as it
// carried the base one:
//
//	agent, _ := pure.New(needle.Options{Weights: model.Tuned8L, Tools: tools})
//
// Modes:
//
//	-check      review the dataset and stop (no Python needed at all)
//	-dry-run    print the cactus command lines instead of running them
//	-eval-only  skip training and building; score -weights against the dataset
//	(default)   train, build, and score what was built against the base
//
// Exit status:
//
//	0   the run finished; every artifact it produced passed inspection
//	1   a step failed (cactus, the model load, or an eval errored)
//	2   user error: bad flags, an unreadable dataset, or a dataset with errors
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"

	needle "github.com/lixquid/go-needle3"
	"github.com/lixquid/go-needle3/engine/pure"
	"github.com/lixquid/go-needle3/finetune"
	"github.com/lixquid/go-needle3/model"
)

type options struct {
	// Dataset and outputs.
	dataset   string
	toolsFile string
	out       string
	jsonl     string
	layers    string
	gen       string
	genPkg    string
	genVar    string
	meta      bool

	// Trainer wiring.
	cactus        string
	dir           string
	checkpointDir string
	adapter       string
	epochs        int
	batch         int
	rank          int
	alpha         float64
	maxLen        int
	valSplit      float64
	seed          int
	lr            string
	skipTrain     bool

	// Dataset handling.
	holdout float64

	// Evaluation.
	eval       bool
	evalOnly   bool
	weights    string
	base       string
	noBase     bool
	maxQueries int
	system     string
	failures   int

	// Modes.
	check  bool
	dryRun bool
	quiet  bool
	ver    bool
}

const usageText = `usage: needle-train [flags] <dataset.json|dataset.jsonl>

Builds a specialized Needle 3 .cact from a set of prompts, ready to be
compiled into a Go binary in place of the base model.

Dataset forms (auto-detected):
  {"tools":[…],"examples":[…]}    a hand-editable wrapper
  [{"query":…}, …]                a bare array of examples
  {"query":…}\n{"query":…}          JSONL, what the trainer reads

An example is positive when it expects calls and negative when it expects
none, so "answers": [] is how an off-topic prompt is written down:

  {"query": "dim the kitchen to 10",
   "answers": [{"name": "set_lights",
                "arguments": {"room": "kitchen", "brightness": 10}}],
   "reasoning": "'kitchen' -> room; 'to 10' -> brightness"}

Flags:`

const detailsText = `
Examples:

  needle-train -check prompts.jsonl
      Review the dataset: every answer names a tool that exists, every
      argument a property of the right type, enough refusals, nothing the
      trainer would truncate. Exits 2 on a problem worth fixing first.

  needle-train -tools tools.json -out model/tuned.cact -gen model/tuned_gen.go \
      -pkg model -epochs 30 prompts.jsonl
      Train at full depth, write model/tuned.cact with its recipe, and
      generate the embed file for the app to use as model.Tuned.

  needle-train -out model/tuned.cact -layers 4,8,20 -gen model/tuned_gen.go prompts.jsonl
      One training run, three archives: tuned-4.cact, tuned-8.cact,
      tuned-20.cact as Tuned4L, Tuned8L, Tuned20L. The ladder means one tune
      covers every size budget; pick the depth that fits and embed it.

  needle-train -eval-only -base model/needle3.cact -weights model/tuned-8.cact prompts.jsonl
      Score base against tuned on the held-out prompts and list the misses.

Reading the numbers: an eval prints exact-call accuracy (the ordered outcome,
as upstream scores it), how often the right tool was chosen, argument F1, and
the refusal rate — the last is what a dataset short of negative prompts
quietly loses. A locally built archive carries no confidence head, so route on
measured accuracy rather than Response.Confidence.
`

func main() {
	os.Exit(runMain(os.Args[1:], os.Stdout, os.Stderr))
}

// runMain is main without the process exit, so flag handling is testable.
func runMain(argv []string, stdout, stderr io.Writer) int {
	var o options
	fs := flag.NewFlagSet("needle-train", flag.ContinueOnError)
	fs.SetOutput(stderr)
	fs.Usage = func() {
		fmt.Fprint(stderr, usageText)
		fs.PrintDefaults()
		fmt.Fprint(stderr, detailsText)
	}

	fs.StringVar(&o.toolsFile, "tools", "", "JSON file of tool definitions, used as the dataset's catalogue")
	fs.StringVar(&o.out, "out", "tuned.cact", "archive to write; a depth names it <out>-N.cact")
	fs.StringVar(&o.jsonl, "jsonl", "", "where to write the canonical JSONL for the trainer (default <out>.train.jsonl)")
	fs.StringVar(&o.layers, "layers", "", "comma-separated ladder depths to build, e.g. 4,8 (default: the full 20)")
	fs.StringVar(&o.gen, "gen", "", "generate a Go file embedding each built archive; it must sit beside -out")
	fs.StringVar(&o.genPkg, "pkg", "", "package for -gen (default: inferred from its directory name)")
	fs.StringVar(&o.genVar, "var", "Tuned", "variable name for -gen; depths become <var>4L, <var>8L")
	fs.BoolVar(&o.meta, "meta", true, "write a <archive>.meta.json recipe beside each archive")

	fs.StringVar(&o.cactus, "cactus", "cactus", "the cactus CLI: a name on PATH or a venv launcher")
	fs.StringVar(&o.dir, "dir", "", "working directory for the trainer (its default paths are relative)")
	fs.StringVar(&o.checkpointDir, "checkpoint-dir", "", "where the trainer caches the base checkpoint")
	fs.StringVar(&o.adapter, "adapter", "", "reuse this adapter.safetensors instead of training one")
	fs.IntVar(&o.epochs, "epochs", 10, "training epochs (the trainer's own default of 3 is rarely enough for a few hundred prompts)")
	fs.IntVar(&o.batch, "batch-size", 16, "training batch size")
	fs.IntVar(&o.rank, "lora-rank", 16, "LoRA rank; 32 helps when the misses are argument values rather than tool choice")
	fs.Float64Var(&o.alpha, "lora-alpha", 32, "LoRA alpha")
	fs.IntVar(&o.maxLen, "max-len", 1024, "longest rendered example; the trainer truncates anything longer")
	fs.Float64Var(&o.valSplit, "val-split", 0.1, "the trainer's validation split (0 disables it)")
	fs.IntVar(&o.seed, "seed", 0, "training seed; also fixes the -holdout split")
	fs.StringVar(&o.lr, "lr", "1e-4", "learning rate")
	fs.BoolVar(&o.skipTrain, "skip-train", false, "review and write the JSONL only: no training, no build")

	fs.Float64Var(&o.holdout, "holdout", 0.1, "share of examples held out of training and scored afterwards")

	fs.BoolVar(&o.eval, "eval", false, "score the built archives against the held-out examples (pure engine: a few seconds per prompt)")
	fs.BoolVar(&o.evalOnly, "eval-only", false, "skip training and building; score -weights (and -base) only")
	fs.StringVar(&o.weights, "weights", "", "comma-separated .cact files to score, with -eval-only")
	fs.StringVar(&o.base, "base", "", "base archive to compare against (default: the embedded needle3.cact)")
	fs.BoolVar(&o.noBase, "no-base", false, "do not score the base model alongside the built archives")
	fs.IntVar(&o.maxQueries, "max-queries", 0, "cap the examples scored (0 = all)")
	fs.StringVar(&o.system, "system", "", "environment facts to use for every eval turn")
	fs.IntVar(&o.failures, "failures", 12, "failure lines to print per eval")

	fs.BoolVar(&o.check, "check", false, "review the dataset and stop")
	fs.BoolVar(&o.dryRun, "dry-run", false, "print the cactus commands instead of running them")
	fs.BoolVar(&o.quiet, "quiet", false, "less progress output")
	fs.BoolVar(&o.ver, "version", false, "print the cactus version and stop")

	if err := fs.Parse(argv); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	rest := fs.Args()
	if len(rest) != 1 {
		fmt.Fprintln(stderr, "needle-train: exactly one dataset file is required (see -h)")
		return 2
	}
	o.dataset = rest[0]
	return run(context.Background(), &o, stdout, stderr)
}

func run(ctx context.Context, o *options, stdout, stderr io.Writer) int {
	log := func(format string, args ...any) {
		if !o.quiet {
			fmt.Fprintf(stderr, "needle-train: "+format+"\n", args...)
		}
	}
	fail := func(err error) int {
		fmt.Fprintf(stderr, "needle-train: %v\n", err)
		return 1
	}

	cactus := finetune.Cactus{Bin: o.cactus, Dir: o.dir, Stdout: stderr, Stderr: stderr}
	if o.ver {
		v, err := cactus.Version(ctx)
		if err != nil {
			return fail(err)
		}
		fmt.Fprintln(stdout, v)
		return 0
	}

	// 1. Load the dataset, attach a catalogue, and review it.
	ds, err := finetune.ParseFile(o.dataset)
	if err != nil {
		fmt.Fprintf(stderr, "needle-train: %v\n", err)
		return 2
	}
	if o.toolsFile != "" {
		tools, err := readTools(o.toolsFile)
		if err != nil {
			fmt.Fprintf(stderr, "needle-train: %v\n", err)
			return 2
		}
		ds.Tools = tools
	}
	review := ds.Review(finetune.Checks{MaxTokens: o.maxLen})
	for _, n := range review.Notes() {
		fmt.Fprintf(stderr, "needle-train: %s\n", n)
	}
	if err := review.Err(); err != nil {
		// The review's own message is already prefixed for a library caller.
		fmt.Fprintf(stderr, "needle-train: %s\n", strings.TrimPrefix(err.Error(), "finetune: "))
		return 2
	}
	log("%d examples (%d positive, %d refusal) from %s",
		ds.Len(), ds.Positives(), ds.Negatives(), filepath.Base(o.dataset))

	if o.check {
		fmt.Fprintln(stdout, "dataset is ready for training")
		return 0
	}

	// 2. Split: the trainer sees the training part, an eval scores the rest.
	trainSet, held := ds.Split(int64(o.seed), o.holdout)
	evalSet := ds
	if o.holdout > 0 && held.Len() > 0 {
		evalSet = held
	}
	jsonlPath := o.jsonl
	if jsonlPath == "" {
		jsonlPath = strings.TrimSuffix(o.out, filepath.Ext(o.out)) + ".train.jsonl"
	}
	// A build step should not fail because a directory was not there yet.
	// Eval-only mode reads archives and writes nothing.
	if o.evalOnly {
		log("scoring %d of %d examples against %s", evalSet.Len(), ds.Len(), firstNonEmpty(o.weights, "-weights"))
	} else {
		for _, dir := range []string{filepath.Dir(o.out), filepath.Dir(jsonlPath)} {
			if dir != "" && dir != "." {
				if err := os.MkdirAll(dir, 0o755); err != nil {
					return fail(fmt.Errorf("create %s: %w", dir, err))
				}
			}
		}
		if err := writeJSONL(jsonlPath, trainSet); err != nil {
			return fail(err)
		}
		log("wrote %s: %d training, %d held out", filepath.Base(jsonlPath), trainSet.Len(), evalSet.Len())
	}
	if o.skipTrain && !o.evalOnly {
		return 0
	}

	// 3. Train the adapter, unless one was supplied or this is eval-only.
	adapter := o.adapter
	if !o.evalOnly && adapter == "" {
		if o.dryRun {
			log("would run: %s %s", o.cactus, strings.Join(finetune.FinetuneArgs(jsonlPath, trainOptions(o)), " "))
		} else {
			if !cactus.Available() {
				fmt.Fprintf(stderr, "needle-train: %q not found.\n"+
					"  Training runs in Python: pip install \"cactus-compute[train]\", or pass -cactus /path/to/venv/bin/cactus.\n"+
					"  Everything else here — review, split, -eval — needs only Go.\n", o.cactus)
				return 1
			}
			path, err := cactus.Finetune(ctx, jsonlPath, trainOptions(o))
			if err != nil {
				return fail(err)
			}
			adapter = path
			log("adapter: %s", filepath.Base(adapter))
		}
	}

	// 4. Build one archive per requested depth, and inspect what came out.
	depths, err := parseDepths(o.layers)
	if err != nil {
		fmt.Fprintf(stderr, "needle-train: %v\n", err)
		return 2
	}
	var artifacts []built
	for _, depth := range depths {
		path := artifactPath(o.out, depth)
		b := built{path: path, depth: depth}
		if o.dryRun {
			log("would run: %s %s", o.cactus, strings.Join(finetune.BuildArgs(finetune.BuildOptions{
				Lora: firstNonEmpty(adapter, "adapter.safetensors"), Layers: depth, Out: path,
			}), " "))
			artifacts = append(artifacts, b)
			continue
		}
		if o.evalOnly {
			artifacts = append(artifacts, b)
			continue
		}
		arc, err := cactus.Build(ctx, finetune.BuildOptions{Lora: adapter, Layers: depth, Out: path})
		if err != nil {
			return fail(err)
		}
		log("%s", arc)
		for _, w := range arc.Warnings() {
			fmt.Fprintf(stderr, "needle-train: note: %s\n", w)
		}
		b.archive = arc
		artifacts = append(artifacts, b)
	}

	// 5. Recipe sidecar and the generated embed file, so the artefact can
	//    explain itself long after the training directory is gone.
	recipe := finetune.Artifact{
		Base:      baseLabel(o.base),
		Dataset:   o.dataset,
		Adapter:   adapter,
		Epochs:    o.epochs,
		LoraRank:  o.rank,
		LoraAlpha: o.alpha,
		MaxLen:    o.maxLen,
		Seed:      o.seed,
		Built:     time.Now().UTC().Format(time.RFC3339),
	}
	if v, err := cactus.Version(ctx); err == nil && v != "" {
		recipe.Cactus = v
	}
	for _, b := range artifacts {
		a := recipe
		a.Archive = filepath.Base(b.path)
		a.FromArchive(b.archive)
		a.FromDataset(trainSet)
		if o.meta && !o.dryRun && !o.evalOnly {
			if _, err := os.Stat(b.path); err != nil {
				// Nothing built (a --skip path); no recipe to write.
				continue
			}
			if err := finetune.WriteMeta(b.path+".meta.json", a); err != nil {
				return fail(err)
			}
		}
		if o.gen == "" {
			continue
		}
		genPath, varName := genName(o.gen, o.genVar, b.depth)
		if filepath.Dir(genPath) != filepath.Dir(b.path) {
			fmt.Fprintf(stderr, "needle-train: -gen %s must sit beside the archive %s: "+
				"//go:embed cannot reach a parent directory\n", genPath, b.path)
			return 2
		}
		src, err := finetune.GenerateGo(finetune.GoGen{
			Package:   genPackage(o.genPkg, genPath),
			VarName:   varName,
			EmbedPath: filepath.Base(b.path),
			Artifact:  a,
		})
		if err != nil {
			return fail(err)
		}
		if o.dryRun {
			fmt.Fprintf(stdout, "%s: var %s []byte //go:embed %s\n", genPath, varName, filepath.Base(b.path))
			continue
		}
		if err := os.WriteFile(genPath, src, 0o644); err != nil {
			return fail(fmt.Errorf("write %s: %w", genPath, err))
		}
		log("wrote %s (var %s)", filepath.Base(genPath), varName)
	}

	// 6. Score it. Comparing against the base is the point: without the
	//    control, a fine-tune's accuracy number means nothing on its own.
	doEval := o.eval || o.evalOnly
	if !doEval || o.dryRun {
		if !o.dryRun && !doEval {
			log("done (add -eval to measure the accuracy change, or -check to stop at review)")
		}
		return 0
	}
	sources, err := o.evalSources(artifacts)
	if err != nil {
		fmt.Fprintf(stderr, "needle-train: %v\n", err)
		return 2
	}
	var previous *finetune.EvalReport
	for _, src := range sources {
		rep, err := scoreOne(src, evalSet, o)
		if err != nil {
			return fail(err)
		}
		fmt.Fprint(stdout, strings.TrimRight(rep.Summary(), "\n")+"\n")
		if f := rep.Failures(o.failures); f != "" {
			fmt.Fprint(stdout, f)
		}
		if previous != nil {
			gained, lost := rep.Flips(previous)
			fmt.Fprintf(stdout, "  vs %s: %+d exact (gained %s, lost %s)\n",
				previous.Label, rep.All().Exact-previous.All().Exact,
				numbersList(gained), numbersList(lost))
		}
		previous = rep
	}
	return 0
}

// built is one archive this run produced, or would produce.
type built struct {
	path    string
	depth   int // 0 means the full depth, so no --layers was passed
	archive finetune.Archive
}

// weightSource is one set of bytes to score, named for the report.
type weightSource struct {
	label string
	path  string // empty for the embedded base
}

// evalSources resolves what to score: -weights for -eval-only, otherwise the
// archives just built, optionally preceded by the base model.
func (o *options) evalSources(artifacts []built) ([]weightSource, error) {
	var out []weightSource
	if o.evalOnly {
		for _, p := range strings.Split(o.weights, ",") {
			if p = strings.TrimSpace(p); p != "" {
				out = append(out, weightSource{label: filepath.Base(p), path: p})
			}
		}
		if len(out) == 0 {
			return nil, errors.New("-eval-only needs -weights a.cact[,b.cact]")
		}
	} else {
		for _, a := range artifacts {
			out = append(out, weightSource{label: filepath.Base(a.path), path: a.path})
		}
	}
	if !o.noBase {
		base := weightSource{label: "needle3.cact (embedded base)"}
		if o.base != "" {
			if _, err := os.Stat(o.base); err != nil {
				return nil, fmt.Errorf("-base: %w", err)
			}
			base.path = o.base
			base.label = filepath.Base(o.base) + " (base)"
		}
		out = append([]weightSource{base}, out...)
	}
	return out, nil
}

// scoreOne loads one archive, scores the dataset, and releases the model
// before returning: the pure engine holds about a gigabyte dequantized, so two
// must not be resident at once.
func scoreOne(src weightSource, ds finetune.Dataset, o *options) (*finetune.EvalReport, error) {
	weights := model.Needle3
	if src.path != "" {
		data, err := os.ReadFile(src.path)
		if err != nil {
			return nil, fmt.Errorf("read %s: %w", src.path, err)
		}
		weights = data
	}
	agent, err := pure.New(needle.Options{
		Weights: weights,
		Tools:   finetune.NeedleTools(ds.Tools),
		System:  o.system,
	})
	if err != nil {
		return nil, fmt.Errorf("load %s: %w", src.label, err)
	}
	rep, err := finetune.EvalEngine(agent, ds, finetune.EvalOptions{
		MaxExamples: o.maxQueries,
		System:      o.system,
	})
	if cerr := agent.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		return nil, fmt.Errorf("score %s: %w", src.label, err)
	}
	rep.Label = src.label
	return rep, nil
}

// trainOptions maps the flags onto the trainer's knobs.
func trainOptions(o *options) finetune.TrainOptions {
	return finetune.TrainOptions{
		Epochs:        o.epochs,
		BatchSize:     o.batch,
		LoraRank:      o.rank,
		LoraAlpha:     o.alpha,
		MaxLen:        o.maxLen,
		ValSplit:      o.valSplit,
		Seed:          o.seed,
		LR:            o.lr,
		CheckpointDir: o.checkpointDir,
	}
}

// parseDepths reads -layers. An empty value yields a single full-depth build,
// reported as 0 so the caller omits --layers.
func parseDepths(s string) ([]int, error) {
	s = strings.TrimSpace(s)
	if s == "" {
		return []int{0}, nil
	}
	var out []int
	seen := map[int]bool{}
	for _, part := range strings.Split(s, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		n, err := strconv.Atoi(part)
		if err != nil {
			return nil, fmt.Errorf("-layers: %q is not a number", part)
		}
		if n < 2 || n > 20 {
			return nil, fmt.Errorf("-layers: %d is outside the ladder (2..20)", n)
		}
		if seen[n] {
			continue
		}
		seen[n] = true
		out = append(out, n)
	}
	if len(out) == 0 {
		return nil, errors.New("-layers: no depths given")
	}
	sort.Ints(out)
	return out, nil
}

// artifactPath names the archive for a depth: tuned-8.cact for a sliced build,
// the plain -out name for a full-depth one.
func artifactPath(out string, depth int) string {
	if depth == 0 {
		return out
	}
	ext := filepath.Ext(out)
	return strings.TrimSuffix(out, ext) + "-" + strconv.Itoa(depth) + ext
}

// genName names the generated file and its variable for a depth.
func genName(gen, varName string, depth int) (path, variable string) {
	if depth == 0 {
		return gen, varName
	}
	ext := filepath.Ext(gen)
	return strings.TrimSuffix(gen, ext) + "-" + strconv.Itoa(depth) + ext,
		varName + strconv.Itoa(depth) + "L"
}

// genPackage infers a package name from the generated file's directory when
// -pkg was not given.
func genPackage(pkg, genPath string) string {
	if pkg != "" {
		return pkg
	}
	dir := filepath.Base(filepath.Dir(genPath))
	if dir == "." || dir == string(filepath.Separator) || dir == "" {
		return "main"
	}
	return sanitizeIdent(dir)
}

// sanitizeIdent keeps a directory name usable as a package name.
func sanitizeIdent(s string) string {
	var b strings.Builder
	for i, r := range s {
		switch {
		case r >= 'a' && r <= 'z', r >= 'A' && r <= 'Z':
			b.WriteRune(r)
		case r >= '0' && r <= '9' && i > 0:
			b.WriteRune(r)
		default:
			b.WriteByte('_')
		}
	}
	if b.Len() == 0 {
		return "model"
	}
	return b.String()
}

func baseLabel(base string) string {
	if base == "" {
		return "needle3.cact (embedded)"
	}
	return filepath.Base(base)
}

func firstNonEmpty(values ...string) string {
	for _, v := range values {
		if v != "" {
			return v
		}
	}
	return ""
}

func writeJSONL(path string, ds finetune.Dataset) error {
	f, err := os.Create(path)
	if err != nil {
		return fmt.Errorf("create %s: %w", path, err)
	}
	if err := ds.WriteJSONL(f); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}

// readTools reads a toolset JSON file — the shape the engines consume — into
// training tools.
func readTools(path string) ([]finetune.Tool, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var raw []struct {
		Name        string         `json:"name"`
		Description string         `json:"description"`
		Parameters  map[string]any `json:"parameters"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	out := make([]finetune.Tool, 0, len(raw))
	for _, r := range raw {
		out = append(out, finetune.Tool{Name: r.Name, Description: r.Description, Parameters: r.Parameters})
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("%s: no tools in the file", path)
	}
	return out, nil
}

func numbersList(xs []int) string {
	if len(xs) == 0 {
		return "none"
	}
	out := make([]string, 0, len(xs))
	for _, x := range xs {
		out = append(out, strconv.Itoa(x))
	}
	return strings.Join(out, ",")
}
