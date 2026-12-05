package finetune

// Scoring a dataset against a live engine. This is the half that answers the
// only question that matters about a specialized variant: did the fine-tune
// actually make tool calling more accurate, on the prompts it was meant for
// and on the refusals it must keep making?
//
// Eval is engine-agnostic — it takes the backend's constructor as a
// needle.EngineFactory, so the same dataset scores the pure and the cgo
// engine, and base against tuned:
//
//	score := func(weights []byte, label string) {
//		eng, _ := pure.New(needle.Options{Weights: weights, Tools: needleTools})
//		defer eng.Close()
//		rep, _ := finetune.EvalEngine(eng, ds, finetune.EvalOptions{})
//		fmt.Println(label, rep.Summary())
//	}

import (
	"encoding/json"
	"fmt"
	"sort"
	"strconv"
	"strings"

	needle "github.com/lixquid/go-needle3"
)

// EvalOptions configures a run.
type EvalOptions struct {
	// MaxExamples caps how many examples are scored, for a quick pass over a
	// large set. Zero means all.
	MaxExamples int
	// System overrides the environment facts for every example, so a dataset
	// can be scored with the facts the deployment will really supply.
	System string
	// Failures caps the failure lines included in a report's text output.
	// Zero means DefaultFailuresShown.
	Failures int
	// NoSuppressCounts treats a call the engine withheld for low confidence as
	// a wrong answer rather than a refusal. Off by default: a withheld call
	// leaves FunctionCalls empty, which is what a caller acts on.
	NoSuppressCounts bool
}

// DefaultFailuresShown is the number of failure lines Report prints by default.
const DefaultFailuresShown = 12

// EvalRow is one example's outcome.
type EvalRow struct {
	// Line is the example's 1-based position in the dataset.
	Line    int
	Example Example
	// Got is what the model emitted (Response.FunctionCalls).
	Got []Call
	// Suppressed holds a call the engine withheld for low confidence, when it
	// withheld one.
	Suppressed []Call
	// Confidence and HasConfidence come from the response. A locally built
	// fine-tune carries no calibrated head, so cgo reports HasConfidence
	// false there while the pure engine still estimates it.
	Confidence    float64
	HasConfidence bool
	// Reasoning is the model's derivation line, kept for failure reports.
	Reasoning string
	// Exact means the whole ordered outcome matched; ToolsMatch means the
	// tool names matched whatever the arguments did; ArgF1 scores the
	// individual name/key/value triples.
	Exact       bool
	ToolsMatch  bool
	ArgF1       float64
	FirstCallMS float64
	Err         error
}

// Refused reports whether the turn produced no call at all.
func (r EvalRow) Refused() bool { return len(r.Got) == 0 }

// EvalReport is a scored run.
type EvalReport struct {
	// Label names the weights under test, e.g. "base" or "tuned 8L". Set by
	// the caller through EvalOptions or after the call; Eval leaves it empty.
	Label   string
	Rows    []EvalRow
	Skipped int
}

// Stats aggregates a subset of rows.
type Stats struct {
	Total       int
	Exact       int
	ToolsMatch  int
	ArgF1       float64 // mean over the subset
	Refusals    int     // rows that emitted no call
	Errors      int
	MeanConf    float64
	confSamples int
}

// All returns the aggregate over every row.
func (r *EvalReport) All() Stats { return statsOf(r.Rows) }

// Positives returns the aggregate over examples that expect at least one call.
func (r *EvalReport) Positives() Stats { return statsOf(r.selectRows(false)) }

// Negatives returns the aggregate over examples that expect no call — the
// refusal rate, which is what a dataset short on negatives quietly degrades.
func (r *EvalReport) Negatives() Stats { return statsOf(r.selectRows(true)) }

func (r *EvalReport) selectRows(neg bool) []EvalRow {
	var out []EvalRow
	for _, row := range r.Rows {
		if row.Example.Negative() == neg {
			out = append(out, row)
		}
	}
	return out
}

func statsOf(rows []EvalRow) Stats {
	var s Stats
	var f1, conf float64
	nconf := 0
	for i := range rows {
		row := &rows[i]
		s.Total++
		if row.Exact {
			s.Exact++
		}
		if row.ToolsMatch {
			s.ToolsMatch++
		}
		if row.Refused() {
			s.Refusals++
		}
		if row.Err != nil {
			s.Errors++
		}
		f1 += row.ArgF1
		if row.HasConfidence {
			conf += row.Confidence
			nconf++
		}
	}
	if s.Total > 0 {
		s.ArgF1 = f1 / float64(s.Total)
	}
	if nconf > 0 {
		s.MeanConf = conf / float64(nconf)
		s.confSamples = nconf
	}
	return s
}

// Accuracy is the exact-match rate.
func (s Stats) Accuracy() float64 {
	if s.Total == 0 {
		return 0
	}
	return float64(s.Exact) / float64(s.Total)
}

func (s Stats) String() string {
	var b strings.Builder
	fmt.Fprintf(&b, "%d/%d exact (%.1f%%), tools %.1f%%, args F1 %.3f",
		s.Exact, s.Total, s.Accuracy()*100, pct(s.ToolsMatch, s.Total), s.ArgF1)
	if s.Errors > 0 {
		fmt.Fprintf(&b, ", %d error(s)", s.Errors)
	}
	if s.confSamples > 0 {
		fmt.Fprintf(&b, ", mean confidence %.3f", s.MeanConf)
	}
	return b.String()
}

func pct(n, total int) float64 {
	if total == 0 {
		return 0
	}
	return float64(n) / float64(total) * 100
}

// Summary renders the headline plus the positive/negative breakdown.
func (r *EvalReport) Summary() string {
	var b strings.Builder
	if r.Label != "" {
		fmt.Fprintf(&b, "%s: ", r.Label)
	}
	b.WriteString(r.All().String())
	b.WriteString("\n")
	if pos := r.Positives(); pos.Total > 0 {
		fmt.Fprintf(&b, "  positives: %d/%d exact (%.1f%%), args F1 %.3f\n",
			pos.Exact, pos.Total, pos.Accuracy()*100, pos.ArgF1)
	}
	if neg := r.Negatives(); neg.Total > 0 {
		fmt.Fprintf(&b, "  negatives: %d/%d correctly made no call (%.1f%%)\n",
			neg.Refusals, neg.Total, pct(neg.Refusals, neg.Total))
	}
	if r.Skipped > 0 {
		fmt.Fprintf(&b, "  skipped %d example(s)\n", r.Skipped)
	}
	return b.String()
}

// Failures renders the rows that missed. A limit of zero (or less) means
// DefaultFailuresShown.
func (r *EvalReport) Failures(limit int) string {
	if limit <= 0 {
		limit = DefaultFailuresShown
	}
	var shown, hidden int
	var b strings.Builder
	for i := range r.Rows {
		row := &r.Rows[i]
		if row.Exact {
			continue
		}
		if shown >= limit {
			hidden++
			continue
		}
		shown++
		fmt.Fprintf(&b, "  #%-3d %s\n", row.Line, truncateRunes(row.Example.Query, 56))
		fmt.Fprintf(&b, "       want %s\n", callsText(row.Example.Answers))
		if row.Err != nil {
			fmt.Fprintf(&b, "       err  %s\n", row.Err)
			continue
		}
		fmt.Fprintf(&b, "       got  %s", callsText(row.Got))
		if row.HasConfidence {
			fmt.Fprintf(&b, "  (conf %.3f)", row.Confidence)
		}
		b.WriteString("\n")
		if len(row.Suppressed) > 0 {
			fmt.Fprintf(&b, "       held %s\n", callsText(row.Suppressed))
		}
		if row.Reasoning != "" {
			fmt.Fprintf(&b, "       said %s\n", truncateRunes(row.Reasoning, 72))
		}
	}
	if hidden > 0 {
		fmt.Fprintf(&b, "  … %d more\n", hidden)
	}
	return b.String()
}

// Flips lists the lines where this run and another disagree, which is how a
// tuned model's collateral damage is found: gains are expected, regressions
// are the ones to argue about.
func (r *EvalReport) Flips(other *EvalReport) (gained, lost []int) {
	byLine := map[int]bool{}
	for _, row := range other.Rows {
		byLine[row.Line] = row.Exact
	}
	for _, row := range r.Rows {
		before, ok := byLine[row.Line]
		if !ok {
			continue
		}
		switch {
		case row.Exact && !before:
			gained = append(gained, row.Line)
		case !row.Exact && before:
			lost = append(lost, row.Line)
		}
	}
	return gained, lost
}

// EvalEngine scores a dataset against an agent that is already bound to a
// toolset, which is the common case: one catalogue, one agent, base and tuned
// each scored in turn. It resets between examples, so every prompt is
// answered cold. When a dataset mixes toolsets, use Eval and let it build one
// agent per catalogue.
func EvalEngine(eng needle.Engine, d Dataset, o EvalOptions) (*EvalReport, error) {
	return evalRun(eng, nil, d, o)
}

// Eval scores a dataset with an engine built per toolset, which is what the
// engines require (one toolset per agent) when a dataset mixes catalogues.
// The factory is given Options carrying the Tools and System for the group and
// must supply Weights itself:
//
//	factory := func(o needle.Options) (needle.Engine, error) {
//		o.Weights = tuned
//		return pure.New(o)
//	}
func Eval(factory needle.EngineFactory, d Dataset, o EvalOptions) (*EvalReport, error) {
	if factory == nil {
		return nil, fmt.Errorf("finetune: Eval needs an engine factory")
	}
	return evalRun(nil, factory, d, o)
}

func evalRun(eng needle.Engine, factory needle.EngineFactory, d Dataset, o EvalOptions) (*EvalReport, error) {
	rep := &EvalReport{}
	limit := len(d.Examples)
	if o.MaxExamples > 0 && o.MaxExamples < limit {
		limit = o.MaxExamples
		rep.Skipped = len(d.Examples) - limit
	}

	// Group by (toolset, system) so one agent serves every example that shares
	// both, and only one agent is live at a time (the cgo engine holds the
	// model process-globally).
	type group struct {
		tools  []needle.Tool
		system string
		rows   []int
	}
	var groups []*group
	index := map[string]*group{}
	for i := 0; i < limit; i++ {
		e := d.Examples[i]
		tools := NeedleTools(d.ToolsFor(e))
		sys := e.System
		if o.System != "" {
			sys = o.System
		}
		key := toolsKey(tools) + "\x00" + sys
		g, ok := index[key]
		if !ok {
			g = &group{tools: tools, system: sys}
			index[key] = g
			groups = append(groups, g)
		}
		g.rows = append(g.rows, i)
	}

	for _, g := range groups {
		agent := eng
		ownsAgent := false
		if agent == nil {
			a, err := factory(needle.Options{Tools: g.tools, System: g.system})
			if err != nil {
				return nil, fmt.Errorf("finetune: build engine: %w", err)
			}
			agent, ownsAgent = a, true
		}
		for _, i := range g.rows {
			e := d.Examples[i]
			if err := agent.Reset(); err != nil {
				if ownsAgent {
					agent.Close() //nolint:errcheck // best effort on the way out
				}
				return nil, fmt.Errorf("finetune: reset before example %d: %w", i+1, err)
			}
			row := EvalRow{Line: i + 1, Example: e}
			resp, err := agent.Complete(e.Query)
			if err != nil {
				row.Err = err
			} else {
				row.Got = resp.FunctionCalls
				row.Suppressed = resp.SuppressedCalls
				row.Confidence = resp.Confidence
				row.HasConfidence = resp.HasConfidence
				row.Reasoning = resp.Reasoning
			}
			score(&row, o)
			rep.Rows = append(rep.Rows, row)
		}
		// Close a group's agent before the next is built: the C engine holds
		// one live model per process, so groups cannot overlap.
		if ownsAgent {
			if err := agent.Close(); err != nil {
				return nil, fmt.Errorf("finetune: close engine: %w", err)
			}
		}
	}
	return rep, nil
}

// score fills Exact / ToolsMatch / ArgF1 for a row.
func score(row *EvalRow, o EvalOptions) {
	if row.Err != nil {
		return
	}
	want, got := row.Example.Answers, row.Got
	if o.NoSuppressCounts && len(got) == 0 && len(row.Suppressed) > 0 {
		got = row.Suppressed
	}
	row.Exact = exactCalls(want, got)
	row.ToolsMatch = sameNames(want, got)
	row.ArgF1 = callF1(want, got)
}

// exactCalls compares two outcomes as ordered lists of tool plus arguments.
// Upstream scores DroidCall the same way: exact calls, in order.
func exactCalls(want, got []Call) bool {
	if len(want) != len(got) {
		return false
	}
	for i := range want {
		if want[i].Name != got[i].Name || !argsEqual(want[i].Arguments, got[i].Arguments) {
			return false
		}
	}
	return true
}

func sameNames(want, got []Call) bool {
	return strings.Join(namesOf(want), ",") == strings.Join(namesOf(got), ",")
}

func namesOf(cs []Call) []string {
	out := make([]string, 0, len(cs))
	for _, c := range cs {
		out = append(out, c.Name)
	}
	sort.Strings(out)
	return out
}

// argsEqual compares two argument maps, normalizing numbers through their
// JSON form so an expectation written as the Go int 10 matches a model's 10.
func argsEqual(a, b map[string]any) bool {
	if len(a) != len(b) {
		return false
	}
	for k, av := range a {
		bv, ok := b[k]
		if !ok || canonValue(av) != canonValue(bv) {
			return false
		}
	}
	return true
}

// canonValue renders a value as the JSON text the model would emit.
func canonValue(v any) string {
	switch x := v.(type) {
	case nil:
		return "null"
	case string:
		// Quoted so a model's "10" is not mistaken for the number 10.
		return strconv.Quote(x)
	case bool:
		if x {
			return "true"
		}
		return "false"
	default:
		if isNumber(v) {
			return numberText(v)
		}
		b, err := json.Marshal(v)
		if err != nil {
			return fmt.Sprintf("%v", v)
		}
		return string(b)
	}
}

func isNumber(v any) bool {
	switch v.(type) {
	case int, int8, int16, int32, int64, uint, uint8, uint16, uint32, uint64,
		float32, float64, json.Number:
		return true
	}
	return false
}

// callF1 scores the name/key/value triples of two outcomes. Splitting the
// call into triples is what separates "picked the wrong tool" from "filled
// the right tool badly", the distinction that decides whether a dataset needs
// more prompts or more variety.
func callF1(want, got []Call) float64 {
	w := triples(want)
	g := triples(got)
	if len(w) == 0 && len(g) == 0 {
		return 1
	}
	if len(w) == 0 || len(g) == 0 {
		return 0
	}
	var hits int
	used := map[string]bool{}
	for _, t := range g {
		if used[t] {
			continue
		}
		for _, wt := range w {
			if wt == t && !used[t] {
				hits++
				used[t] = true
				break
			}
		}
	}
	if hits == 0 {
		return 0
	}
	precision := float64(hits) / float64(len(g))
	recall := float64(hits) / float64(len(w))
	return 2 * precision * recall / (precision + recall)
}

// triples flattens an outcome into "tool.key=value" tokens, including a bare
// "tool" token so a right tool with wrong arguments still earns partial credit.
func triples(cs []Call) []string {
	var out []string
	for _, c := range cs {
		out = append(out, c.Name)
		for _, k := range sortedKeys(c.Arguments) {
			out = append(out, c.Name+"."+k+"="+canonValue(c.Arguments[k]))
		}
	}
	return out
}

// callsText renders an outcome for a report line.
func callsText(cs []Call) string {
	if len(cs) == 0 {
		return "(no call)"
	}
	parts := make([]string, 0, len(cs))
	for _, c := range cs {
		if len(c.Arguments) == 0 {
			parts = append(parts, c.Name+"{}")
			continue
		}
		var b strings.Builder
		b.WriteString(c.Name)
		b.WriteByte('{')
		for i, k := range sortedKeys(c.Arguments) {
			if i > 0 {
				b.WriteString(", ")
			}
			fmt.Fprintf(&b, "%s=%s", k, canonValue(c.Arguments[k]))
		}
		b.WriteByte('}')
		parts = append(parts, b.String())
	}
	return strings.Join(parts, " ")
}

func truncateRunes(s string, n int) string {
	r := []rune(s)
	if len(r) <= n {
		return s
	}
	return string(r[:n-1]) + "…"
}

// toolsKey renders a toolset for grouping. It reuses the engine's own
// rendering, so two toolsets group together exactly when the prompt would
// render them the same.
func toolsKey(tools []needle.Tool) string {
	b, err := needle.Options{Tools: tools}.ToolsJSON()
	if err != nil {
		return fmt.Sprint(tools)
	}
	return string(b)
}
