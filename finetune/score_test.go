package finetune

import (
	"errors"
	"strings"
	"testing"

	needle "github.com/lixquid/go-needle3"
)

// fakeEngine answers with canned responses, so the scoring layer is tested
// without loading a model.
type fakeEngine struct {
	answers map[string]*needle.Response
	err     error
	resets  int
	closes  int
	queries []string
}

func (f *fakeEngine) Complete(text string) (*needle.Response, error) {
	f.queries = append(f.queries, text)
	if f.err != nil {
		return nil, f.err
	}
	if r, ok := f.answers[text]; ok {
		return r, nil
	}
	return &needle.Response{Type: "respond", Success: true}, nil
}

func (f *fakeEngine) Run(query string) (*needle.Response, error) { return f.Complete(query) }
func (f *fakeEngine) Reset() error                               { f.resets++; return nil }
func (f *fakeEngine) Embed(string) ([]float32, error)            { return nil, errors.New("unused") }
func (f *fakeEngine) Close() error                               { f.closes++; return nil }

func callResp(calls ...Call) *needle.Response {
	if len(calls) == 0 {
		return &needle.Response{Type: "call", Success: true}
	}
	return &needle.Response{Type: "call", Success: true, FunctionCalls: calls}
}

func TestEvalEngineScoresExactToolsAndRefusals(t *testing.T) {
	d := sampleDataset()
	eng := &fakeEngine{answers: map[string]*needle.Response{
		// right tool, wrong argument value
		"dim the kitchen to 10":        callResp(CallOf("set_lights", "room", "kitchen", "brightness", 5)),
		"what is the weather in Lagos": callResp(Call{Name: "get_weather", Arguments: map[string]any{"city": "Lagos"}}),
		// the negative is answered with a call, which is the failure mode a
		// dataset short on refusals produces
		"what a lovely day": callResp(CallOf("get_weather", "city", "day")),
	}}
	rep, err := EvalEngine(eng, d, EvalOptions{})
	if err != nil {
		t.Fatalf("EvalEngine: %v", err)
	}
	all := rep.All()
	if all.Total != 3 || all.Exact != 1 {
		t.Errorf("All() = %+v, want 3 total / 1 exact", all)
	}
	// Rows 1 and 2 picked the right tool; the negative answered with a call,
	// so only two of three match on names.
	if all.ToolsMatch != 2 {
		t.Errorf("ToolsMatch = %d, want 2", all.ToolsMatch)
	}
	if pos := rep.Positives(); pos.Total != 2 || pos.Exact != 1 || pos.ArgF1 >= 1 {
		t.Errorf("Positives() = %+v, want 2 total / 1 exact / partial args", pos)
	}
	if neg := rep.Negatives(); neg.Total != 1 || neg.Refusals != 0 {
		t.Errorf("Negatives() = %+v, want 1 total and no correct refusal", neg)
	}
	if eng.resets != 3 {
		t.Errorf("engine was reset %d times, want once per example", eng.resets)
	}
	if eng.closes != 0 {
		t.Errorf("EvalEngine closed a caller-owned engine %d times", eng.closes)
	}
	// The first row's failure must be the instructive kind: right tool, wrong
	// value, with the model's answer shown.
	failures := rep.Failures(0)
	if !strings.Contains(failures, "dim the kitchen to 10") || !strings.Contains(failures, "brightness=10") {
		t.Fatalf("Failures() = %s, want the wanted and got outcomes", failures)
	}
	if !strings.Contains(rep.Summary(), "1/3 exact") {
		t.Errorf("Summary() = %s, want the exact-match rate", rep.Summary())
	}
}

func TestEvalEngineCountsSuppressionAsRefusal(t *testing.T) {
	d := sampleDataset()
	eng := &fakeEngine{answers: map[string]*needle.Response{
		"what a lovely day": {Type: "call", Success: true, SuppressedCalls: []Call{CallOf("get_weather", "city", "nowhere")}},
	}}
	rep, err := EvalEngine(eng, d, EvalOptions{})
	if err != nil {
		t.Fatalf("EvalEngine: %v", err)
	}
	if !rep.Rows[2].Exact {
		t.Errorf("a withheld call should count as the refusal the negative expects; row = %+v", rep.Rows[2])
	}
	rep, err = EvalEngine(eng, d, EvalOptions{NoSuppressCounts: true})
	if err != nil {
		t.Fatalf("EvalEngine: %v", err)
	}
	if rep.Rows[2].Exact {
		t.Errorf("NoSuppressCounts should make a withheld call a wrong answer")
	}
}

func TestEvalFactoryClosesItsAgent(t *testing.T) {
	d := sampleDataset()
	eng := &fakeEngine{answers: map[string]*needle.Response{}}
	factory := func(o needle.Options) (needle.Engine, error) {
		if len(o.Tools) == 0 {
			t.Errorf("factory got no tools")
		}
		return eng, nil
	}
	rep, err := Eval(factory, d, EvalOptions{})
	if err != nil {
		t.Fatalf("Eval: %v", err)
	}
	if rep.All().Total != 3 {
		t.Errorf("All().Total = %d, want 3", rep.All().Total)
	}
	if eng.closes != 1 {
		t.Errorf("factory-built agent closed %d times, want 1", eng.closes)
	}
}

func TestEvalGroupsByToolset(t *testing.T) {
	// Two examples with different catalogues must not share one agent, since a
	// backend binds one toolset for the life of the agent.
	d := Dataset{
		Examples: []Example{
			{Query: "a", Tools: []Tool{{Name: "one"}}, Answers: []Call{{Name: "one"}}},
			{Query: "b", Tools: []Tool{{Name: "two"}}, Answers: []Call{{Name: "two"}}},
			{Query: "c", Tools: []Tool{{Name: "one"}}, Answers: []Call{{Name: "one"}}},
		},
	}
	var built [][]needle.Tool
	factory := func(o needle.Options) (needle.Engine, error) {
		built = append(built, o.Tools)
		return &fakeEngine{answers: map[string]*needle.Response{}}, nil
	}
	if _, err := Eval(factory, d, EvalOptions{}); err != nil {
		t.Fatalf("Eval: %v", err)
	}
	if len(built) != 2 {
		t.Fatalf("built %d agents, want one per distinct toolset", len(built))
	}
}

func TestEvalReportsErrorsPerRow(t *testing.T) {
	d := sampleDataset()
	eng := &fakeEngine{err: errors.New("context window full")}
	rep, err := EvalEngine(eng, d, EvalOptions{})
	if err != nil {
		t.Fatalf("EvalEngine: %v", err)
	}
	if rep.All().Errors != 3 {
		t.Errorf("Errors = %d, want 3", rep.All().Errors)
	}
	if rep.Positives().Accuracy() != 0 {
		t.Errorf("accuracy with errors = %v, want 0", rep.Positives().Accuracy())
	}
	if !strings.Contains(rep.Failures(0), "context window full") {
		t.Errorf("Failures() = %s, want the error shown", rep.Failures(0))
	}
}

func TestEvalMaxExamplesCapsTheRun(t *testing.T) {
	d := sampleDataset()
	rep, err := EvalEngine(&fakeEngine{}, d, EvalOptions{MaxExamples: 2})
	if err != nil {
		t.Fatalf("EvalEngine: %v", err)
	}
	if rep.All().Total != 2 || rep.Skipped != 1 {
		t.Errorf("Total=%d Skipped=%d, want 2 and 1", rep.All().Total, rep.Skipped)
	}
}

func TestCallComparisonDetails(t *testing.T) {
	if !argsEqual(map[string]any{"n": 10}, map[string]any{"n": float64(10)}) {
		t.Errorf("an int expectation must match a model's JSON number")
	}
	if argsEqual(map[string]any{"n": "10"}, map[string]any{"n": float64(10)}) {
		t.Errorf(`a string "10" is not the number 10`)
	}
	if exactCalls([]Call{{Name: "a"}, {Name: "b"}}, []Call{{Name: "b"}, {Name: "a"}}) {
		t.Errorf("call order is part of the match, as upstream scores it")
	}
	if !sameNames([]Call{{Name: "a"}, {Name: "b"}}, []Call{{Name: "b"}, {Name: "a"}}) {
		t.Errorf("sameNames should ignore order")
	}
	// Right tool, half the arguments: partial credit, not zero.
	f1 := callF1([]Call{CallOf("set_lights", "room", "kitchen", "brightness", 10)},
		[]Call{CallOf("set_lights", "room", "kitchen")})
	if f1 <= 0 || f1 >= 1 {
		t.Errorf("callF1 = %v, want partial credit between 0 and 1", f1)
	}
	if callF1(nil, nil) != 1 {
		t.Errorf("two refusals should score a perfect match")
	}
	if callF1([]Call{{Name: "a"}}, nil) != 0 {
		t.Errorf("a call against a refusal should score 0")
	}
}

func TestFlipsFindRegressions(t *testing.T) {
	before := &EvalReport{Rows: []EvalRow{
		{Line: 1, Example: Example{Query: "a"}, Exact: true},
		{Line: 2, Example: Example{Query: "b"}, Exact: false},
		{Line: 3, Example: Example{Query: "c"}, Exact: true},
	}}
	after := &EvalReport{Rows: []EvalRow{
		{Line: 1, Example: Example{Query: "a"}, Exact: true},
		{Line: 2, Example: Example{Query: "b"}, Exact: true},
		{Line: 3, Example: Example{Query: "c"}, Exact: false},
	}}
	gained, lost := after.Flips(before)
	if len(gained) != 1 || gained[0] != 2 {
		t.Errorf("gained = %v, want [2]", gained)
	}
	if len(lost) != 1 || lost[0] != 3 {
		t.Errorf("lost = %v, want [3]", lost)
	}
}

func TestCallsTextReadable(t *testing.T) {
	if got := callsText(nil); got != "(no call)" {
		t.Errorf("callsText(nil) = %q", got)
	}
	got := callsText([]Call{CallOf("set_lights", "room", "kitchen", "on", true)})
	if got != `set_lights{on=true, room="kitchen"}` {
		t.Errorf("callsText = %q, want sorted readable arguments", got)
	}
}
