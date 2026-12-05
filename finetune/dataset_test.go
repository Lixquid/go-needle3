package finetune

import (
	"encoding/json"
	"strings"
	"testing"
)

func testTools() []Tool {
	return []Tool{
		{
			Name:        "set_lights",
			Description: "Turn a room's lights on or off.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"room":       map[string]any{"type": "string"},
					"on":         map[string]any{"type": "boolean"},
					"brightness": map[string]any{"type": "integer"},
					"scene":      map[string]any{"type": "string"},
				},
				"required": []string{"room"},
			},
		},
		{
			Name:        "get_weather",
			Description: "Current weather in a city.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"city":  map[string]any{"type": "string"},
					"units": map[string]any{"type": "string", "enum": []string{"celsius", "fahrenheit"}},
				},
				"required": []any{"city"},
			},
		},
	}
}

func sampleDataset() Dataset {
	d := Dataset{Tools: testTools()}
	d.Pos("dim the kitchen to 10", "'kitchen' -> room; 'to 10' -> brightness",
		CallOf("set_lights", "room", "kitchen", "brightness", 10))
	d.Pos("what is the weather in Lagos", "'Lagos' -> city",
		CallOf("get_weather", "city", "Lagos"))
	d.Neg("what a lovely day", "")
	return d
}

func TestJSONLRoundTrip(t *testing.T) {
	d := sampleDataset()
	data, err := d.JSONL()
	if err != nil {
		t.Fatalf("JSONL: %v", err)
	}
	lines := strings.Split(strings.TrimRight(string(data), "\n"), "\n")
	if len(lines) != 3 {
		t.Fatalf("JSONL produced %d lines, want 3:\n%s", len(lines), data)
	}
	// A negative must serialize as an empty array, not null: the trainer reads
	// "answers": [] as the off-topic refusal.
	if !strings.Contains(lines[2], `"answers":[]`) {
		t.Errorf("negative line = %s, want \"answers\":[]", lines[2])
	}
	// Every line must carry the catalogue, so a single line still trains.
	for i, l := range lines {
		if !strings.Contains(l, `"tools":[{`) {
			t.Errorf("line %d has no tools: %s", i+1, l)
		}
	}

	back, err := Parse(data)
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	if len(back.Examples) != 3 {
		t.Fatalf("parsed %d examples, want 3", len(back.Examples))
	}
	if len(back.Tools) != 2 {
		t.Fatalf("parsed %d tools, want 2 hoisted from the lines", len(back.Tools))
	}
	if back.Tools[0].Name != "set_lights" || back.Tools[1].Description == "" {
		t.Errorf("hoisted tools = %+v", back.Tools)
	}
	if back.Positives() != 2 || back.Negatives() != 1 {
		t.Errorf("Positives/Negatives = %d/%d, want 2/1", back.Positives(), back.Negatives())
	}
	if !back.Examples[2].Negative() {
		t.Errorf("third example lost its empty outcome")
	}
	if back.Examples[0].Answers[0].Arguments["brightness"] != float64(10) {
		t.Errorf("brightness = %#v, want float64(10) from JSON", back.Examples[0].Answers[0].Arguments["brightness"])
	}
	if back.Examples[0].Reasoning == "" {
		t.Errorf("reasoning line lost in the round trip")
	}
}

func TestParseWrapperAndArrayForms(t *testing.T) {
	wrapper := `{
  "tools": [{"name": "ping", "parameters": {"type": "object"}}],
  "examples": [
    {"query": "ping", "answers": [{"name": "ping"}]},
    {"query": "hello there", "answers": []}
  ]
}`
	d, err := Parse([]byte(wrapper))
	if err != nil {
		t.Fatalf("Parse wrapper: %v", err)
	}
	if len(d.Tools) != 1 || d.Tools[0].Name != "ping" {
		t.Fatalf("wrapper tools = %+v", d.Tools)
	}
	if !d.Examples[1].Negative() {
		t.Errorf("explicit empty answers did not read as a negative")
	}
	if d.Examples[0].Answers[0].Name != "ping" {
		t.Errorf("answers = %+v", d.Examples[0].Answers)
	}

	arr, err := Parse([]byte(`[{"query":"a","answers":[]},{"query":"b"}]`))
	if err != nil {
		t.Fatalf("Parse array: %v", err)
	}
	if len(arr.Examples) != 2 {
		t.Fatalf("array form parsed %d examples", len(arr.Examples))
	}
	// An example with no answers key at all is a negative too.
	if !arr.Examples[1].Negative() {
		t.Errorf("missing answers key should read as a negative")
	}
}

func TestParseReportsLineNumbers(t *testing.T) {
	bad := "{\"query\": \"a\", \"answers\": []}\n{\"query\": \"b\", \"answers\": [}]}\n"
	_, err := Parse([]byte(bad))
	if err == nil || !strings.Contains(err.Error(), "line 2") {
		t.Fatalf("Parse error = %v, want it to name line 2", err)
	}
}

func TestParseSingleLineJSONLIsNotAWrapper(t *testing.T) {
	// A one-line JSONL dataset starts with '{' and must not be mistaken for
	// the {"tools":…,"examples":…} wrapper.
	one := "{\"query\": \"dim the kitchen\", \"tools\": [{\"name\":\"set_lights\",\"parameters\":{}}], \"answers\": []}\n"
	d, err := Parse([]byte(one))
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	if len(d.Examples) != 1 || d.Examples[0].Query != "dim the kitchen" {
		t.Fatalf("parsed %+v", d.Examples)
	}
}

func TestSplitIsDeterministicAndStratified(t *testing.T) {
	d := sampleDataset()
	for i := 0; i < 12; i++ {
		d.Pos("turn the kitchen lights on", "", CallOf("set_lights", "room", "kitchen", "on", true))
		d.Neg("nice work", "")
	}
	train, held := d.Split(7, 0.2)
	if train.Len()+held.Len() != d.Len() {
		t.Fatalf("split lost examples: %d + %d != %d", train.Len(), held.Len(), d.Len())
	}
	if held.Negatives() == 0 {
		t.Errorf("holdout has no negatives; refusals would go unmeasured")
	}
	if train.Negatives() == 0 {
		t.Errorf("train set has no negatives")
	}
	train2, held2 := d.Split(7, 0.2)
	if held.Examples[0].Query != held2.Examples[0].Query || train.Len() != train2.Len() {
		t.Errorf("Split is not deterministic for a fixed seed")
	}
	if _, h3 := d.Split(8, 0.2); h3.Examples[0].Query == held.Examples[0].Query && h3.Len() == held.Len() {
		// Possible, but with 13 positives and 13 negatives a different seed
		// should move at least one example.
		same := true
		for i := range h3.Examples {
			if h3.Examples[i].Query != held.Examples[i].Query {
				same = false
				break
			}
		}
		if same {
			t.Logf("warning: seeds 7 and 8 produced the same hold-out")
		}
	}
	// A zero hold-out must leave everything for training.
	if t2, h2 := d.Split(1, 0); h2.Len() != 0 || t2.Len() != d.Len() {
		t.Errorf("Split(frac 0) = train %d, holdout %d", t2.Len(), h2.Len())
	}
}

func TestExampleMarshalKeepsAnswersArray(t *testing.T) {
	b, err := json.Marshal(Example{Query: "hello"})
	if err != nil {
		t.Fatalf("Marshal: %v", err)
	}
	if !strings.Contains(string(b), `"answers":[]`) {
		t.Errorf("marshal = %s, want an empty answers array", b)
	}
	if strings.Contains(string(b), `"tools":null`) {
		t.Errorf("marshal = %s, want tools omitted or empty, not null", b)
	}
}
