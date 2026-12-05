package finetune

import (
	"strings"
	"testing"
)

func TestReviewCases(t *testing.T) {
	cases := []struct {
		name     string
		mutate   func(d *Dataset)
		wantErr  string // substring of a blocking finding, "" for none
		wantNote string
		badNote  string
	}{
		{
			name:     "clean set trains",
			mutate:   func(d *Dataset) {},
			wantNote: "",
		},
		{
			name: "unknown tool",
			mutate: func(d *Dataset) {
				d.Examples[0].Answers[0].Name = "set_sound"
			},
			wantErr: `answer calls "set_sound", which is not in this example's tools`,
		},
		{
			name: "unknown argument",
			mutate: func(d *Dataset) {
				d.Examples[0].Answers[0].Arguments["mode"] = "dial"
			},
			wantErr: `argument "mode" is not a property of set_lights`,
		},
		{
			name: "required argument omitted",
			mutate: func(d *Dataset) {
				delete(d.Examples[0].Answers[0].Arguments, "room")
			},
			wantErr: "set_lights.room is required but the expected outcome omits it",
		},
		{
			name: "wrong type",
			mutate: func(d *Dataset) {
				d.Examples[0].Answers[0].Arguments["brightness"] = "10"
			},
			wantErr: "set_lights.brightness: expected integer, got string",
		},
		{
			name: "value outside enum",
			mutate: func(d *Dataset) {
				d.Examples[1].Answers[0].Arguments["units"] = "kelvin"
			},
			wantErr: "get_weather.units: kelvin is not one of the schema's enum values",
		},
		{
			name: "empty string placeholder",
			mutate: func(d *Dataset) {
				d.Examples[0].Answers[0].Arguments["scene"] = ""
			},
			wantNote: "is an empty string",
		},
		{
			name: "ungrounded value",
			mutate: func(d *Dataset) {
				d.Examples[1].Answers[0].Arguments["city"] = "Abuja"
			},
			wantNote: `get_weather.city "Abuja" is not in the query`,
		},
		{
			name: "enum values are not checked for grounding",
			mutate: func(d *Dataset) {
				d.Examples[1].Answers[0].Arguments["units"] = "celsius"
			},
			badNote: "is not in the query",
		},
		{
			name: "empty query",
			mutate: func(d *Dataset) {
				d.Examples[2].Query = "   "
			},
			wantErr: "empty query",
		},
		{
			name: "no tools at all",
			mutate: func(d *Dataset) {
				d.Tools = nil
			},
			wantErr: "no tools",
		},
		{
			name: "duplicate tool",
			mutate: func(d *Dataset) {
				d.Tools = append(d.Tools, Tool{Name: "set_lights"})
			},
			wantErr: `tool "set_lights" is declared twice`,
		},
		{
			name: "non-object parameter schema",
			mutate: func(d *Dataset) {
				d.Tools[0].Parameters["type"] = "array"
			},
			wantErr: `parameters must be an object schema`,
		},
		{
			name: "no negatives is advisory, not fatal",
			mutate: func(d *Dataset) {
				d.Examples = d.Examples[:2]
			},
			wantNote: "no negative examples",
		},
		{
			name: "missing reasoning is advisory",
			mutate: func(d *Dataset) {
				for i := range d.Examples {
					d.Examples[i].Reasoning = ""
				}
			},
			wantNote: "no reasoning line",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			d := sampleDataset()
			tc.mutate(&d)
			r := d.Review(Checks{})
			if tc.wantErr == "" {
				if errs := r.Errors(); len(errs) > 0 {
					t.Fatalf("Review reported errors for a valid dataset:\n%s", r)
				}
			} else {
				var msgs []string
				for _, i := range r.Errors() {
					msgs = append(msgs, i.String())
				}
				if !anyContains(msgs, tc.wantErr) {
					t.Fatalf("Review errors = %v, want one containing %q", msgs, tc.wantErr)
				}
			}
			if tc.wantNote != "" {
				var msgs []string
				for _, i := range r.Notes() {
					msgs = append(msgs, i.String())
				}
				if !anyContains(msgs, tc.wantNote) {
					t.Fatalf("Review notes = %v, want one containing %q", msgs, tc.wantNote)
				}
			}
			if tc.badNote != "" {
				for _, i := range r.Notes() {
					if strings.Contains(i.Message, tc.badNote) {
						t.Fatalf("Review reported %q, which should not apply: %s", tc.badNote, i)
					}
				}
			}
		})
	}
}

func TestReviewRequiredWithDefaultIsANote(t *testing.T) {
	d := sampleDataset()
	props := d.Tools[0].Parameters["properties"].(map[string]any)
	props["brightness"].(map[string]any)["default"] = float64(50)
	d.Tools[0].Parameters["required"] = []string{"room", "brightness"}
	d.Examples[0].Answers[0].Arguments = map[string]any{"room": "kitchen"}
	r := d.Review(Checks{})
	if len(r.Errors()) != 0 {
		t.Fatalf("a required argument with a default must not block:\n%s", r)
	}
	var found bool
	for _, i := range r.Notes() {
		if strings.Contains(i.Message, "relying on its schema default") {
			found = true
		}
	}
	if !found {
		t.Fatalf("notes = %v, want the schema-default note", r.Notes())
	}
}

func TestReviewFlagsOverlongExamples(t *testing.T) {
	d := sampleDataset()
	// An exact tokenizer hook stands in for the archive's SentencePiece model.
	r := d.Review(Checks{Tokens: func(string) int { return 4096 }})
	var found bool
	for _, i := range r.Notes() {
		if strings.Contains(i.Message, "will be truncated") {
			found = true
		}
	}
	if !found {
		t.Fatalf("notes = %v, want a truncation note", r.Notes())
	}
	r = d.Review(Checks{Tokens: func(string) int { return 8 }})
	for _, i := range r.Notes() {
		if strings.Contains(i.Message, "will be truncated") {
			t.Fatalf("an example well under --max-len was still flagged: %s", i)
		}
	}
}

func TestReviewErrNamesEveryProblem(t *testing.T) {
	d := sampleDataset()
	d.Examples[0].Answers[0].Name = "nope"
	d.Examples[1].Answers[0].Name = "nada"
	err := d.Review(Checks{}).Err()
	if err == nil {
		t.Fatal("Err() = nil, want both unknown tools reported")
	}
	msg := err.Error()
	if !strings.Contains(msg, "2 problem(s)") || !strings.Contains(msg, "nope") || !strings.Contains(msg, "nada") {
		t.Fatalf("Err() = %s, want both findings listed", msg)
	}
}

func TestReviewCleanDatasetHasNoErrors(t *testing.T) {
	d := sampleDataset()
	// Keep the negative share inside the recommended band so only the
	// structural checks are exercised.
	for i := 0; i < 6; i++ {
		d.Pos("turn the kitchen lights on", "'kitchen' -> room; 'on' -> on",
			CallOf("set_lights", "room", "kitchen", "on", true))
	}
	if err := d.Validate(); err != nil {
		t.Fatalf("Validate on a clean set: %v", err)
	}
}

func TestGroundingCheckCanBeTurnedOff(t *testing.T) {
	d := sampleDataset()
	d.Examples[1].Answers[0].Arguments["city"] = "Los Angeles"
	r := d.Review(Checks{})
	var flagged bool
	for _, i := range r.Notes() {
		if strings.Contains(i.Message, "is not in the query") {
			flagged = true
		}
	}
	if !flagged {
		t.Fatalf("notes = %v, want an ungrounded note", r.Notes())
	}
	r = d.Review(Checks{SkipGrounding: true})
	for _, i := range r.Notes() {
		if strings.Contains(i.Message, "is not in the query") {
			t.Fatalf("SkipGrounding left the note on: %s", i)
		}
	}
}

func anyContains(ss []string, sub string) bool {
	for _, s := range ss {
		if strings.Contains(s, sub) {
			return true
		}
	}
	return false
}
