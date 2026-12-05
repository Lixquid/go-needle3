package finetune

// Dataset review: the checks that catch the mistakes a hand-written set of
// prompts makes, before an hour of training is spent to find them.
//
// Upstream's trainer is permissive — it drops a line whose answers do not
// match its tools' schemas with a one-line count, and silently truncates a line
// longer than --max-len — so a typo in a tool name can train nothing at all
// and still report a loss. Review says which example, and why.

import (
	"encoding/json"
	"fmt"
	"math"
	"reflect"
	"sort"
	"strconv"
	"strings"
)

// DefaultMaxTokens is the trainer's default --max-len: a rendered example
// longer than this is truncated silently.
const DefaultMaxTokens = 1024

// RecommendedNegativeShare is the share of refusals upstream's generator aims
// for (about one example in eight).
const RecommendedNegativeShare = 0.125

// Severity says whether an Issue blocks training or merely advises.
type Severity int

const (
	// Note is advisory: the trainer accepts the example, and the tuning may
	// still be worth doing.
	Note Severity = iota
	// Error means the trainer would skip the example, or the grammar could
	// never produce the expectation.
	Error
)

func (s Severity) String() string {
	if s == Error {
		return "error"
	}
	return "note"
}

// Issue is one finding, tied to the example's 1-based position in the dataset.
type Issue struct {
	Line     int
	Severity Severity
	Message  string
}

func (i Issue) String() string {
	if i.Line > 0 {
		return fmt.Sprintf("example %d: %s: %s", i.Line, i.Severity, i.Message)
	}
	return "dataset: " + i.Severity.String() + ": " + i.Message
}

// Review is the outcome of checking a dataset.
type Review struct {
	Issues []Issue
}

// Errors returns the blocking findings.
func (r *Review) Errors() []Issue { return r.filter(Error) }

// Notes returns the advisory findings.
func (r *Review) Notes() []Issue { return r.filter(Note) }

func (r *Review) filter(s Severity) []Issue {
	var out []Issue
	for _, i := range r.Issues {
		if i.Severity == s {
			out = append(out, i)
		}
	}
	return out
}

// Err returns the blocking findings as one error, or nil when the dataset is
// trainable.
func (r *Review) Err() error {
	errs := r.Errors()
	if len(errs) == 0 {
		return nil
	}
	var b strings.Builder
	fmt.Fprintf(&b, "finetune: %d problem(s) in the dataset", len(errs))
	for _, i := range errs {
		b.WriteString("\n  ")
		b.WriteString(i.String())
	}
	return fmt.Errorf("%s", b.String())
}

// String renders every finding, one per line, notes first where they share a
// line with errors.
func (r *Review) String() string {
	var b strings.Builder
	for _, i := range r.Issues {
		b.WriteString(i.String())
		b.WriteString("\n")
	}
	return b.String()
}

// Checks configures Review. The zero value uses the trainer's defaults.
type Checks struct {
	// MaxTokens is the trainer's --max-len. Zero means DefaultMaxTokens.
	MaxTokens int
	// Tokens counts the tokens of rendered text. Nil uses the built-in
	// estimate (one token per four characters, biased high for JSON), which
	// is good enough to spot a catalogue that will not fit; pass the engine's
	// real tokenizer for an exact answer.
	Tokens func(text string) int
	// NegativeShare is the refusal share to aim for. Zero means
	// RecommendedNegativeShare.
	NegativeShare float64
	// SkipGrounding turns off the "argument value appears in the query"
	// advisory, for datasets whose arguments are transformed rather than
	// quoted (an abbreviation, a canonical id, a locale format).
	SkipGrounding bool
}

func (c Checks) maxTokens() int {
	if c.MaxTokens <= 0 {
		return DefaultMaxTokens
	}
	return c.MaxTokens
}

func (c Checks) tokens(text string) int {
	if c.Tokens != nil {
		return c.Tokens(text)
	}
	// Deliberately crude: the archive's SentencePiece model is inside the
	// .cact and the pure engine keeps it unexported, so a dataset review must
	// not need a model load to say whether a line is far too long.
	return (len(text) + 3) / 4
}

func (c Checks) negativeShare() float64 {
	if c.NegativeShare <= 0 {
		return RecommendedNegativeShare
	}
	return c.NegativeShare
}

// Validate reviews the dataset with the default checks and returns the
// blocking findings.
func (d Dataset) Validate() error { return d.Review(Checks{}).Err() }

// Review checks the dataset against its tool schemas and returns every
// finding.
func (d Dataset) Review(c Checks) *Review {
	r := &Review{}
	add := func(line int, s Severity, format string, args ...any) {
		r.Issues = append(r.Issues, Issue{Line: line, Severity: s, Message: fmt.Sprintf(format, args...)})
	}
	if len(d.Examples) == 0 {
		add(0, Error, "no examples")
		return r
	}

	// Per-tool diagnostics first: a bad schema makes every answer check moot.
	seen := map[string]int{}
	for _, t := range d.Tools {
		if prev, dup := seen[t.Name]; dup {
			add(0, Error, "tool %q is declared twice (first at position %d)", t.Name, prev)
			continue
		}
		seen[t.Name] = len(seen) + 1
		if t.Name == "" {
			add(0, Error, "a tool has an empty name")
		}
		if _, _, err := toolSchema(t); err != nil {
			add(0, Error, "tool %q: %s", t.Name, err)
		}
	}

	seenQuery := map[string]int{}
	noReasoning, tooLong := 0, 0
	for i, e := range d.Examples {
		line := i + 1
		if strings.TrimSpace(e.Query) == "" {
			add(line, Error, "empty query")
		}
		tools := d.ToolsFor(e)
		if len(tools) == 0 {
			add(line, Error, "no tools: give Dataset.Tools or the example its own")
		}
		byName := map[string]Tool{}
		for _, t := range tools {
			byName[t.Name] = t
		}
		for _, a := range e.Answers {
			t, ok := byName[a.Name]
			if !ok {
				if len(tools) > 0 {
					add(line, Error, "answer calls %q, which is not in this example's tools (%s)", a.Name, toolNameList(tools))
				} else {
					add(line, Error, "answer calls %q but the example has no tools", a.Name)
				}
				continue
			}
			checkArguments(add, line, c, e.Query, t, a)
		}
		if e.Negative() && strings.TrimSpace(e.Reasoning) == "" {
			// Fine: a refusal needs no derivation.
		} else if strings.TrimSpace(e.Reasoning) == "" {
			noReasoning++
		}
		if est := d.estimate(e, c); est > c.maxTokens() {
			tooLong++
			add(line, Note, "renders to ~%d tokens, over the trainer's --max-len %d: it will be truncated", est, c.maxTokens())
		}
		if prev, dup := seenQuery[e.Query]; dup {
			add(line, Note, "same query as example %d with a %s outcome; the trainer sees two labels for one prompt",
				prev, outcomesWord(len(e.Answers) != len(d.Examples[prev-1].Answers)))
		} else {
			seenQuery[e.Query] = line
		}
	}

	// Dataset-level advisories about the shape of the set.
	n := len(d.Examples)
	neg := d.Negatives()
	share := float64(neg) / float64(n)
	want := c.negativeShare()
	switch {
	case neg == 0:
		add(0, Note, "no negative examples: a tuned model will call a tool on everything, "+
			"so add off-topic prompts with an empty outcome (aim for ~%.0f%%)", want*100)
	case n < 8:
		// A ratio over a handful of prompts says little; the empty-set case
		// above still matters at any size.
	case share < want/2:
		add(0, Note, "%.1f%% of examples are negatives, below the recommended ~%.0f%%: refusals may degrade", share*100, want*100)
	case share > want*2.5:
		add(0, Note, "%.1f%% of examples are negatives, well above the recommended ~%.0f%%: call accuracy may degrade", share*100, want*100)
	}
	if noReasoning > 0 {
		if noReasoning*2 > n {
			add(0, Note, "%d of %d positives have no reasoning line: tool selection trains, argument grounding barely does", noReasoning, n)
		} else {
			add(0, Note, "%d positives have no reasoning line; include one short derivation each to train grounding", noReasoning)
		}
	}
	if tooLong > 0 && tooLong == n {
		add(0, Note, "every example exceeds --max-len; the tool catalogue may be too large for one turn")
	}
	return r
}

// outcomesWord names whether two same-query examples disagree.
func outcomesWord(differ bool) string {
	if differ {
		return "different"
	}
	return "identical"
}

// estimate renders the example the way the trainer does (system turn, tools
// array, query, then the reasoning line and call) and counts its tokens.
func (d Dataset) estimate(e Example, c Checks) int {
	var b strings.Builder
	if e.System != "" {
		b.WriteString(e.System)
		b.WriteByte('\n')
	}
	tools, err := json.Marshal(e.withTools(d.ToolsFor(e)).wireToolsOnly())
	if err == nil {
		b.Write(tools)
	}
	b.WriteByte(' ')
	b.WriteString(e.Query)
	b.WriteByte(' ')
	b.WriteString(e.Reasoning)
	if len(e.Answers) > 0 {
		if callJSON, err := json.Marshal(e.Answers); err == nil {
			b.Write(callJSON)
		}
	} else {
		b.WriteString("[]")
	}
	return c.tokens(b.String())
}

// wireToolsOnly is an Example carrying only its tools, for marshalling the
// catalogue on its own.
func (e Example) wireToolsOnly() any {
	return struct {
		Tools []toolWire `json:"tools"`
	}{wireTools(e.Tools)}
}

func wireTools(ts []Tool) []toolWire {
	out := make([]toolWire, 0, len(ts))
	for _, t := range ts {
		out = append(out, t.wire())
	}
	return out
}

func toolNameList(ts []Tool) string {
	names := make([]string, 0, len(ts))
	for _, t := range ts {
		names = append(names, t.Name)
	}
	sort.Strings(names)
	return strings.Join(names, ", ")
}

// checkArguments validates one expected outcome against its tool's schema.
func checkArguments(add func(int, Severity, string, ...any), line int, c Checks, query string, t Tool, a Call) {
	props, required, err := toolSchema(t)
	if err != nil {
		return // already reported at tool level
	}
	for _, name := range sortedKeys(a.Arguments) {
		v := a.Arguments[name]
		prop, ok := props[name]
		if !ok {
			add(line, Error, "%s: argument %q is not a property of %s (%s)", a.Name, name, t.Name, keyList(props))
			continue
		}
		pdef, _ := prop.(map[string]any)
		if want := typeName(pdef); want != "" {
			if !valueMatchesType(v, want) {
				add(line, Error, "%s.%s: expected %s, got %s (%v)", a.Name, name, want, jsonType(v), v)
				continue
			}
		}
		if enum, ok := stringList(pdef["enum"]); ok && !inList(enum, v) {
			add(line, Error, "%s.%s: %v is not one of the schema's enum values [%s]", a.Name, name, v, strings.Join(enum, ", "))
		}
	}
	for _, name := range required {
		v, present := a.Arguments[name]
		if present && !isNil(v) {
			continue
		}
		pdef, _ := props[name].(map[string]any)
		_, hasDefault := pdef["default"]
		if present && isNil(v) {
			add(line, Error, "%s.%s is required but null", a.Name, name)
		} else if hasDefault {
			add(line, Note, "%s.%s is required and omitted, relying on its schema default", a.Name, name)
		} else {
			add(line, Error, "%s.%s is required but the expected outcome omits it", a.Name, name)
		}
	}
	// An empty string is the placeholder a hand-written set reaches for
	// before it learns the rule: omit an optional argument instead.
	for _, name := range sortedKeys(a.Arguments) {
		if s, ok := a.Arguments[name].(string); ok && strings.TrimSpace(s) == "" {
			add(line, Note, "%s.%s is an empty string: omit an optional argument rather than fill it with a placeholder", a.Name, name)
		}
	}
	// Grounding: upstream's first data rule is that arguments carry only
	// values present in the query.
	if !c.SkipGrounding {
		for _, msg := range groundingNotes(query, a, props) {
			add(line, Note, "%s", msg)
		}
	}
}

// groundingNotes reports the argument values that do not appear in the query,
// the mistake upstream calls out first: "arguments contain only values present
// in the query".
func groundingNotes(query string, a Call, props map[string]any) []string {
	var out []string
	for _, name := range sortedKeys(a.Arguments) {
		pdef, _ := props[name].(map[string]any)
		if _, hasEnum := pdef["enum"]; hasEnum {
			continue
		}
		v := a.Arguments[name]
		switch val := v.(type) {
		case string:
			if !containsFold(query, val) {
				out = append(out, fmt.Sprintf("%s.%s %q is not in the query", a.Name, name, val))
			}
		case float64, int, int64:
			if !containsFold(query, numberText(val)) {
				out = append(out, fmt.Sprintf("%s.%s %s is not in the query", a.Name, name, numberText(val)))
			}
		}
	}
	return out
}

// typeName returns the declared JSON-schema type of a property definition, or
// "" when it constrains nothing (no type, or a union of several).
func typeName(pdef map[string]any) string {
	if pdef == nil {
		return ""
	}
	if s, ok := pdef["type"].(string); ok {
		return s
	}
	return ""
}

// valueMatchesType reports whether a Go value can stand for a JSON-schema
// type. Values read back from JSON are float64/string/bool/[]any/map, while a
// dataset written as a Go literal may hold int or a typed slice, so both are
// accepted where they serialize the same.
func valueMatchesType(v any, want string) bool {
	if isNil(v) {
		return want == "null"
	}
	switch want {
	case "string":
		_, ok := v.(string)
		return ok
	case "boolean":
		_, ok := v.(bool)
		return ok
	case "integer":
		switch n := v.(type) {
		case int, int32, int64:
			return true
		case float64:
			return n == math.Trunc(n)
		case json.Number:
			_, err := n.Int64()
			return err == nil
		}
		return false
	case "number":
		switch v.(type) {
		case int, int32, int64, float32, float64, json.Number:
			return true
		}
		return false
	case "array":
		return reflectionIsSlice(v)
	case "object":
		_, ok := v.(map[string]any)
		return ok
	case "", "null":
		return true
	default:
		return true
	}
}

// jsonType names a value's JSON type for messages.
func jsonType(v any) string {
	switch t := v.(type) {
	case nil:
		return "null"
	case string:
		return "string"
	case bool:
		return "boolean"
	case float64:
		if t == math.Trunc(t) {
			return "integer"
		}
		return "number"
	case int, int32, int64, float32, json.Number:
		return "number"
	default:
		if reflectionIsSlice(v) {
			return "array"
		}
		if _, ok := v.(map[string]any); ok {
			return "object"
		}
		return fmt.Sprintf("%T", v)
	}
}

// toolSchema pulls the property map and required list out of a tool's JSON
// schema.
func toolSchema(t Tool) (props map[string]any, required []string, err error) {
	if len(t.Parameters) == 0 {
		return map[string]any{}, nil, nil
	}
	if kind, _ := t.Parameters["type"].(string); kind != "" && kind != "object" {
		return nil, nil, fmt.Errorf("parameters must be an object schema, got type %q", kind)
	}
	switch p := t.Parameters["properties"].(type) {
	case map[string]any:
		props = p
	case nil:
		props = map[string]any{}
	default:
		return nil, nil, fmt.Errorf("parameters.properties must be an object, got %s", jsonType(p))
	}
	required, _ = stringList(t.Parameters["required"])
	return props, required, nil
}

// stringList reads a JSON array of strings from either decoding form.
func stringList(v any) ([]string, bool) {
	switch l := v.(type) {
	case nil:
		return nil, false
	case []string:
		return l, true
	case []any:
		out := make([]string, 0, len(l))
		for _, x := range l {
			s, ok := x.(string)
			if !ok {
				return nil, false
			}
			out = append(out, s)
		}
		return out, true
	default:
		return nil, false
	}
}

func inList(list []string, v any) bool {
	for _, s := range list {
		switch x := v.(type) {
		case string:
			if s == x {
				return true
			}
		case float64:
			if strconv.FormatFloat(x, 'g', -1, 64) == s {
				return true
			}
		case int:
			if strconv.Itoa(x) == s {
				return true
			}
		}
	}
	return false
}

func isNil(v any) bool { return v == nil }

// reflectionIsSlice reports whether a value serializes as a JSON array, for
// the type check above: a dataset written in Go may hold a []string where the
// trainer's JSON would decode to []any.
func reflectionIsSlice(v any) bool {
	if _, ok := v.([]any); ok {
		return true
	}
	rv := reflect.ValueOf(v)
	return rv.Kind() == reflect.Slice || rv.Kind() == reflect.Array
}

func sortedKeys(m map[string]any) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

func keyList(m map[string]any) string { return strings.Join(sortedKeys(m), ", ") }

// containsFold is a case-insensitive substring test.
func containsFold(haystack, needle string) bool {
	return strings.Contains(strings.ToLower(haystack), strings.ToLower(needle))
}

// numberText renders a number the way a query would say it: 10 rather than
// 10.000000.
func numberText(v any) string {
	switch n := v.(type) {
	case float64:
		if n == math.Trunc(n) && math.Abs(n) < 1e15 {
			return strconv.FormatInt(int64(n), 10)
		}
		return strconv.FormatFloat(n, 'f', -1, 64)
	case int:
		return strconv.Itoa(n)
	case int64:
		return strconv.FormatInt(n, 10)
	case json.Number:
		return n.String()
	default:
		return fmt.Sprint(v)
	}
}
