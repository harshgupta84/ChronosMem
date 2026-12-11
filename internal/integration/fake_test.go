package integration

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"hash/fnv"
	"regexp"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/harshgupta84/chronosmem/internal/ingest"
	"github.com/harshgupta84/chronosmem/internal/llm"
)

// fakeLLM is a deterministic stand-in for a provider: embeddings are hashed bags of words,
// and extraction answers come from a script keyed by a substring of the episode.
type fakeLLM struct {
	mu      sync.Mutex
	script  map[string][]ingest.Operation
	failFor string // episodes containing this fail extraction
	calls   atomic.Int64
	prompts []string
	pacing  *llm.Pacing // exercises the real metering path
}

func newFake() *fakeLLM {
	return &fakeLLM{script: map[string][]ingest.Operation{}, pacing: llm.NewPacing(1, 0, 0, "fake_call")}
}

func (f *fakeLLM) on(substr string, ops ...ingest.Operation) { f.script[substr] = ops }

var episodeRx = regexp.MustCompile(`(?s)<EPISODE>\n(.*)\n</EPISODE>`)

func (f *fakeLLM) GenerateStructured(ctx context.Context, prompt, system string, schema llm.Schema, out any) error {
	return f.pacing.Do(ctx, "generate_structured", "fake", 1, func(ctx context.Context) (llm.Call, error) {
		return llm.Call{PromptTokens: len(prompt) / 4, TotalTokens: len(prompt) / 4}, f.generate(prompt, out)
	})
}

func (f *fakeLLM) generate(prompt string, out any) error {
	f.calls.Add(1)
	f.mu.Lock()
	f.prompts = append(f.prompts, prompt)
	f.mu.Unlock()
	m := episodeRx.FindStringSubmatch(prompt)
	if m == nil {
		return errors.New("no episode in prompt")
	}
	if f.failFor != "" && strings.Contains(m[1], f.failFor) {
		return &llm.ProviderError{Status: 503, Transient: false, Err: errors.New("scripted failure")}
	}
	var ops []ingest.Operation
	for k, v := range f.script {
		if strings.Contains(m[1], k) {
			ops = append(ops, v...)
		}
	}
	b, _ := json.Marshal(ingest.ExtractionOutput{Operations: ops})
	return json.Unmarshal(b, out)
}

func embed(text string) []float32 {
	v := make([]float32, 1024)
	for _, w := range strings.Fields(strings.ToLower(text)) {
		w = strings.Trim(w, ".,!?;:'\"")
		h := fnv.New32a()
		h.Write([]byte(w))
		v[h.Sum32()%1024] += 1
	}
	v[0] += 0.01 // never all-zero
	return llm.Normalize(v)
}

func (f *fakeLLM) EmbedDocuments(ctx context.Context, texts []string) ([][]float32, error) {
	out := make([][]float32, len(texts))
	err := f.pacing.Do(ctx, "embed[RETRIEVAL_DOCUMENT]", "fake", len(texts), func(context.Context) (llm.Call, error) {
		for i, t := range texts {
			out[i] = embed(t)
		}
		return llm.Call{}, nil
	})
	return out, err
}

func (f *fakeLLM) EmbedQuery(_ context.Context, q string) ([]float32, error) { return embed(q), nil }

func (f *fakeLLM) RateLimited() int64 { return 0 }

func str(s string) string { return s }

func op(kind, subject, predicate, object, text string, mods ...func(*ingest.Operation)) ingest.Operation {
	o := ingest.Operation{Op: kind, Subject: &ingest.EntityOut{Name: subject, Type: "person"},
		Predicate: predicate, ObjectEntity: &ingest.EntityOut{Name: object, Type: "city"},
		FactText: text, Cardinality: "single", FactCategory: "factual"}
	for _, m := range mods {
		m(&o)
	}
	return o
}

func literal(v string) func(*ingest.Operation) {
	return func(o *ingest.Operation) { o.ObjectEntity = nil; o.ObjectLiteral = v }
}

func category(c string) func(*ingest.Operation) {
	return func(o *ingest.Operation) { o.FactCategory = c }
}

func fromText(s string) func(*ingest.Operation) {
	return func(o *ingest.Operation) { o.ValidFromText = s }
}

func quote(s string) func(*ingest.Operation) {
	return func(o *ingest.Operation) { o.QuoteSnippet = s }
}

var _ = fmt.Sprintf
