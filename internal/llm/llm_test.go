package llm

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/document"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/types"
	"github.com/aws/smithy-go"
)

var schema = Schema{Name: "Out", JSON: map[string]any{"type": "object"}, Strict: map[string]any{"type": "object", "required": []string{"x"}}}

type out struct {
	X int `json:"x"`
}

func geminiServer(t *testing.T, h func(w http.ResponseWriter, r *http.Request, body map[string]any)) (*Gemini, *httptest.Server) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("x-goog-api-key") != "k" {
			t.Error("missing api key header")
		}
		var body map[string]any
		b, _ := io.ReadAll(r.Body)
		json.Unmarshal(b, &body)
		h(w, r, body)
	}))
	g := NewGemini("k", "m", "e", 4, 3, 0, 0)
	g.BaseURL = srv.URL
	g.BaseDelay = time.Millisecond
	return g, srv
}

func TestGeminiStructuredAndMetering(t *testing.T) {
	g, srv := geminiServer(t, func(w http.ResponseWriter, r *http.Request, body map[string]any) {
		if !strings.HasSuffix(r.URL.Path, "/models/m:generateContent") {
			t.Error(r.URL.Path)
		}
		cfg := body["generationConfig"].(map[string]any)
		if cfg["responseMimeType"] != "application/json" || cfg["responseJsonSchema"] == nil || body["systemInstruction"] == nil {
			t.Error("config not passed natively", cfg)
		}
		w.Write([]byte(`{"candidates":[{"content":{"parts":[{"text":"thinking","thought":true},{"text":"{\"x\": 7}"}]}}],
			"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":3,"thoughtsTokenCount":2,"totalTokenCount":15}}`))
	})
	defer srv.Close()
	m := &Meter{}
	var o out
	if err := g.GenerateStructured(WithMeter(context.Background(), m), "p", "sys", schema, &o); err != nil || o.X != 7 {
		t.Fatal(o, err)
	}
	s := m.Summary()
	if s["llm_calls"] != 1 || s["prompt_tokens"] != 10 || s["thinking_tokens"] != 2 || s["total_tokens"] != 15 {
		t.Fatal(s)
	}
}

func TestGeminiUnparseable(t *testing.T) {
	g, srv := geminiServer(t, func(w http.ResponseWriter, _ *http.Request, _ map[string]any) {
		w.Write([]byte(`{"candidates":[{"content":{"parts":[{"text":"not json"}]}}]}`))
	})
	defer srv.Close()
	var o out
	if err := g.GenerateStructured(context.Background(), "p", "", schema, &o); !errors.Is(err, ErrNoOutput) {
		t.Fatal(err)
	}
}

func TestGeminiEmbedBatchesNormalizesAndTaskType(t *testing.T) {
	var batches atomic.Int64
	g, srv := geminiServer(t, func(w http.ResponseWriter, r *http.Request, body map[string]any) {
		reqs := body["requests"].([]any)
		batches.Add(1)
		if len(reqs) > EmbedBatchLimit {
			t.Error("batch over limit", len(reqs))
		}
		first := reqs[0].(map[string]any)
		if first["outputDimensionality"].(float64) != 4 {
			t.Error("dims")
		}
		var embs []string
		for range reqs {
			embs = append(embs, `{"values":[3,4,0,0]}`)
		}
		w.Write([]byte(`{"embeddings":[` + strings.Join(embs, ",") + `]}`))
	})
	defer srv.Close()
	texts := make([]string, 250)
	vs, err := g.EmbedDocuments(context.Background(), texts)
	if err != nil || len(vs) != 250 || batches.Load() != 3 {
		t.Fatal(len(vs), batches.Load(), err)
	}
	if vs[249][0] != 0.6 || vs[249][1] != 0.8 {
		t.Fatal("not normalized", vs[249])
	}
	if vs, _ := g.EmbedDocuments(context.Background(), nil); vs != nil || batches.Load() != 3 {
		t.Fatal("empty input made a call")
	}
}

func TestGeminiWrongDimension(t *testing.T) {
	g, srv := geminiServer(t, func(w http.ResponseWriter, _ *http.Request, _ map[string]any) {
		w.Write([]byte(`{"embeddings":[{"values":[1,2]}]}`))
	})
	defer srv.Close()
	if _, err := g.EmbedQuery(context.Background(), "q"); err == nil || !strings.Contains(err.Error(), "4 dims") {
		t.Fatal(err)
	}
}

func TestRetries429HonoursServerDelayAndCooldown(t *testing.T) {
	var n atomic.Int64
	g, srv := geminiServer(t, func(w http.ResponseWriter, _ *http.Request, _ map[string]any) {
		if n.Add(1) == 1 {
			w.WriteHeader(429)
			w.Write([]byte(`{"error":{"details":[{"@type":"type.googleapis.com/google.rpc.RetryInfo","retryDelay":"0.2s"}]}}`))
			return
		}
		w.Write([]byte(`{"embeddings":[{"values":[1,0,0,0]}]}`))
	})
	defer srv.Close()
	start := time.Now()
	if _, err := g.EmbedQuery(context.Background(), "q"); err != nil {
		t.Fatal(err)
	}
	if el := time.Since(start); el < 200*time.Millisecond {
		t.Fatal("server retryDelay not honoured", el)
	}
	if g.RateLimited() != 1 {
		t.Fatal("rate limit not counted")
	}
}

func TestGivesUpAndNonTransientNotRetried(t *testing.T) {
	var n atomic.Int64
	status := 503
	g, srv := geminiServer(t, func(w http.ResponseWriter, _ *http.Request, _ map[string]any) {
		n.Add(1)
		w.WriteHeader(status)
	})
	defer srv.Close()
	if _, err := g.EmbedQuery(context.Background(), "q"); err == nil || n.Load() != 3 {
		t.Fatal("max attempts", n.Load(), err)
	}
	n.Store(0)
	status = 400
	if _, err := g.EmbedQuery(context.Background(), "q"); err == nil || n.Load() != 1 {
		t.Fatal("400 retried", n.Load())
	}
}

func TestRetryAfterParse(t *testing.T) {
	if d := RetryAfterFromBody(`"retryDelay": "12s"`); d != 12*time.Second {
		t.Fatal(d)
	}
	if d := RetryAfterFromBody(`retryDelay='1.5s'`); d != 1500*time.Millisecond {
		t.Fatal(d)
	}
	if RetryAfterFromBody("nothing") != 0 {
		t.Fatal("parsed nothing")
	}
}

func TestRateLimiterSpacesConcurrentCallers(t *testing.T) {
	rl := NewRateLimiter(600) // one per 100ms
	start := time.Now()
	var wg sync.WaitGroup
	for range 4 {
		wg.Add(1)
		go func() { defer wg.Done(); rl.Acquire(context.Background()) }()
	}
	wg.Wait()
	if el := time.Since(start); el < 290*time.Millisecond {
		t.Fatal("calls not spaced", el)
	}
	if NewRateLimiter(0) != nil || (*RateLimiter)(nil).Acquire(context.Background()) != nil {
		t.Fatal("unpaced limiter")
	}
}

// ---- Bedrock ----

type mockBedrock struct {
	in     *bedrockruntime.ConverseInput
	err    error
	calls  atomic.Int64
	invoke func(*bedrockruntime.InvokeModelInput) (*bedrockruntime.InvokeModelOutput, error)
}

func (m *mockBedrock) Converse(_ context.Context, in *bedrockruntime.ConverseInput, _ ...func(*bedrockruntime.Options)) (*bedrockruntime.ConverseOutput, error) {
	m.in = in
	if m.calls.Add(1) == 1 && m.err != nil {
		return nil, m.err
	}
	return &bedrockruntime.ConverseOutput{
		Output: &types.ConverseOutputMemberMessage{Value: types.Message{Content: []types.ContentBlock{
			&types.ContentBlockMemberToolUse{Value: types.ToolUseBlock{Name: aws.String(toolName),
				Input: document.NewLazyDocument(map[string]any{"x": 5})}}}}},
		Usage: &types.TokenUsage{InputTokens: aws.Int32(100), OutputTokens: aws.Int32(9), TotalTokens: aws.Int32(109), CacheReadInputTokens: aws.Int32(80)},
	}, nil
}

func (m *mockBedrock) InvokeModel(_ context.Context, in *bedrockruntime.InvokeModelInput, _ ...func(*bedrockruntime.Options)) (*bedrockruntime.InvokeModelOutput, error) {
	return m.invoke(in)
}

func TestBedrockForcedToolCacheAndThrottleRetry(t *testing.T) {
	api := &mockBedrock{err: &smithy.GenericAPIError{Code: "ThrottlingException", Message: "slow down"}}
	b := NewBedrock(api, "us.amazon.nova-2-lite-v1:0", nil, 4096, 3, 0, true)
	b.BaseDelay = time.Millisecond
	m := &Meter{}
	var o out
	if err := b.GenerateStructured(WithMeter(context.Background(), m), "p", "sys", schema, &o); err != nil || o.X != 5 {
		t.Fatal(o, err)
	}
	if api.calls.Load() != 2 || b.Pacing.RateLimited() != 1 {
		t.Fatal("throttle not retried", api.calls.Load())
	}
	if len(api.in.System) != 2 {
		t.Fatal("nova should get a cache point")
	}
	if tc, ok := api.in.ToolConfig.ToolChoice.(*types.ToolChoiceMemberTool); !ok || *tc.Value.Name != toolName {
		t.Fatal("tool not forced")
	}
	if s := m.Summary(); s["cache_read_tokens"] != 80 || s["retries"] != 1 {
		t.Fatal(s)
	}
	// GLM: no cache point, strict schema.
	glm := NewBedrock(&mockBedrock{}, "zai.glm-4.7", nil, 4096, 1, 0, true)
	if glm.PromptCache || !glm.StrictSchema || b.StrictSchema {
		t.Fatal("model capabilities")
	}
}

func TestTitanFanOutBoundedConcurrency(t *testing.T) {
	var inFlight, peak atomic.Int64
	api := &mockBedrock{invoke: func(in *bedrockruntime.InvokeModelInput) (*bedrockruntime.InvokeModelOutput, error) {
		cur := inFlight.Add(1)
		for {
			p := peak.Load()
			if cur <= p || peak.CompareAndSwap(p, cur) {
				break
			}
		}
		time.Sleep(10 * time.Millisecond)
		inFlight.Add(-1)
		var req map[string]any
		json.Unmarshal(in.Body, &req)
		if req["dimensions"].(float64) != 256 || req["normalize"] != true {
			t.Error("body", req)
		}
		v := make([]float32, 256)
		v[0] = 2
		b, _ := json.Marshal(map[string]any{"embedding": v, "inputTextTokenCount": 3})
		return &bedrockruntime.InvokeModelOutput{Body: b}, nil
	}}
	tt, err := NewTitan(api, "amazon.titan-embed-text-v2:0", 256, 3, 1, 0)
	if err != nil {
		t.Fatal(err)
	}
	vs, err := tt.EmbedDocuments(context.Background(), make([]string, 12))
	if err != nil || len(vs) != 12 || vs[11][0] != 1 {
		t.Fatal(err)
	}
	if peak.Load() > 3 || peak.Load() < 2 {
		t.Fatal("concurrency peak", peak.Load())
	}
	if _, err := NewTitan(api, "m", 768, 1, 1, 0); err == nil {
		t.Fatal("768 dims accepted")
	}
}
