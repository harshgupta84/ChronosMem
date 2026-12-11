// Package llm is the provider-agnostic LLM + embedding layer (Plan.md sections 4 and 9).
//
// Client is the only thing the rest of the engine depends on:
//   - Gemini: generation + embeddings over the Generative Language REST API
//   - Bedrock: generation via the Converse API (forced tool use); embeddings delegated
//   - Titan: embeddings only (Amazon Titan Text Embeddings V2 on Bedrock)
//
// New returns nil (no error) when no credentials are configured; callers treat that as
// "extraction unavailable", never as a reason to drop the raw episode.
//
// Concurrency: one client is shared by every goroutine (API handlers, worker pool, batch
// loader). Pacing, the post-429 cooldown and usage metering are all goroutine-safe, so N
// concurrent callers stay under one provider quota.
package llm

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"math"
	"sync"
	"sync/atomic"
	"time"
)

// Schema is a JSON schema for structured output.
type Schema struct {
	Name   string
	JSON   map[string]any // standard JSON Schema (nullable via type arrays)
	Strict map[string]any // optional variant with every property required (some models need it)
}

// Embedder produces unit-norm embeddings.
type Embedder interface {
	EmbedDocuments(ctx context.Context, texts []string) ([][]float32, error)
	EmbedQuery(ctx context.Context, query string) ([]float32, error)
}

// Client generates structured output and embeds text.
type Client interface {
	Embedder
	// GenerateStructured fills out (a pointer) from the model's JSON answer.
	GenerateStructured(ctx context.Context, prompt, system string, schema Schema, out any) error
	// RateLimited counts rate-limit responses seen (for batch reports).
	RateLimited() int64
}

// ErrNoOutput: the model returned nothing parseable.
var ErrNoOutput = errors.New("model returned no parseable structured output")

// ---------------------------------------------------------------------------------------
// Usage metering (Plan.md Suite 2 "write tax": calls, tokens, latency per operation)
// ---------------------------------------------------------------------------------------

// Call is one provider call.
type Call struct {
	Op               string
	Model            string
	LatencyMS        float64
	Attempt          int
	Inputs           int
	PromptTokens     int
	OutputTokens     int
	ThinkingTokens   int
	TotalTokens      int
	CacheReadTokens  int
	CacheWriteTokens int
}

// Meter accumulates every provider call made under a context (goroutine-safe: the
// ingest pipeline embeds concurrently).
type Meter struct {
	mu    sync.Mutex
	calls []Call
}

type meterKey struct{}

// WithMeter returns a context whose provider calls are recorded in m.
func WithMeter(ctx context.Context, m *Meter) context.Context {
	return context.WithValue(ctx, meterKey{}, m)
}

func meterFrom(ctx context.Context) *Meter {
	m, _ := ctx.Value(meterKey{}).(*Meter)
	return m
}

func (m *Meter) record(c Call) {
	m.mu.Lock()
	m.calls = append(m.calls, c)
	m.mu.Unlock()
}

// Summary aggregates the recorded calls (same keys as the Python service).
func (m *Meter) Summary() map[string]any {
	m.mu.Lock()
	defer m.mu.Unlock()
	var llmCalls, embCalls, retries, prompt, output, thinking, total, cr, cw, inputs int
	var llmMS, embMS float64
	for _, c := range m.calls {
		retries += c.Attempt - 1
		if c.Op == "generate_structured" {
			llmCalls++
			prompt += c.PromptTokens
			output += c.OutputTokens
			thinking += c.ThinkingTokens
			total += c.TotalTokens
			cr += c.CacheReadTokens
			cw += c.CacheWriteTokens
			llmMS += c.LatencyMS
		} else {
			embCalls++
			inputs += c.Inputs
			embMS += c.LatencyMS
		}
	}
	return map[string]any{
		"llm_calls": llmCalls, "embedding_calls": embCalls, "retries": retries,
		"prompt_tokens": prompt, "output_tokens": output, "thinking_tokens": thinking,
		"total_tokens": total, "cache_read_tokens": cr, "cache_write_tokens": cw,
		"embedding_inputs": inputs, "llm_ms": round1(llmMS), "embedding_ms": round1(embMS),
	}
}

func round1(f float64) float64 { return math.Round(f*10) / 10 }

// ---------------------------------------------------------------------------------------
// Pacing, retries, shared cooldown
// ---------------------------------------------------------------------------------------

// RateLimiter spaces calls evenly at most perMinute per minute (no bursts). Shared by every
// goroutine using the client.
type RateLimiter struct {
	mu       sync.Mutex
	interval time.Duration
	next     time.Time
}

// NewRateLimiter returns nil for perMinute <= 0 (unpaced).
func NewRateLimiter(perMinute int) *RateLimiter {
	if perMinute <= 0 {
		return nil
	}
	return &RateLimiter{interval: time.Minute / time.Duration(perMinute)}
}

// Acquire blocks until this caller's slot.
func (r *RateLimiter) Acquire(ctx context.Context) error {
	if r == nil {
		return nil
	}
	r.mu.Lock()
	now := time.Now()
	slot := now
	if r.next.After(now) {
		slot = r.next
	}
	r.next = slot.Add(r.interval)
	r.mu.Unlock()
	return sleep(ctx, slot.Sub(now))
}

func sleep(ctx context.Context, d time.Duration) error {
	if d <= 0 {
		return nil
	}
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-t.C:
		return nil
	}
}

// ProviderError classifies a failed call.
type ProviderError struct {
	Status     int
	Code       string
	Transient  bool
	RateLimit  bool
	RetryAfter time.Duration // server-suggested delay, if any
	Err        error
}

func (e *ProviderError) Error() string {
	return fmt.Sprintf("provider error (status %d %s): %v", e.Status, e.Code, e.Err)
}

func (e *ProviderError) Unwrap() error { return e.Err }

// Pacing is shared by every provider: retries, pacing, cooldown and metering.
type Pacing struct {
	MaxAttempts   int
	MaxRetryDelay time.Duration
	BaseDelay     time.Duration // exponential backoff: base * 2^(attempt-1), within [base, 20 * base]
	gen, embed    *RateLimiter
	cooldownUntil atomic.Int64 // unix nanos: after a 429 every caller waits until here
	rateLimited   atomic.Int64
	logEvent      string
}

// NewPacing builds the shared retry/pacing state.
func NewPacing(maxAttempts, rpm, embedRPM int, logEvent string) *Pacing {
	return &Pacing{MaxAttempts: max(1, maxAttempts), MaxRetryDelay: 120 * time.Second,
		BaseDelay: time.Second, gen: NewRateLimiter(rpm), embed: NewRateLimiter(embedRPM),
		logEvent: logEvent}
}

// RateLimited counts rate-limit responses seen.
func (p *Pacing) RateLimited() int64 { return p.rateLimited.Load() }

func (p *Pacing) backoff(attempt int) time.Duration {
	d := p.BaseDelay * time.Duration(1<<min(attempt-1, 10))
	return min(max(d, p.BaseDelay), 20*p.BaseDelay)
}

// Do runs fn with transient-error retries, pacing, the shared cooldown and metering. fn
// returns the call's usage (tokens) alongside its error.
func (p *Pacing) Do(ctx context.Context, op, model string, inputs int, fn func(ctx context.Context) (Call, error)) error {
	limiter := p.gen
	if op != "generate_structured" {
		limiter = p.embed
	}
	for attempt := 1; ; attempt++ {
		if wait := time.Until(time.Unix(0, p.cooldownUntil.Load())); wait > 0 {
			if err := sleep(ctx, wait); err != nil {
				return err
			}
		}
		if err := limiter.Acquire(ctx); err != nil {
			return err
		}
		start := time.Now()
		usage, err := fn(ctx)
		if err == nil {
			usage.Op, usage.Model, usage.Attempt, usage.Inputs = op, model, attempt, inputs
			usage.LatencyMS = round1(float64(time.Since(start).Microseconds()) / 1000)
			slog.Info(p.logEvent, "op", op, "model", model, "latency_ms", usage.LatencyMS,
				"attempt", attempt, "inputs", inputs, "prompt_tokens", usage.PromptTokens,
				"output_tokens", usage.OutputTokens, "total_tokens", usage.TotalTokens)
			if m := meterFrom(ctx); m != nil {
				m.record(usage)
			}
			return nil
		}
		var pe *ProviderError
		if !errors.As(err, &pe) || !pe.Transient || attempt >= p.MaxAttempts {
			return err
		}
		delay := p.backoff(attempt)
		if pe.RetryAfter > 0 {
			delay = min(pe.RetryAfter, p.MaxRetryDelay)
		}
		if pe.RateLimit {
			p.rateLimited.Add(1)
			until := time.Now().Add(delay).UnixNano()
			for {
				cur := p.cooldownUntil.Load()
				if cur >= until || p.cooldownUntil.CompareAndSwap(cur, until) {
					break
				}
			}
		}
		slog.Warn("retrying provider call", "op", op, "attempt", attempt, "delay", delay, "err", err)
		if err := sleep(ctx, delay); err != nil {
			return err
		}
	}
}

// Normalize rescales v to unit length (truncated Gemini vectors are not unit-norm).
func Normalize(v []float32) []float32 {
	var s float64
	for _, x := range v {
		s += float64(x) * float64(x)
	}
	if s == 0 {
		return v
	}
	n := float32(math.Sqrt(s))
	out := make([]float32, len(v))
	for i, x := range v {
		out[i] = x / n
	}
	return out
}
