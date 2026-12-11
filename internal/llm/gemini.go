package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"regexp"
	"strconv"
	"strings"
	"time"

	"golang.org/x/sync/errgroup"
)

// EmbedBatchLimit: batchEmbedContents accepts at most 100 inputs per request.
const EmbedBatchLimit = 100

// Gemini talks to the Generative Language REST API (AI Studio API key).
type Gemini struct {
	*Pacing
	HTTP           *http.Client
	BaseURL        string
	APIKey         string
	Model          string
	EmbeddingModel string
	Dim            int
	// EmbedConcurrency bounds how many 100-text batches are in flight at once.
	EmbedConcurrency int
}

// NewGemini builds a Gemini client.
func NewGemini(apiKey, model, embeddingModel string, dim, maxAttempts, rpm, embedRPM int) *Gemini {
	return &Gemini{
		Pacing:           NewPacing(maxAttempts, rpm, embedRPM, "gemini_call"),
		HTTP:             &http.Client{Timeout: 120 * time.Second},
		BaseURL:          "https://generativelanguage.googleapis.com/v1beta",
		APIKey:           apiKey,
		Model:            model,
		EmbeddingModel:   embeddingModel,
		Dim:              dim,
		EmbedConcurrency: 4,
	}
}

var retryDelayRx = regexp.MustCompile(`retryDelay['"]?\s*[:=]\s*['"]?(\d+(?:\.\d+)?)s`)

// RetryAfterFromBody reads google.rpc.RetryInfo.retryDelay from a 429 body.
func RetryAfterFromBody(body string) time.Duration {
	m := retryDelayRx.FindStringSubmatch(body)
	if m == nil {
		return 0
	}
	f, _ := strconv.ParseFloat(m[1], 64)
	return time.Duration(f * float64(time.Second))
}

func (g *Gemini) post(ctx context.Context, path string, body, out any) error {
	b, err := json.Marshal(body)
	if err != nil {
		return err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, g.BaseURL+path, bytes.NewReader(b))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("x-goog-api-key", g.APIKey)
	resp, err := g.HTTP.Do(req)
	if err != nil {
		if ctx.Err() != nil {
			return err
		}
		return &ProviderError{Code: "network", Transient: true, Err: err}
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return &ProviderError{Status: resp.StatusCode, Code: "read", Transient: true, Err: err}
	}
	if resp.StatusCode != http.StatusOK {
		pe := &ProviderError{Status: resp.StatusCode, Err: fmt.Errorf("%s", truncate(string(raw), 500))}
		pe.RateLimit = resp.StatusCode == http.StatusTooManyRequests
		pe.Transient = pe.RateLimit || resp.StatusCode >= 500
		if pe.RateLimit {
			pe.RetryAfter = RetryAfterFromBody(string(raw))
		}
		return pe
	}
	return json.Unmarshal(raw, out)
}

func truncate(s string, n int) string {
	if len(s) <= n {
		return s
	}
	return s[:n]
}

type geminiPart struct {
	Text    string `json:"text,omitempty"`
	Thought bool   `json:"thought,omitempty"`
}

type geminiContent struct {
	Role  string       `json:"role,omitempty"`
	Parts []geminiPart `json:"parts"`
}

type geminiResponse struct {
	Candidates []struct {
		Content      geminiContent `json:"content"`
		FinishReason string        `json:"finishReason"`
	} `json:"candidates"`
	UsageMetadata struct {
		PromptTokenCount     int `json:"promptTokenCount"`
		CandidatesTokenCount int `json:"candidatesTokenCount"`
		ThoughtsTokenCount   int `json:"thoughtsTokenCount"`
		TotalTokenCount      int `json:"totalTokenCount"`
	} `json:"usageMetadata"`
}

// GenerateStructured asks for JSON constrained by schema (passed natively, not in the prompt).
func (g *Gemini) GenerateStructured(ctx context.Context, prompt, system string, schema Schema, out any) error {
	body := map[string]any{
		"contents": []geminiContent{{Role: "user", Parts: []geminiPart{{Text: prompt}}}},
		"generationConfig": map[string]any{
			"responseMimeType":   "application/json",
			"responseJsonSchema": schema.JSON,
			"temperature":        0.0,
		},
	}
	if system != "" {
		body["systemInstruction"] = geminiContent{Parts: []geminiPart{{Text: system}}}
	}
	var resp geminiResponse
	err := g.Do(ctx, "generate_structured", g.Model, 1, func(ctx context.Context) (Call, error) {
		resp = geminiResponse{}
		if err := g.post(ctx, "/models/"+g.Model+":generateContent", body, &resp); err != nil {
			return Call{}, err
		}
		u := resp.UsageMetadata
		return Call{PromptTokens: u.PromptTokenCount, OutputTokens: u.CandidatesTokenCount,
			ThinkingTokens: u.ThoughtsTokenCount, TotalTokens: u.TotalTokenCount}, nil
	})
	if err != nil {
		return err
	}
	if len(resp.Candidates) == 0 {
		return ErrNoOutput
	}
	var text strings.Builder
	for _, p := range resp.Candidates[0].Content.Parts {
		if !p.Thought {
			text.WriteString(p.Text)
		}
	}
	if strings.TrimSpace(text.String()) == "" {
		return fmt.Errorf("%w (finishReason=%s)", ErrNoOutput, resp.Candidates[0].FinishReason)
	}
	if err := json.Unmarshal([]byte(text.String()), out); err != nil {
		return fmt.Errorf("%w: %v", ErrNoOutput, err)
	}
	return nil
}

func (g *Gemini) embed(ctx context.Context, texts []string, taskType string) ([][]float32, error) {
	out := make([][]float32, len(texts))
	eg, ctx := errgroup.WithContext(ctx)
	eg.SetLimit(max(1, g.EmbedConcurrency))
	for start := 0; start < len(texts); start += EmbedBatchLimit {
		end := min(start+EmbedBatchLimit, len(texts))
		batch := texts[start:end]
		eg.Go(func() error {
			reqs := make([]map[string]any, len(batch))
			for i, t := range batch {
				reqs[i] = map[string]any{
					"model":                "models/" + g.EmbeddingModel,
					"content":              geminiContent{Parts: []geminiPart{{Text: t}}},
					"taskType":             taskType,
					"outputDimensionality": g.Dim,
				}
			}
			var resp struct {
				Embeddings []struct {
					Values []float32 `json:"values"`
				} `json:"embeddings"`
			}
			err := g.Do(ctx, "embed["+taskType+"]", g.EmbeddingModel, len(batch),
				func(ctx context.Context) (Call, error) {
					return Call{}, g.post(ctx, "/models/"+g.EmbeddingModel+":batchEmbedContents",
						map[string]any{"requests": reqs}, &resp)
				})
			if err != nil {
				return err
			}
			if len(resp.Embeddings) != len(batch) {
				return fmt.Errorf("unexpected embedding count %d (wanted %d)", len(resp.Embeddings), len(batch))
			}
			for i, e := range resp.Embeddings {
				if len(e.Values) != g.Dim {
					return fmt.Errorf("unexpected embedding shape (wanted %d dims)", g.Dim)
				}
				out[start+i] = Normalize(e.Values)
			}
			return nil
		})
	}
	return out, eg.Wait()
}

// EmbedDocuments embeds texts for storage.
func (g *Gemini) EmbedDocuments(ctx context.Context, texts []string) ([][]float32, error) {
	if len(texts) == 0 {
		return nil, nil
	}
	return g.embed(ctx, texts, "RETRIEVAL_DOCUMENT")
}

// EmbedQuery embeds a search query.
func (g *Gemini) EmbedQuery(ctx context.Context, query string) ([]float32, error) {
	v, err := g.embed(ctx, []string{query}, "RETRIEVAL_QUERY")
	if err != nil {
		return nil, err
	}
	return v[0], nil
}
