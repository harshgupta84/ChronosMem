package llm

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"strings"

	"github.com/aws/aws-sdk-go-v2/aws"
	awshttp "github.com/aws/aws-sdk-go-v2/aws/transport/http"
	"github.com/aws/aws-sdk-go-v2/config"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/document"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime/types"
	"github.com/aws/smithy-go"
	"golang.org/x/sync/errgroup"
)

// BedrockAPI is the subset of the bedrockruntime client used here (mockable in tests).
type BedrockAPI interface {
	Converse(ctx context.Context, in *bedrockruntime.ConverseInput, opts ...func(*bedrockruntime.Options)) (*bedrockruntime.ConverseOutput, error)
	InvokeModel(ctx context.Context, in *bedrockruntime.InvokeModelInput, opts ...func(*bedrockruntime.Options)) (*bedrockruntime.InvokeModelOutput, error)
}

// NewBedrockAPI builds a runtime client from the standard AWS credential chain. SDK
// retries are off: retries are ours (shared cooldown + pacing).
func NewBedrockAPI(ctx context.Context, region string) (BedrockAPI, error) {
	cfg, err := config.LoadDefaultConfig(ctx, config.WithRegion(region),
		config.WithRetryer(func() aws.Retryer { return aws.NopRetryer{} }))
	if err != nil {
		return nil, err
	}
	return bedrockruntime.NewFromConfig(cfg), nil
}

var (
	bedrockRateLimit = map[string]bool{"ThrottlingException": true, "TooManyRequestsException": true}
	bedrockTransient = map[string]bool{"ServiceUnavailableException": true,
		"InternalServerException": true, "ModelNotReadyException": true, "ModelTimeoutException": true}
)

// classifyBedrock wraps an SDK error as a ProviderError.
func classifyBedrock(ctx context.Context, err error) error {
	if err == nil || ctx.Err() != nil {
		return err
	}
	pe := &ProviderError{Err: err}
	var api smithy.APIError
	if errors.As(err, &api) {
		pe.Code = api.ErrorCode()
	}
	var re *awshttp.ResponseError
	if errors.As(err, &re) {
		pe.Status = re.HTTPStatusCode()
	}
	var ne net.Error
	pe.RateLimit = bedrockRateLimit[pe.Code] || pe.Status == 429
	pe.Transient = pe.RateLimit || bedrockTransient[pe.Code] || pe.Status >= 500 ||
		errors.As(err, &ne) || (pe.Status == 0 && pe.Code == "")
	return pe
}

// ---------------------------------------------------------------------------------------
// Titan Text Embeddings V2
// ---------------------------------------------------------------------------------------

// Titan embeds one text per InvokeModel request, so batches fan out over goroutines with
// bounded concurrency; pacing and cooldown still apply per request. Titan has no
// query/document distinction.
type Titan struct {
	*Pacing
	API         BedrockAPI
	Model       string
	Dim         int
	Concurrency int
}

// TitanMaxChars is the Titan V2 input limit (chunks are far below it).
const TitanMaxChars = 50_000

// NewTitan builds a Titan embedder.
func NewTitan(api BedrockAPI, model string, dim, concurrency, maxAttempts, embedRPM int) (*Titan, error) {
	if dim != 256 && dim != 512 && dim != 1024 {
		return nil, fmt.Errorf("titan V2 supports 256/512/1024 dims, not %d", dim)
	}
	return &Titan{Pacing: NewPacing(maxAttempts, 0, embedRPM, "bedrock_embed_call"),
		API: api, Model: model, Dim: dim, Concurrency: max(1, concurrency)}, nil
}

func (t *Titan) embedOne(ctx context.Context, text, kind string) ([]float32, error) {
	if r := []rune(text); len(r) > TitanMaxChars {
		text = string(r[:TitanMaxChars])
	}
	body, _ := json.Marshal(map[string]any{"inputText": text, "dimensions": t.Dim, "normalize": true})
	var parsed struct {
		Embedding           []float32 `json:"embedding"`
		InputTextTokenCount int       `json:"inputTextTokenCount"`
	}
	err := t.Do(ctx, "embed["+kind+"]", t.Model, 1, func(ctx context.Context) (Call, error) {
		out, err := t.API.InvokeModel(ctx, &bedrockruntime.InvokeModelInput{
			ModelId: aws.String(t.Model), Body: body,
			ContentType: aws.String("application/json"), Accept: aws.String("application/json"),
		})
		if err != nil {
			return Call{}, classifyBedrock(ctx, err)
		}
		if err := json.Unmarshal(out.Body, &parsed); err != nil {
			return Call{}, err
		}
		return Call{PromptTokens: parsed.InputTextTokenCount}, nil
	})
	if err != nil {
		return nil, err
	}
	if len(parsed.Embedding) != t.Dim {
		return nil, fmt.Errorf("unexpected embedding shape (wanted %d dims)", t.Dim)
	}
	return Normalize(parsed.Embedding), nil
}

func (t *Titan) embed(ctx context.Context, texts []string, kind string) ([][]float32, error) {
	out := make([][]float32, len(texts))
	eg, ctx := errgroup.WithContext(ctx)
	eg.SetLimit(t.Concurrency)
	for i, text := range texts {
		eg.Go(func() error {
			v, err := t.embedOne(ctx, text, kind)
			out[i] = v
			return err
		})
	}
	return out, eg.Wait()
}

// EmbedDocuments embeds texts for storage.
func (t *Titan) EmbedDocuments(ctx context.Context, texts []string) ([][]float32, error) {
	if len(texts) == 0 {
		return nil, nil
	}
	return t.embed(ctx, texts, "RETRIEVAL_DOCUMENT")
}

// EmbedQuery embeds a search query.
func (t *Titan) EmbedQuery(ctx context.Context, q string) ([]float32, error) {
	v, err := t.embed(ctx, []string{q}, "RETRIEVAL_QUERY")
	if err != nil {
		return nil, err
	}
	return v[0], nil
}

// ---------------------------------------------------------------------------------------
// Bedrock Converse (structured generation via forced tool use)
// ---------------------------------------------------------------------------------------

const toolName = "emit_result"

// Bedrock does structured generation: the response schema becomes the only tool's input
// schema and toolChoice forces the call, so the model's tool input is the result.
type Bedrock struct {
	*Pacing
	API          BedrockAPI
	Model        string
	Embedder     Embedder
	MaxTokens    int32
	PromptCache  bool // used only where the model supports it (Nova, Claude)
	StrictSchema bool // every property required (GLM and similar); Nova gets worse with it
}

// NewBedrock builds a Bedrock generator delegating embeddings to embedder.
func NewBedrock(api BedrockAPI, model string, embedder Embedder, maxTokens, maxAttempts, rpm int, promptCache bool) *Bedrock {
	return &Bedrock{
		Pacing:       NewPacing(maxAttempts, rpm, 0, "bedrock_call"),
		API:          api,
		Model:        model,
		Embedder:     embedder,
		MaxTokens:    int32(maxTokens),
		PromptCache:  promptCache && (strings.Contains(model, "amazon.nova") || strings.Contains(model, "anthropic.claude")),
		StrictSchema: !strings.Contains(model, "amazon.nova"),
	}
}

// RateLimited includes the embedder's rate limits.
func (b *Bedrock) RateLimited() int64 {
	n := b.Pacing.RateLimited()
	if rl, ok := b.Embedder.(interface{ RateLimited() int64 }); ok {
		n += rl.RateLimited()
	}
	return n
}

func i32(p *int32) int {
	if p == nil {
		return 0
	}
	return int(*p)
}

// GenerateStructured runs one Converse call with a forced tool.
func (b *Bedrock) GenerateStructured(ctx context.Context, prompt, system string, schema Schema, out any) error {
	js := schema.JSON
	if b.StrictSchema && schema.Strict != nil {
		js = schema.Strict
	}
	in := &bedrockruntime.ConverseInput{
		ModelId: aws.String(b.Model),
		Messages: []types.Message{{Role: types.ConversationRoleUser,
			Content: []types.ContentBlock{&types.ContentBlockMemberText{Value: prompt}}}},
		InferenceConfig: &types.InferenceConfiguration{MaxTokens: aws.Int32(b.MaxTokens),
			Temperature: aws.Float32(0)},
		ToolConfig: &types.ToolConfiguration{
			Tools: []types.Tool{&types.ToolMemberToolSpec{Value: types.ToolSpecification{
				Name:        aws.String(toolName),
				Description: aws.String("Return the result as a " + schema.Name + " object."),
				InputSchema: &types.ToolInputSchemaMemberJson{Value: document.NewLazyDocument(js)},
			}}},
			ToolChoice: &types.ToolChoiceMemberTool{Value: types.SpecificToolChoice{Name: aws.String(toolName)}},
		},
	}
	if system != "" {
		in.System = []types.SystemContentBlock{&types.SystemContentBlockMemberText{Value: system}}
		if b.PromptCache { // the system prompt is the stable prefix across calls
			in.System = append(in.System, &types.SystemContentBlockMemberCachePoint{
				Value: types.CachePointBlock{Type: types.CachePointTypeDefault}})
		}
	}
	var resp *bedrockruntime.ConverseOutput
	err := b.Do(ctx, "generate_structured", b.Model, 1, func(ctx context.Context) (Call, error) {
		r, err := b.API.Converse(ctx, in)
		if err != nil {
			return Call{}, classifyBedrock(ctx, err)
		}
		resp = r
		c := Call{}
		if u := r.Usage; u != nil {
			c.PromptTokens, c.OutputTokens, c.TotalTokens = i32(u.InputTokens), i32(u.OutputTokens), i32(u.TotalTokens)
			c.CacheReadTokens, c.CacheWriteTokens = i32(u.CacheReadInputTokens), i32(u.CacheWriteInputTokens)
		}
		return c, nil
	})
	if err != nil {
		return err
	}
	if msg, ok := resp.Output.(*types.ConverseOutputMemberMessage); ok {
		for _, block := range msg.Value.Content {
			tu, ok := block.(*types.ContentBlockMemberToolUse)
			if !ok || aws.ToString(tu.Value.Name) != toolName || tu.Value.Input == nil {
				continue
			}
			raw, err := tu.Value.Input.MarshalSmithyDocument()
			if err != nil {
				return fmt.Errorf("%w: %v", ErrNoOutput, err)
			}
			if err := json.Unmarshal(raw, out); err != nil {
				return fmt.Errorf("%w: %v", ErrNoOutput, err)
			}
			return nil
		}
	}
	return fmt.Errorf("%w (stopReason=%s)", ErrNoOutput, resp.StopReason)
}

// EmbedDocuments delegates to the embedder.
func (b *Bedrock) EmbedDocuments(ctx context.Context, texts []string) ([][]float32, error) {
	return b.Embedder.EmbedDocuments(ctx, texts)
}

// EmbedQuery delegates to the embedder.
func (b *Bedrock) EmbedQuery(ctx context.Context, q string) ([]float32, error) {
	return b.Embedder.EmbedQuery(ctx, q)
}
