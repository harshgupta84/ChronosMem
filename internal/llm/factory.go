package llm

import (
	"context"
	"errors"

	"github.com/harshgupta84/chronosmem/internal/config"
)

// New returns the configured client, or nil when the configured providers have no
// credentials (Gemini: no API key). Bedrock uses the standard AWS credential chain,
// resolved on first call.
func New(ctx context.Context, s config.Settings) (Client, error) {
	if s.EmbeddingProvider == "bedrock" && s.LLMProvider != "bedrock" {
		return nil, errors.New("EMBEDDING_PROVIDER=bedrock needs LLM_PROVIDER=bedrock")
	}
	needsGemini := s.LLMProvider != "bedrock" || s.EmbeddingProvider != "bedrock"
	if needsGemini && s.GeminiAPIKey == "" {
		return nil, nil
	}
	gemini := func() *Gemini {
		return NewGemini(s.GeminiAPIKey, s.GeminiModel, s.GeminiEmbeddingModel,
			s.EmbeddingDimensions, s.GeminiMaxAttempts, s.GeminiRPM, s.GeminiEmbedRPM)
	}
	if s.LLMProvider != "bedrock" {
		return gemini(), nil
	}
	api, err := NewBedrockAPI(ctx, s.AWSRegion)
	if err != nil {
		return nil, err
	}
	var embedder Embedder
	if s.EmbeddingProvider == "bedrock" {
		embedder, err = NewTitan(api, s.BedrockEmbeddingModel, s.EmbeddingDimensions,
			s.BedrockEmbedConcurrency, s.BedrockMaxAttempts, s.BedrockEmbedRPM)
		if err != nil {
			return nil, err
		}
	} else {
		embedder = gemini()
	}
	return NewBedrock(api, s.BedrockModel, embedder, s.BedrockMaxTokens, s.BedrockMaxAttempts,
		s.BedrockRPM, s.BedrockPromptCache), nil
}
