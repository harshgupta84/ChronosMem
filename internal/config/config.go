// Package config reads settings from the environment (and an optional .env file). Names
// match the Python service so existing .env files keep working.
package config

import (
	"bufio"
	"os"
	"strconv"
	"strings"
	"time"
)

// Settings is the whole service configuration.
type Settings struct {
	DatabaseURL string
	HTTPAddr    string

	LLMProvider       string // gemini | bedrock: who does structured generation
	EmbeddingProvider string // gemini | bedrock (Titan V2)

	GeminiAPIKey         string
	GeminiModel          string
	GeminiEmbeddingModel string
	EmbeddingDimensions  int
	GeminiMaxAttempts    int
	GeminiRPM            int
	GeminiEmbedRPM       int

	AWSRegion               string
	BedrockModel            string
	BedrockMaxTokens        int
	BedrockMaxAttempts      int
	BedrockRPM              int
	BedrockPromptCache      bool
	BedrockEmbeddingModel   string
	BedrockEmbedRPM         int
	BedrockEmbedConcurrency int

	// Cold-path worker.
	WorkerConcurrency    int
	WorkerPollInterval   time.Duration
	RepairInterval       time.Duration // periodic embedding repair per tenant (0 = off)
	JobMaxAttempts       int
	ReextractOnFailure   bool // enqueue a background re-extraction when the hot path fails
	RetrievalParallelism int  // concurrent retriever queries per search
}

// Load reads .env (if present, without overriding real env vars) then the environment.
func Load() Settings {
	loadDotEnv(".env")
	return Settings{
		DatabaseURL: normalizeDSN(str("DATABASE_URL", "postgresql://chronos:chronos@localhost:5432/chronosmem")),
		HTTPAddr:    str("HTTP_ADDR", ":8000"),

		LLMProvider:       strings.ToLower(str("LLM_PROVIDER", "gemini")),
		EmbeddingProvider: strings.ToLower(str("EMBEDDING_PROVIDER", "gemini")),

		GeminiAPIKey:         str("GEMINI_API_KEY", ""),
		GeminiModel:          str("GEMINI_MODEL", "gemini-3.5-flash-lite"),
		GeminiEmbeddingModel: str("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"),
		EmbeddingDimensions:  integer("EMBEDDING_DIMENSIONS", 1024),
		GeminiMaxAttempts:    integer("GEMINI_MAX_ATTEMPTS", 5),
		GeminiRPM:            integer("GEMINI_RPM", 0),
		GeminiEmbedRPM:       integer("GEMINI_EMBED_RPM", 0),

		AWSRegion:               str("AWS_REGION", "us-east-1"),
		BedrockModel:            str("BEDROCK_MODEL", "us.amazon.nova-2-lite-v1:0"),
		BedrockMaxTokens:        integer("BEDROCK_MAX_TOKENS", 4096),
		BedrockMaxAttempts:      integer("BEDROCK_MAX_ATTEMPTS", 8),
		BedrockRPM:              integer("BEDROCK_RPM", 0),
		BedrockPromptCache:      boolean("BEDROCK_PROMPT_CACHE", true),
		BedrockEmbeddingModel:   str("BEDROCK_EMBEDDING_MODEL", "amazon.titan-embed-text-v2:0"),
		BedrockEmbedRPM:         integer("BEDROCK_EMBED_RPM", 0),
		BedrockEmbedConcurrency: integer("BEDROCK_EMBED_CONCURRENCY", 4),

		WorkerConcurrency:    integer("WORKER_CONCURRENCY", 4),
		WorkerPollInterval:   duration("WORKER_POLL_INTERVAL", 2*time.Second),
		RepairInterval:       duration("REPAIR_INTERVAL", 15*time.Minute),
		JobMaxAttempts:       integer("JOB_MAX_ATTEMPTS", 5),
		ReextractOnFailure:   boolean("REEXTRACT_ON_FAILURE", true),
		RetrievalParallelism: integer("RETRIEVAL_PARALLELISM", 6),
	}
}

// normalizeDSN accepts SQLAlchemy-style URLs (postgresql+asyncpg://) from the old .env.
func normalizeDSN(s string) string {
	if i := strings.Index(s, "://"); i > 0 {
		scheme := s[:i]
		if j := strings.IndexByte(scheme, '+'); j > 0 {
			return scheme[:j] + s[i:]
		}
	}
	return s
}

func lookup(key string) (string, bool) {
	v, ok := os.LookupEnv(key)
	if !ok {
		v, ok = os.LookupEnv(strings.ToLower(key))
	}
	return strings.TrimSpace(v), ok && strings.TrimSpace(v) != ""
}

func str(key, def string) string {
	if v, ok := lookup(key); ok {
		return v
	}
	return def
}

func integer(key string, def int) int {
	if v, ok := lookup(key); ok {
		if n, err := strconv.Atoi(v); err == nil {
			return n
		}
	}
	return def
}

func boolean(key string, def bool) bool {
	if v, ok := lookup(key); ok {
		if b, err := strconv.ParseBool(v); err == nil {
			return b
		}
	}
	return def
}

func duration(key string, def time.Duration) time.Duration {
	if v, ok := lookup(key); ok {
		if d, err := time.ParseDuration(v); err == nil {
			return d
		}
		if n, err := strconv.Atoi(v); err == nil {
			return time.Duration(n) * time.Second
		}
	}
	return def
}

func loadDotEnv(path string) {
	f, err := os.Open(path)
	if err != nil {
		return
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		k, v, ok := strings.Cut(line, "=")
		if !ok {
			continue
		}
		k, v = strings.TrimSpace(k), strings.Trim(strings.TrimSpace(v), `"'`)
		if _, set := os.LookupEnv(k); !set {
			os.Setenv(k, v)
		}
	}
}
