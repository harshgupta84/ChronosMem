// Package auth resolves API keys to principals. This is the TODO(auth) of the Python
// service: tenant, agent and the caller's trust ceiling now come from the authenticated
// credential, never from the request body (Plan.md 6.1, invariant 1).
//
// A key is bound to one tenant and one agent, carries a maximum trust tier, a set of
// scopes (read, write, delete, admin) and optionally a pinned end user. Only a SHA-256 of
// the key is stored. Lookups are cached briefly in memory so the hot path does not pay a
// database round trip per request; a revoked key stops working within CacheTTL.
package auth

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"errors"
	"fmt"
	"log/slog"
	"strings"
	"sync"
	"time"

	"github.com/jackc/pgx/v5"
	"github.com/jackc/pgx/v5/pgxpool"

	"github.com/harshgupta84/chronosmem/internal/trust"
)

// Scopes.
const (
	ScopeRead   = "read"
	ScopeWrite  = "write"
	ScopeDelete = "delete"
	ScopeAdmin  = "admin"
)

// KeyPrefix starts every key, so leaked keys are easy to recognise and scan for.
const KeyPrefix = "cmk_"

// CacheTTL bounds how long a revoked key may keep working on one API instance.
const CacheTTL = 30 * time.Second

var (
	ErrUnauthenticated = errors.New("missing or invalid API key")
	ErrForbidden       = errors.New("forbidden")
)

// Principal is the authenticated caller.
type Principal struct {
	KeyID    string
	Name     string
	TenantID string
	AgentID  string
	UserID   string // pinned end user; "" = any user of the tenant
	MaxTier  trust.Tier
	Scopes   []string
}

// Can reports whether the key holds scope (admin implies all).
func (p *Principal) Can(scope string) bool {
	for _, s := range p.Scopes {
		if s == scope || s == ScopeAdmin {
			return true
		}
	}
	return false
}

// ResolveUser decides which end user a request acts for. A pinned key may only act for
// its own user; an unpinned key must name one.
func (p *Principal) ResolveUser(requested string) (string, error) {
	requested = strings.TrimSpace(requested)
	if p.UserID != "" {
		if requested != "" && requested != p.UserID {
			return "", fmt.Errorf("%w: this key is limited to one user", ErrForbidden)
		}
		return p.UserID, nil
	}
	if requested == "" {
		return "", errors.New("user_id is required")
	}
	return requested, nil
}

// CheckClaims rejects a request body that names a different tenant or agent than the key.
// (Older clients still send them; a mismatch is a bug or an attack, never silently obeyed.)
func (p *Principal) CheckClaims(tenantID, agentID string) error {
	if tenantID != "" && tenantID != p.TenantID {
		return fmt.Errorf("%w: tenant_id does not match the API key", ErrForbidden)
	}
	if agentID != "" && agentID != p.AgentID {
		return fmt.Errorf("%w: agent_id does not match the API key", ErrForbidden)
	}
	return nil
}

func hash(key string) []byte {
	h := sha256.Sum256([]byte(key))
	return h[:]
}

type cached struct {
	p       *Principal
	expires time.Time
}

// Store authenticates and manages keys.
type Store struct {
	Pool  *pgxpool.Pool
	cache sync.Map // sha256 hex -> cached
	touch sync.Map // key id -> last last_used_at write
}

// NewStore returns a key store.
func NewStore(pool *pgxpool.Pool) *Store { return &Store{Pool: pool} }

// Authenticate resolves a plaintext key.
func (s *Store) Authenticate(ctx context.Context, key string) (*Principal, error) {
	if !strings.HasPrefix(key, KeyPrefix) || len(key) < 20 {
		return nil, ErrUnauthenticated
	}
	h := hash(key)
	ck := string(h)
	if c, ok := s.cache.Load(ck); ok && time.Now().Before(c.(cached).expires) {
		return c.(cached).p, nil
	}
	var p Principal
	var userID *string
	var tier int
	err := s.Pool.QueryRow(ctx, `SELECT id::text, name, tenant_id, agent_id, user_id,
			max_trust_tier, scopes
		FROM api_keys WHERE key_hash = $1 AND revoked_at IS NULL`, h).
		Scan(&p.KeyID, &p.Name, &p.TenantID, &p.AgentID, &userID, &tier, &p.Scopes)
	if errors.Is(err, pgx.ErrNoRows) {
		s.cache.Delete(ck)
		return nil, ErrUnauthenticated
	}
	if err != nil {
		return nil, err
	}
	if userID != nil {
		p.UserID = *userID
	}
	p.MaxTier = trust.Tier(tier)
	s.cache.Store(ck, cached{&p, time.Now().Add(CacheTTL)})
	s.markUsed(p.KeyID)
	return &p, nil
}

// markUsed records last_used_at at most once a minute per key, off the request path.
func (s *Store) markUsed(id string) {
	now := time.Now()
	if last, ok := s.touch.Load(id); ok && now.Sub(last.(time.Time)) < time.Minute {
		return
	}
	s.touch.Store(id, now)
	go func() {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		if _, err := s.Pool.Exec(ctx, `UPDATE api_keys SET last_used_at = NOW() WHERE id = $1::uuid`, id); err != nil {
			slog.Warn("api key last_used_at update failed", "err", err)
		}
	}()
}

// NewKey describes a key to create.
type NewKey struct {
	Name     string
	TenantID string
	AgentID  string
	UserID   string
	MaxTier  trust.Tier
	Scopes   []string
}

// Create stores a new key and returns its plaintext (shown once) and id.
func Create(ctx context.Context, pool *pgxpool.Pool, k NewKey) (string, string, error) {
	if k.TenantID == "" || k.AgentID == "" {
		return "", "", errors.New("tenant and agent are required")
	}
	if !trust.Valid(int(k.MaxTier)) {
		return "", "", fmt.Errorf("invalid max tier %d", k.MaxTier)
	}
	if len(k.Scopes) == 0 {
		k.Scopes = []string{ScopeRead, ScopeWrite}
	}
	buf := make([]byte, 32)
	if _, err := rand.Read(buf); err != nil {
		return "", "", err
	}
	key := KeyPrefix + base64.RawURLEncoding.EncodeToString(buf)
	var userID *string
	if k.UserID != "" {
		userID = &k.UserID
	}
	if k.Name == "" {
		k.Name = k.AgentID
	}
	var id string
	err := pool.QueryRow(ctx, `INSERT INTO api_keys (key_prefix, key_hash, name, tenant_id,
			agent_id, user_id, max_trust_tier, scopes)
		VALUES ($1, $2, $3, $4, $5, $6, $7, $8) RETURNING id::text`,
		key[:12], hash(key), k.Name, k.TenantID, k.AgentID, userID, int(k.MaxTier), k.Scopes).Scan(&id)
	return key, id, err
}

// Revoke disables a key by id or prefix.
func Revoke(ctx context.Context, pool *pgxpool.Pool, idOrPrefix string) (int64, error) {
	tag, err := pool.Exec(ctx, `UPDATE api_keys SET revoked_at = NOW()
		WHERE revoked_at IS NULL AND (id::text = $1 OR key_prefix = $1)`, idOrPrefix)
	return tag.RowsAffected(), err
}

// KeyInfo is a key's metadata (never the key itself).
type KeyInfo struct {
	ID, Prefix, Name, TenantID, AgentID string
	UserID                              *string
	MaxTier                             int
	Scopes                              []string
	CreatedAt                           time.Time
	LastUsedAt, RevokedAt               *time.Time
}

// List returns keys, optionally for one tenant.
func List(ctx context.Context, pool *pgxpool.Pool, tenantID string) ([]KeyInfo, error) {
	rows, err := pool.Query(ctx, `SELECT id::text, key_prefix, name, tenant_id, agent_id, user_id,
			max_trust_tier, scopes, created_at, last_used_at, revoked_at
		FROM api_keys WHERE $1 = '' OR tenant_id = $1 ORDER BY created_at`, tenantID)
	if err != nil {
		return nil, err
	}
	return pgx.CollectRows(rows, func(r pgx.CollectableRow) (KeyInfo, error) {
		var k KeyInfo
		err := r.Scan(&k.ID, &k.Prefix, &k.Name, &k.TenantID, &k.AgentID, &k.UserID, &k.MaxTier,
			&k.Scopes, &k.CreatedAt, &k.LastUsedAt, &k.RevokedAt)
		return k, err
	})
}

// FromHeader extracts a key from "Authorization: Bearer <key>" or "X-API-Key".
func FromHeader(authorization, xAPIKey string) string {
	if v := strings.TrimSpace(xAPIKey); v != "" {
		return v
	}
	if after, ok := strings.CutPrefix(strings.TrimSpace(authorization), "Bearer "); ok {
		return strings.TrimSpace(after)
	}
	return ""
}
