package ingest

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/jackc/pgx/v5"

	"github.com/harshgupta84/chronosmem/internal/db"
	"github.com/harshgupta84/chronosmem/internal/entities"
	"github.com/harshgupta84/chronosmem/internal/predicates"
	"github.com/harshgupta84/chronosmem/internal/temporal"
	"github.com/harshgupta84/chronosmem/internal/trust"
)

func strp(s string) *string {
	if s == "" {
		return nil
	}
	return &s
}

// apply validates and commits one proposed operation (the caller holds the per-user lock).
// Decision order:
//
//  1. canonical predicate name; cardinality = first stored label (predicates package)
//  2. deterministic validity interval                          (temporal package)
//  3. same value already active -> CORROBORATE, or close it when an end date is reported
//     (closing changes a fact, so it needs tier >= the fact's tier)
//  4. trust gate                                               (trust package)
//  5. a value that ended before it was reported, or that starts before the current one,
//     is history: stored closed, never supersedes the current fact
//  6. insert (+ supersede the current fact when still justified)
func apply(ctx context.Context, tx pgx.Tx, req Request, episodeID string, tier trust.Tier,
	op Operation, vec []float32) (OpOutcome, error) {
	// 1. predicate: canonical name in code; cardinality = first label stored for this user
	name, _ := predicates.CanonicalName(op.Predicate)
	registered, err := registeredCardinality(ctx, tx, req, name)
	if err != nil {
		return OpOutcome{}, err
	}
	resolved := predicates.Resolve(op.Predicate, op.Cardinality, registered)
	if resolved.Name != op.Predicate || resolved.Cardinality != op.Cardinality {
		slog.Info("predicate resolved", "from", op.Predicate+"/"+op.Cardinality,
			"to", resolved.Name+"/"+resolved.Cardinality, "source", resolved.Source)
		op.Predicate, op.Cardinality = resolved.Name, resolved.Cardinality
	}

	// 2. interval (anchored on occurred_at, never NOW())
	loc := req.OccurredAt.Location()
	iv := temporal.FactInterval(temporal.IntervalInput{
		OccurredAt:   req.OccurredAt,
		LLMValidFrom: temporal.ParseLenient(rawString(op.ValidFrom), loc),
		LLMValidTo:   temporal.ParseLenient(rawString(op.ValidTo), loc),
		FromText:     op.ValidFromText, ToText: op.ValidToText, Category: op.FactCategory,
	})
	if iv.Note != "" {
		slog.Warn("interval adjusted", "fact_text", op.FactText, "note", iv.Note)
	}
	validFrom, validTo := iv.ValidFrom, iv.ValidTo
	endedBeforeReport := validTo != nil && !validTo.After(req.OccurredAt)

	// Audit rows for committed writes carry ids only (join via fact_id): copying fact text
	// into the append-only log would resurrect forgotten content after unlearning.
	meta := map[string]any{"predicate": op.Predicate, "cardinality": op.Cardinality,
		"cardinality_source": resolved.Source, "valid_from_source": iv.Source}
	if resolved.Raw != op.Predicate {
		meta["predicate_raw"] = resolved.Raw
	}

	// Look entities up WITHOUT creating them: a write the gate rejects must leave no trace
	// (not even an entity row). They are created only at commit (step 6).
	subjectID, err := findEntity(ctx, tx, req, *op.Subject)
	if err != nil {
		return OpOutcome{}, err
	}
	objectID := ""
	if op.ObjectEntity != nil {
		if objectID, err = findEntity(ctx, tx, req, *op.ObjectEntity); err != nil {
			return OpOutcome{}, err
		}
	}
	literal := ""
	if op.ObjectEntity == nil {
		literal = op.ObjectLiteral
	}

	// 3. same value already active (impossible if subject/object entities don't exist yet)
	var same *factRow
	if subjectID != "" && (objectID != "" || literal != "") {
		if same, err = activeSameValue(ctx, tx, req, subjectID, op.Predicate, objectID, literal); err != nil {
			return OpOutcome{}, err
		}
	}
	if same != nil && !(validTo != nil && !validTo.After(same.ValidFrom)) {
		reason := "same value already active"
		if validTo != nil && op.FactCategory != "event" {
			if tier >= trust.Tier(same.Tier) {
				if _, err := tx.Exec(ctx, `UPDATE facts SET valid_to = $1 WHERE id = $2::uuid`,
					*validTo, same.ID); err != nil {
					return OpOutcome{}, err
				}
				reason = "state ended: valid_to set to " + validTo.Format("2006-01-02")
				meta["closed"] = true
			} else {
				reason = fmt.Sprintf("same value restated; end date ignored (tier %d < %d)", tier, same.Tier)
			}
		}
		if err := provenance(ctx, tx, same.ID, episodeID, op, req.RawContent); err != nil {
			return OpOutcome{}, err
		}
		if err := db.Audit(ctx, tx, req.TenantID, req.UserID, req.AgentID, "CORROBORATE",
			same.ID, episodeID, reason, meta); err != nil {
			return OpOutcome{}, err
		}
		return OpOutcome{"CORROBORATE", op.FactText, strp(same.ID), reason}, nil
	}

	// 4. trust gate. A CORROBORATE whose target holds a DIFFERENT value is not a restatement
	//    (step 3 found none), so it is evaluated as an ADD.
	proposed := trust.Op(op.Op)
	if proposed == trust.OpCorroborate {
		proposed = trust.OpAdd
	}
	var target *trust.ExistingFact
	if op.TargetFactID != "" {
		if target, err = currentFact(ctx, tx, req, op.TargetFactID); err != nil {
			return OpOutcome{}, err
		}
		if target == nil {
			// Hallucinated, or no longer current (a concurrent write superseded it after
			// the candidates were read): never act on a stale target.
			slog.Info("target is not a current fact; ignored", "target", op.TargetFactID)
		}
	}
	var slot *trust.ExistingFact
	if subjectID != "" && op.Cardinality == "single" {
		if slot, err = activeSlot(ctx, tx, req, subjectID, op.Predicate); err != nil {
			return OpOutcome{}, err
		}
	}
	targetID := ""
	if target != nil {
		targetID = target.ID
	}
	decision := trust.Evaluate(trust.ProposedOp{Op: proposed, Tier: tier, Category: op.FactCategory,
		Cardinality: op.Cardinality, TargetFactID: targetID}, target, slot)
	if !decision.Allowed {
		action := decision.AuditAction
		if action == "" {
			action = trust.BlockedTrust
		}
		// Rejected content never entered memory; keeping it is the forensic record.
		m := map[string]any{"rejected_fact_text": op.FactText}
		for k, v := range meta {
			m[k] = v
		}
		if err := db.Audit(ctx, tx, req.TenantID, req.UserID, req.AgentID, action,
			decision.TargetFactID, episodeID, decision.Reason, m); err != nil {
			return OpOutcome{}, err
		}
		return OpOutcome{action, op.FactText, strp(decision.TargetFactID), decision.Reason}, nil
	}
	if decision.Op == trust.OpNoop {
		return OpOutcome{"NOOP", op.FactText, nil, decision.Reason}, nil
	}

	// 5. history never replaces the present
	effective, reason := decision.Op, decision.Reason
	if effective == trust.OpSupersede || effective == trust.OpCorroborate {
		current, err := factByID(ctx, tx, decision.TargetFactID)
		if err != nil {
			return OpOutcome{}, err
		}
		switch {
		case current == nil:
			effective, reason = trust.OpAdd, "target vanished; treated as add"
		case endedBeforeReport:
			effective = trust.OpAdd
			reason = "historical: ended before it was reported; current fact untouched"
		case validFrom.Before(current.ValidFrom):
			effective = trust.OpAdd
			end := current.ValidFrom
			if validTo != nil && validTo.Before(end) {
				end = *validTo
			}
			validTo = &end
			reason = "backdated: starts before current fact; stored as historical, ending " +
				current.ValidFrom.Format("2006-01-02")
		case effective == trust.OpCorroborate:
			effective = trust.OpAdd // unreachable in practice
		}
	}

	// 6. insert (+ supersede). Entities are created only now that the write is accepted.
	if subjectID == "" {
		if subjectID, err = upsertEntity(ctx, tx, req, *op.Subject); err != nil {
			return OpOutcome{}, err
		}
	}
	if op.ObjectEntity != nil && objectID == "" {
		if objectID, err = upsertEntity(ctx, tx, req, *op.ObjectEntity); err != nil {
			return OpOutcome{}, err
		}
	}
	var factID string
	if err := tx.QueryRow(ctx, `INSERT INTO facts (tenant_id, user_id, agent_id, visibility,
			subject_entity_id, predicate, object_entity_id, object_literal, fact_text,
			fact_category, cardinality, trust_tier, confidence, embedding, valid_from, valid_to)
		VALUES ($1, $2, $3, $4, $5::uuid, $6, $7::uuid, $8, $9, $10, $11, $12, $13, $14::vector, $15, $16)
		RETURNING id::text`,
		req.TenantID, req.UserID, req.AgentID, req.Visibility, subjectID, op.Predicate,
		db.Nullable(objectID), db.Nullable(literal), op.FactText, op.FactCategory, op.Cardinality,
		int(tier), *op.Confidence, db.VecLiteral(vec), validFrom, validTo).Scan(&factID); err != nil {
		return OpOutcome{}, err
	}
	if err := provenance(ctx, tx, factID, episodeID, op, req.RawContent); err != nil {
		return OpOutcome{}, err
	}
	if effective == trust.OpSupersede {
		if _, err := tx.Exec(ctx, `UPDATE facts SET valid_to = $1, superseded_at = NOW(),
				superseded_by_id = $2::uuid
			WHERE id = $3::uuid AND tenant_id = $4 AND user_id = $5 AND superseded_at IS NULL`,
			validFrom, factID, decision.TargetFactID, req.TenantID, req.UserID); err != nil {
			return OpOutcome{}, err
		}
		meta["supersedes"] = decision.TargetFactID
	}
	if err := db.Audit(ctx, tx, req.TenantID, req.UserID, req.AgentID, string(effective), factID,
		episodeID, reason, meta); err != nil {
		return OpOutcome{}, err
	}
	return OpOutcome{string(effective), op.FactText, &factID, reason}, nil
}

type factRow struct {
	ID        string
	Tier      int
	ValidFrom time.Time
}

func userArgs(req Request, extra pgx.NamedArgs) pgx.NamedArgs {
	a := pgx.NamedArgs{"tenant_id": req.TenantID, "user_id": req.UserID, "agent_id": req.AgentID}
	for k, v := range extra {
		a[k] = v
	}
	return a
}

func optionalRow(err error) error {
	if errors.Is(err, pgx.ErrNoRows) {
		return nil
	}
	return err
}

// activeSameValue is the active fact with exactly this (subject, predicate, value), if any.
func activeSameValue(ctx context.Context, tx pgx.Tx, req Request, subjectID, predicate,
	objectID, literal string) (*factRow, error) {
	var f factRow
	err := tx.QueryRow(ctx, `SELECT id::text, trust_tier, valid_from FROM facts
		WHERE tenant_id = @tenant_id AND user_id = @user_id AND `+visible+`
		  AND subject_entity_id = CAST(@subject AS uuid) AND predicate = @predicate
		  AND superseded_at IS NULL AND valid_to IS NULL
		  AND (object_entity_id = CAST(@object AS uuid)
		       OR (CAST(@object AS uuid) IS NULL AND lower(object_literal) = lower(@literal::text)))
		ORDER BY valid_from DESC LIMIT 1`,
		userArgs(req, pgx.NamedArgs{"subject": subjectID, "predicate": predicate,
			"object": db.Nullable(objectID), "literal": db.Nullable(literal)})).
		Scan(&f.ID, &f.Tier, &f.ValidFrom)
	if err != nil {
		return nil, optionalRow(err)
	}
	return &f, nil
}

func registeredCardinality(ctx context.Context, tx pgx.Tx, req Request, predicate string) (string, error) {
	var c string
	err := tx.QueryRow(ctx, `SELECT cardinality FROM facts
		WHERE tenant_id = $1 AND user_id = $2 AND predicate = $3
		ORDER BY ingested_at, id LIMIT 1`, req.TenantID, req.UserID, predicate).Scan(&c)
	return c, optionalRow(err)
}

func factByID(ctx context.Context, tx pgx.Tx, id string) (*factRow, error) {
	if id == "" {
		return nil, nil
	}
	var f factRow
	err := tx.QueryRow(ctx, `SELECT id::text, trust_tier, valid_from FROM facts WHERE id = $1::uuid`, id).
		Scan(&f.ID, &f.Tier, &f.ValidFrom)
	if err != nil {
		return nil, optionalRow(err)
	}
	return &f, nil
}

// entityKey: (canonical name, normalized type); the speaker is pinned to user_id / person.
func entityKey(req Request, ref EntityOut) (string, string) {
	if entities.IsSpeaker(ref.Name, req.UserID) {
		return req.UserID, "person"
	}
	return strings.TrimSpace(ref.Name), entities.NormalizeType(ref.Type)
}

// findEntity: existing entity with this name (case-insensitive), any type; prefers the same
// type.
func findEntity(ctx context.Context, tx pgx.Tx, req Request, ref EntityOut) (string, error) {
	name, etype := entityKey(req, ref)
	var id string
	err := tx.QueryRow(ctx, `SELECT id::text FROM entities
		WHERE tenant_id = $1 AND user_id = $2 AND lower(canonical_name) = lower($3)
		ORDER BY (entity_type = $4) DESC, created_at, id LIMIT 1`,
		req.TenantID, req.UserID, name, etype).Scan(&id)
	return id, optionalRow(err)
}

func upsertEntity(ctx context.Context, tx pgx.Tx, req Request, ref EntityOut) (string, error) {
	if id, err := findEntity(ctx, tx, req, ref); err != nil || id != "" {
		return id, err
	}
	name, etype := entityKey(req, ref)
	var id string
	err := tx.QueryRow(ctx, `INSERT INTO entities (tenant_id, user_id, canonical_name, entity_type)
		VALUES ($1, $2, $3, $4)
		ON CONFLICT (tenant_id, user_id, canonical_name, entity_type)
		DO UPDATE SET canonical_name = EXCLUDED.canonical_name
		RETURNING id::text`, req.TenantID, req.UserID, name, etype).Scan(&id)
	return id, err
}

func activeSlot(ctx context.Context, tx pgx.Tx, req Request, subjectID, predicate string) (*trust.ExistingFact, error) {
	var f trust.ExistingFact
	var tier int
	err := tx.QueryRow(ctx, `SELECT id::text, trust_tier FROM facts
		WHERE tenant_id = @tenant_id AND user_id = @user_id AND `+visible+`
		  AND subject_entity_id = CAST(@subject AS uuid) AND predicate = @predicate
		  AND superseded_at IS NULL AND valid_to IS NULL
		ORDER BY valid_from DESC LIMIT 1`,
		userArgs(req, pgx.NamedArgs{"subject": subjectID, "predicate": predicate})).Scan(&f.ID, &tier)
	if err != nil {
		return nil, optionalRow(err)
	}
	f.Tier = trust.Tier(tier)
	return &f, nil
}

func isUUID(s string) bool {
	if len(s) != 36 {
		return false
	}
	for i, c := range s {
		switch i {
		case 8, 13, 18, 23:
			if c != '-' {
				return false
			}
		default:
			if !strings.ContainsRune("0123456789abcdefABCDEF", c) {
				return false
			}
		}
	}
	return true
}

// currentFact: the LLM-named target, only if it is a current fact visible to the caller.
func currentFact(ctx context.Context, tx pgx.Tx, req Request, id string) (*trust.ExistingFact, error) {
	if !isUUID(id) {
		return nil, nil // hallucinated id; the gate degrades the op safely
	}
	var f trust.ExistingFact
	var tier int
	err := tx.QueryRow(ctx, `SELECT id::text, trust_tier FROM facts
		WHERE id = CAST(@id AS uuid) AND tenant_id = @tenant_id AND user_id = @user_id
		  AND `+visible+` AND superseded_at IS NULL AND valid_to IS NULL`,
		userArgs(req, pgx.NamedArgs{"id": id})).Scan(&f.ID, &tier)
	if err != nil {
		return nil, optionalRow(err)
	}
	f.Tier = trust.Tier(tier)
	return &f, nil
}

func provenance(ctx context.Context, tx pgx.Tx, factID, episodeID string, op Operation, raw string) error {
	var start, end *int
	if op.QuoteSnippet != "" {
		if i := strings.Index(raw, op.QuoteSnippet); i >= 0 {
			s := utf8.RuneCountInString(raw[:i]) // character offsets, like the Python service
			e := s + utf8.RuneCountInString(op.QuoteSnippet)
			start, end = &s, &e
		}
	}
	_, err := tx.Exec(ctx, `INSERT INTO fact_provenance (fact_id, episode_id, char_start, char_end, quote_snippet)
		VALUES ($1::uuid, $2::uuid, $3, $4, $5) ON CONFLICT (fact_id, episode_id) DO NOTHING`,
		factID, episodeID, start, end, db.Nullable(op.QuoteSnippet))
	return err
}
