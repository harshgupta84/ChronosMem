-- audit action TRUST_DOWNGRADE (fact tier lowered after a higher-tier source was unlearned)

-- +goose Up
ALTER TABLE memory_audit_log DROP CONSTRAINT memory_audit_log_action_check;
ALTER TABLE memory_audit_log ADD CONSTRAINT memory_audit_log_action_check
    CHECK (action IN ('ADD', 'SUPERSEDE', 'CORROBORATE', 'BLOCKED_TRUST', 'BLOCKED_INJECTION', 'UNLEARN', 'ROLLBACK_REACTIVATE', 'TRUST_DOWNGRADE'));

-- +goose Down
DELETE FROM memory_audit_log WHERE action = 'TRUST_DOWNGRADE';
ALTER TABLE memory_audit_log DROP CONSTRAINT memory_audit_log_action_check;
ALTER TABLE memory_audit_log ADD CONSTRAINT memory_audit_log_action_check
    CHECK (action IN ('ADD', 'SUPERSEDE', 'CORROBORATE', 'BLOCKED_TRUST', 'BLOCKED_INJECTION', 'UNLEARN', 'ROLLBACK_REACTIVATE'));
