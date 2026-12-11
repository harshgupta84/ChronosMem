-- audit action TRUST_DOWNGRADE (fact tier lowered after a higher-tier source was unlearned)

ALTER TABLE memory_audit_log DROP CONSTRAINT memory_audit_log_action_check;
ALTER TABLE memory_audit_log ADD CONSTRAINT memory_audit_log_action_check
    CHECK (action IN ('ADD', 'SUPERSEDE', 'CORROBORATE', 'BLOCKED_TRUST', 'BLOCKED_INJECTION', 'UNLEARN', 'ROLLBACK_REACTIVATE', 'TRUST_DOWNGRADE'));
