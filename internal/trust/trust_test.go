package trust

import "testing"

func TestGate(t *testing.T) {
	user := &ExistingFact{"f1", VerifiedUser}
	cases := []struct {
		name   string
		p      ProposedOp
		target *ExistingFact
		slot   *ExistingFact
		ok     bool
		op     Op
		action string
	}{
		{"add", ProposedOp{Op: OpAdd, Tier: VerifiedUser, Cardinality: "multi"}, nil, nil, true, OpAdd, ""},
		{"no upward overwrite", ProposedOp{Op: OpSupersede, Tier: UntrustedExternal, Cardinality: "single"}, user, nil, false, OpSupersede, BlockedTrust},
		{"slot collision becomes supersede", ProposedOp{Op: OpAdd, Tier: VerifiedUser, Cardinality: "single"}, nil, user, true, OpSupersede, ""},
		{"slot collision from low tier blocked", ProposedOp{Op: OpAdd, Tier: AgentInferred, Cardinality: "single"}, nil, user, false, OpSupersede, BlockedTrust},
		{"hallucinated supersede target still slot-checked", ProposedOp{Op: OpSupersede, Tier: AgentInferred, Cardinality: "single"}, nil, user, false, OpSupersede, BlockedTrust},
		{"supersede missing target -> add", ProposedOp{Op: OpSupersede, Tier: VerifiedUser, Cardinality: "multi"}, nil, nil, true, OpAdd, ""},
		{"untrusted behavioral rule", ProposedOp{Op: OpAdd, Tier: VerifiedSystem, Category: "behavioral_rule"}, nil, nil, false, OpAdd, BlockedInjection},
		{"user behavioral rule", ProposedOp{Op: OpAdd, Tier: VerifiedUser, Category: "behavioral_rule", Cardinality: "multi"}, nil, nil, true, OpAdd, ""},
		{"invalid tier", ProposedOp{Op: OpAdd, Tier: 35}, nil, nil, false, OpAdd, BlockedTrust},
		{"corroborate", ProposedOp{Op: OpCorroborate, Tier: AgentInferred}, user, nil, true, OpCorroborate, ""},
	}
	for _, c := range cases {
		d := Evaluate(c.p, c.target, c.slot)
		if d.Allowed != c.ok || d.Op != c.op || d.AuditAction != c.action {
			t.Errorf("%s: %+v", c.name, d)
		}
	}
}

func TestWeight(t *testing.T) {
	if Weight(10) != 0.9 || Weight(50) < 1.0999 || Weight(50) > 1.1001 {
		t.Fatal(Weight(10), Weight(50))
	}
}
