# AutoResearch Agent Contracts

These files are reasoning-role contracts for the Agent layer. The
`autoresearch` Skill routes work to them; the Python controller enforces hard
state and evidence gates. Their repository-relative paths and SHA-256 hashes
are frozen into each resolved protocol.

| Contract | Owns |
|---|---|
| `autoresearch-coordinator.md` | lifecycle, gates, handoffs, user authority |
| `grounding-agent.md` | task/data/model analysis and TTR-000 |
| `strategy-agent.md` | one causal hypothesis, manifest, and code |
| `experiment-agent.md` | one managed EXP execution and evidence completeness |
| `diagnostic-agent.md` | result diagnosis, TTR history, stop/continue decision |
| `research-expansion-agent.md` | saturated-space boundary, new family proposals, preregistration |

Monitoring is an operational Skill, not a reasoning Agent. Collaboration entry
is decided by the user policy, Strategy Agent recommendation, measured evidence,
and Python compatibility/budget gates; there is no separate collaboration role.

Agent prose cannot override TaskSpec, BaselineSpec, protocol hashes, compute
budgets, deterministic lifecycle decisions, or completed evidence. A configured
expansion preserves the saturation decision as its trigger; it is not a user
override or reopen.
