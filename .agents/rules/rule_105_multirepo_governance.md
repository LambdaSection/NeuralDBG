---
name: rule-105-multirepo-governance
description: 'RULE 105: Multi-Repo & Monorepo Governance — MANDATORY'
trigger: always
scope: company
priority: 2
status: active
---

<!-- Generated from rules/rule_105_multirepo_governance.md — DO NOT EDIT. scope=company priority=2 status=active -->

# RULE 105: Multi-Repo & Monorepo Governance — MANDATORY
## Écosystème
- Workspace: ~/Documents/DEMETER.code-workspace
- Repos liés (owner = role):
- DevDemeterDAO (EXTERNAL per R87 — Demeter-Financial-Labs/) — hub interfaces
- Constant_Yield (EXTERNAL) — consumer of IVeDummy
- XP_Farming_System (EXTERNAL) — consumer of IProductReporter
- GALT-Flatcoin-Concept (EXTERNAL) — future consumer of IStabilityEngine
- Coordination: voir ECOSYSTEM_MAP.md et COMPATIBILITY_MATRIX.md
### 5. Issue Tracking (R104 extension)
Cross-repo issues MUST be prefixed with `[CROSS]` and link every repo affected:
## [CROSS] Phase 0.5 — Centraliser IVeDummy.sol
Projets : DevDemeterDAO (hub) / Constant_Yield / XP_Farming_System
Coordination requise : bump COMPATIBILITY_MATRIX.md + tag sync
### 6. Session Summary (R86 extension)
When ending a session in a member repo, the `SESSION_SUMMARY.md` MUST include
a section:
### Impact écosystème
- Repos impactés : [list]
- Breaking change : [oui/non]
- COMPATIBILITY_MATRIX.md mis à jour : [oui/non]
- Issues cross-repo créées : [liens]
### 7. Sync Rules (R87 + R11 integration)
`sync-rules.ps1` MUST classify every project before sync:
- **OWNED** (`Lemniscate-world/`, `Lemniscate-SHA-256/`, `pbakaus/`):
  sync `AGENTS.md`, `.cursorrules`, `copilot-instructions.md`, `.windsurfrules`,
  `AI_GUIDELINES.md` in full.
... [21 lignes archivees : rules/_details_2026-12-25.md]
At session start in a repo:
IF .gitmodules exists OR *.code-workspace exists OR pnpm-workspace.yaml exists OR
cross-repo imports detected:
ACTIVATE: Mode Multi-Repo
VERIFY: ECOSYSTEM_MAP.md + COMPATIBILITY_MATRIX.md present at hub
IF missing: STOP -> create them before any code change
VERIFY: PLAN.md / ROADMAP.md / DEV_ROADMAP.md contains an "Ecosysteme" section
that references ECOSYSTEM_MAP.md and COMPATIBILITY_MATRIX.md
IF missing: STOP -> add the section before any code change
Before any code change in a shared interface:
READ: consumers list in ECOSYSTEM_MAP.md
WRITE: impact matrix in the issue
BUMP: COMPATIBILITY_MATRIX.md
Before running sync-rules.ps1:
CLASSIFY: every project as OWNED, EXTERNAL, or UNKNOWN (KuroUtils.psm1)
FILTER: EXTERNAL and UNKNOWN projects receive only AGENTS.md (R87)
NEVER sync .cursorrules / copilot-instructions.md / .windsurfrules /
AI_GUIDELINES.md to EXTERNAL or UNKNOWN projects
