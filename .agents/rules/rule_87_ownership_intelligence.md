---
name: rule-87-ownership-intelligence
description: 'RULE 87: Deep Intelligence & Ownership Verification — MANDATORY'
trigger: always
scope: company
priority: 2
status: active
---

<!-- Generated from rules/rule_87_ownership_intelligence.md — DO NOT EDIT. scope=company priority=2 status=active -->

# RULE 87: Deep Intelligence & Ownership Verification — MANDATORY
## Rule
AI agents MUST verify the ownership and operational status of every repository before performing synchronization or reporting progress.
## Verification Protocol
### 1. Ownership Verification (MANDATORY)
Before syncing rules or adding to "Owned" sections in Epingle_Projets.md:
git remote -v
Ownership Signals:
- OWNED: Remotes containing github.com/Lemniscate-world/, github.com/Lemniscate-SHA-256/, or github.com/pbakaus/.
- EXTERNAL: Remotes containing github.com/Demeter-Financial-Labs/ or other external orgs.
- CLARIFY: If no remote or unknown org, ask the user.
Action:
- NEVER run sync-rules.ps1 or similar broad sync tools on EXTERNAL repositories.
- EXTERNAL repositories must be listed in a separate section in Epingle_Projets.md.
### 2. Deep Status & Description Inspection (MANDATORY)
AI MUST read the first 100 lines of README.md for EVERY project entry.
Anti-Hallucination Protocol:
- DO NOT assume a project's purpose from its name (e.g., NeuroDose is NOT for "network deployment", it is for "biohacking").
- DO NOT declare a project ARCHIVED unless explicitly stated in the README or confirm with user.
- VERIFY keywords: ARCHIVED, OBSOLETE, NO LONGER MAINTAINED, Successor:.
- Detect if the repo is a Vault (contains .obsidian/), a Library, or a Template.
### 3. Error Prevention & Hardening
- Projects.txt Validation: Ensure projects.txt ONLY contains OWNED projects.
- Double-Check Audit: When a project is found in ~/Documents but missing in Epingle_Projets.md, perform Ownership Verification BEFORE adding it.
## Enforcement
IF project is EXTERNAL:
  ACTION: Do not sync governance rules (AGENTS.md, etc.)
  ACTION: List in "Projets Tiers / Externes" in Epingle_Projets.md
IF project is ARCHIVED:
  ACTION: Mark as (Archive) in Epingle_Projets.md
  ACTION: Stop active progress tracking (set to fixed percentage)
... [3 lignes archivees : rules/_details_2026-12-25.md]
