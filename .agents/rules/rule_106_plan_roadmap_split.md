---
name: rule-106-plan-roadmap-split
description: 'RULE 106: Private Plan + Public Roadmap Split — MANDATORY'
trigger: always
scope: company
priority: 2
status: active
---

<!-- Generated from rules/rule_106_plan_roadmap_split.md — DO NOT EDIT. scope=company priority=2 status=active -->

# RULE 106: Private Plan + Public Roadmap Split — MANDATORY
## What Goes Where
Content | PLAN.md (private) | ROADMAP.md (public)
--------- | ------------------- | ---------------------
Vision | Yes | Yes (trimmed)
Honest status ("launch failed") | Yes | No
Metrics (stars, downloads) | Yes | No
Failure assessments | Yes | No
Competitor weaknesses | Yes | No
Version roadmap | Yes | Yes (clean)
Install/quickstart | Yes | Yes
Internal contacts | Yes | No
Architecture diagram | Yes | Yes (public-friendly)
Bug catalog status | Yes | High-level only
## Process
### At project creation:
1. Create PLAN.md with full internal detail
2. Add PLAN.md to .gitignore
3. Create ROADMAP.md with public-friendly content
4. Commit ROADMAP.md to the repo
### During development:
1. Update PLAN.md after every session (honest status)
2. Update ROADMAP.md when milestones are reached (clean summary)
3. NEVER copy sensitive content from PLAN.md to ROADMAP.md
### At session start (R100 integration):
1. Read PLAN.md for internal context
2. Verify PLAN.md is in .gitignore
3. Read ROADMAP.md to understand public-facing state
## Verification
At project start:
  IF PLAN.md exists AND is NOT in .gitignore:
    VIOLATION: Private plan is tracked
    ACTION: git rm --cached PLAN.md && add to .gitignore
  IF ROADMAP.md does not exist:
    VIOLATION: No public roadmap
    ACTION: Create ROADMAP.md from PLAN.md (remove sensitive content)
... [8 lignes archivees : rules/_details_2026-12-25.md]
