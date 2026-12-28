---
name: rule-85-portfolio-completeness
description: 'RULE 85: Portfolio Completeness Verification — MANDATORY'
trigger: always
scope: company
priority: 2
status: active
---

<!-- Generated from rules/rule_85_portfolio_completeness.md — DO NOT EDIT. scope=company priority=2 status=active -->

# RULE 85: Portfolio Completeness Verification — MANDATORY
## Rule
AI agents MUST verify that Epingle_Projets.md contains ALL lambda-Section projects before declaring a portfolio update complete.
## Verification Steps
### MANDATORY: Pre-Update Scan
ACTION: List all directories in ~/Documents with AGENTS.md or .git
VERIFY: Each directory is either:
  - Listed in Epingle_Projets.md with percentage and description
  - Listed in "Autres Projets En Reflexion" section
  - Explicitly excluded (non-project directories)
ACTION: Perform Ownership & Deep Status Check (R87)
VERIFY: Check git remotes and README markers. Classify as:
... [4 lignes archivees : rules/_details_2026-12-25.md]
### Exclusions Allowed
- .windsurf, .cursor, .vscode, .config
- kuro-rules (master rules repository)
- vcpkg, WindowsPowerShell, MATLAB
- Documents system folders (Adobe, Ableton, etc.)
- Projects explicitly marked as "archived" or "abandoned"
### Required Information Per Project
Each project in Epingle_Projets.md MUST have:
1. Name: Directory name
2. Percentage: 0%, 3-15% (active), 30%+ (advanced), 50%+ (mature)
3. Status: Prototypage, Validation, Actif, Recherche
4. Description: One-line description of what the project does
5. Correct Section: Matched to appropriate lambda-Section
## Enforcement
### When Updating Epingle_Projets.md
AI MUST:
1. Scan ~/Documents for all project directories
2. Compare with current Epingle_Projets.md entries
3. Identify missing projects
4. Read README.md, decision.md, or PLAN.md to determine:
- Project type and section
- Current percentage
- Accurate description
5. Verify Ownership (R87) before adding to any "Owned" section.
6. Add missing projects with complete information and correct ownership classification.
7. Report to user: "Added X projects, identified Y external repositories."
### When User Asks "Tout est à jour ?"
AI MUST:
1. Scan ~/Documents
2. List ALL projects found
3. Compare with Epingle_Projets.md
4. Report: Found / Missing / Needs verification
5. Verify the portfolio HTML is in sync: run generate_portfolio.py and check for changes
6. If portfolio HTML is stale → regenerate and push
5. Propose additions for missing projects
### Compliance Checklist
- [ ] ~/Documents scanned
- [ ] All AGENTS.md directories identified
- [ ] Missing projects listed
- [ ] Each missing project: section determined, % estimated, description written
- [ ] Epingle_Projets.md updated
- [ ] Date updated: 2026-MM-DD
- [ ] Commit with message including added projects
