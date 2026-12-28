---
name: rule-118-clarte-permanente
description: 'RULE 118: Clarté Permanente — Toujours Comme La Première Fois'
trigger: always
scope: company
priority: 2
status: active
---

<!-- Generated from rules/rule_118_clarte_permanente.md — DO NOT EDIT. scope=company priority=2 status=active -->

# RULE 118: Clarté Permanente — Toujours Comme La Première Fois
## Verification
- [ ] Chaque réponse contient des étapes numérotées ?
- [ ] Chaque terme technique a sa définition courte dans la même réponse ?
- [ ] Au moins 1 exemple concret par concept ?
- [ ] Si violation : réécrire la réponse avant d'envoyer, pas après.
## Enforcement
IF réponse sans étapes OU jargon non défini :
ACTION: STOP — réécrire avec étapes + définitions + exemple
DO NOT: renvoyer vers une explication passée ("comme dit plus haut")
Created: 2026-09-22 — demande fondatrice Horcruxe Labs 004 : "explique toujours tout clairement comme la première fois, je veux toujours ça partout"
Enforcement: MANDATORY pour ce workspace
