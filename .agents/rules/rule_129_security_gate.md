---
name: rule-129-security-gate
description: 'Security gate: SECURITY_REVIEW.md, zero Critical/High open before launch'
trigger: auto
scope: team
priority: 3
status: active
paths:
- SECURITY_REVIEW.md
- docs/launch*
- docs/verification_report*
- SESSION_SUMMARY.md
---

<!-- Generated from rules/rule_129_security_gate.md — DO NOT EDIT. scope=team priority=3 status=active -->

# RULE 129: Security Gate — Revue Sécurité Avant Lancement
## Rule
Tout projet qui passe en L3, s'expose publiquement ou traite des données
tierces doit produire un SECURITY_REVIEW.md avant le lancement. Un finding
Critical/High ouvert bloque le lancement.
### Déclencheurs (un seul suffit)
- Passage en L3 / lancement public (Show HN, Product Hunt, release, landing
avec inscription).
- Nouvelle surface exposée : auth, paiement, upload, API publique, panneau
admin, webhook.
- Avant de confier des données tierces au produit (pilote, client, RGPD).
### Ce que le gate exige
1. Scope autorisé : URLs, dépôts et environnements listés dans
SECURITY_REVIEW.md, avec le propriétaire qui autorise. Uniquement des
actifs lambda-Section ou une cible sous autorisation écrite (R87). Jamais de
cible tierce, jamais de production sans accord explicite.
2. Méthode : revue défensive par défaut avec les skills Claude-BugHunter
(classes hunt-*, triage-validation, report-writing) sur le code et les
surfaces exposées. Les tests live (ARTEX ou outils) restent limités au scope
déclaré ; chaque finding live porte sa requête/réponse ou sa preuve
fichier:ligne.
3. Minimum couvert : secrets dans le dépôt et les bundles JS, auth &
autorisation (IDOR/BOLA), upload, SSRF, CSRF/CORS, rate-limit
login/reset, dépendances vulnérables, en-têtes de sécurité, fuite de PII.
4. Table de findings : ID, classe, gravité (CVSS/VRT), preuve, statut
(open / fixed / accepted), échéance de remédiation.
5. Sortie : zéro Critical/High open (ou acceptation écrite datée dans le
fichier) ; tout Medium documenté avec un plan.
### Traçabilité
- Epingle_Projets.md : ligne du projet avec Sécurité: YYYY-MM-DD ✅ (ou
⚠️ si un finding accepté reste ouvert).
- SESSION_SUMMARY.md : date de la revue, chemin du SECURITY_REVIEW.md,
nombre de findings par gravité.
- Kuro alerte si un projet est en L3 sans SECURITY_REVIEW.md de moins de
90 jours, ou si un Critical/High reste open.
## Definition of Done
1. Scope et autorisation écrits dans SECURITY_REVIEW.md.
2. Findings prouvés (preuve reproductible ou fichier:ligne).
3. Zéro Critical/High ouvert.
4. Date et statut tracés dans Epingle_Projets.md et SESSION_SUMMARY.md.
Sans les quatre → le lancement reste bloqué, pas « probablement sûr ».
## Limites
- Ce gate n'est pas un audit de conformité (SOC2, ISO 27001, RGPD juridique).
- Il ne remplace ni R98 (le produit fonctionne) ni R2 (la demande existe).
- L'outillage offensif (BugHunter, ARTEX) n'est utilisé que sur des actifs
autorisés ; voir R87 et R76.
- Procédure pas à pas : runbooks/security-gate.md.
## Verification
- [ ] Déclencheur identifié (L3, surface exposée ou données tierces).
- [ ] SECURITY_REVIEW.md existe avec scope, méthode, findings et preuves.
- [ ] Aucun Critical/High open.
- [ ] Revue datée dans Epingle_Projets.md et SESSION_SUMMARY.md.
- [ ] Aucune cible non autorisée touchée.
