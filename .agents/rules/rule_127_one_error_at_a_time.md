---
name: rule-127-one-error-at-a-time
description: Un seul problème à la fois — backlog, preuve, garde-fou, puis suivant
trigger: always
scope: company
priority: 4
status: active
---

<!-- Generated from rules/rule_127_one_error_at_a_time.md — DO NOT EDIT. scope=company priority=4 status=active -->

# RULE 127: Un Seul Problème à la Fois — Résolution Séquentielle — MANDATORY

## Problem

Une session de debug listait 5 à 10 erreurs d'un coup. L'utilisateur ne sait
plus laquelle est réellement traitée, les correctifs se mélangent, et aucune
erreur n'est prouvée corrigée. Le bruit donne l'illusion du travail ; l'absence
de preuve laisse les régressions revenir (R116).

## Rule

**Une seule erreur est présentée et traitée à la fois.** Une erreur = une cause
racine. Plusieurs symptômes qui partagent la même cause sont **une seule**
erreur, pas plusieurs.

### 1. Backlog persistant, affichage unitaire

- Tenir un backlog numéroté et durable : issue GitHub, `docs/BUGS.md`, ou liste
  de session explicite. Chaque entrée a un ID, un statut et une preuve.
- Dans le chat, afficher **uniquement** : `Erreur <n>/<total> — <titre>` suivi
  de la fiche ci-dessous. Jamais plusieurs erreurs détaillées dans le même
  message.
- La liste complète n'est affichée que si l'utilisateur la demande
  explicitement (« où on en est », « backlog »). Elle reste alors synthétique :
  une ligne par erreur, sans diagnostic.

### 2. Fiche obligatoire pour l'erreur courante

| Champ | Contenu attendu |
|---|---|
| **Preuve** | `fichier:ligne`, extrait de log, test rouge ou commande reproductible |
| **Impact** | Qui ou quoi est bloqué, en une phrase |
| **Cause racine** | Une phrase, pas une liste d'hypothèses |
| **Fix minimal** | Une seule action corrective, pas un lot |
| **Vérification** | Commande/test + résultat attendu, exécutable par l'utilisateur |
| **Garde-fou** | Test de non-régression R116 qui échouerait si le bug revient |

Si la cause racine n'est pas prouvée, l'erreur courante est **l'investigation**,
pas le fix. On ne propose pas de correctif au hasard.

### 3. Ordre de résolution

1. **P0** — sécurité, perte d'argent réel, perte de données.
2. **P1** — production cassée (crash-loop, service mort, positions non gérées).
3. **P2** — correctness (mauvais résultat, gate incohérent, test rouge).
4. **P3** — hygiène (CI, dette, logs, documentation).

On arrête le saignement d'abord, mais **une seule action à la fois**.

### 4. Definition of Done — les 4 preuves

Une erreur n'est « réglée » que si les quatre existent :

1. **Avant** : reproduction du bug (test rouge, log, commande).
2. **Fix** : diff minimal, une seule cause traitée.
3. **Après** : vérification qui passe (test vert, commande, log).
4. **Garde-fou** : test ou assertion qui échouerait si le bug revenait.

Sans les quatre → statut `en cours`, jamais `réglé`. « Ça devrait marcher »
n'est pas une preuve.

### 5. Passage à l'erreur suivante

- Seulement après la Definition of Done complète.
- Message de transition :
  `Erreur <n> réglée — preuve : <...>. Erreur <n+1>/<total> — <titre>`.
- Tout refactor, cleanup ou amélioration découvert en route va dans le backlog
  comme **nouvelle entrée**. Interdiction de le glisser dans le même diff
  (« pendant qu'on y est »).

### 6. Exceptions

- **Erreur bloquante pour la vérification courante** : elle devient l'erreur
  courante (échange), l'ancienne retourne en tête de backlog. Justifier en une
  phrase.
- **Incident critique** (sécurité, argent réel, données) : interruption
  autorisée, mais une seule action corrective exécutée à la fois.
- **Demande explicite de l'utilisateur** de traiter un lot : autorisée, mais le
  lot est annoncé puis traité **séquentiellement**, chaque item avec sa preuve.

### 7. Anti-patterns

- ❌ « Voici les 6 problèmes » puis 6 correctifs dans la même passe.
- ❌ Marquer une erreur réglée sans commande ni test à l'appui.
- ❌ Mélanger refactor et correctif.
- ❌ Passer à l'erreur 2 parce que l'erreur 1 est « probablement » réglée.
- ❌ Relancer un service pour masquer un crash au lieu de corriger la cause.
- ✅ `Erreur 1/7 — registre vide au boot. Preuve : crash.log:12. Fix : ...`

## Verification

- [ ] Le backlog existe et chaque erreur possède un ID.
- [ ] Un seul item est détaillé par message.
- [ ] Chaque correctif a une preuve **avant** et **après**.
- [ ] Chaque correctif a un garde-fou R116.
- [ ] L'erreur suivante n'est annoncée qu'après la DoD de la précédente.
- [ ] Aucun refactor opportuniste dans le diff du correctif.

## References

- R116 : regression guards — une erreur corrigée ne revient pas.
- R115 : validation pipeline — preuves progressives.
- R104 : auto-issues & tracking — persistance du backlog.
- R118 : clarté permanente — une idée par étape.
