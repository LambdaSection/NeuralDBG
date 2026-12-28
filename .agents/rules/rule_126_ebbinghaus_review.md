---
name: rule-126-ebbinghaus-review
description: Revue espacée Ebbinghaus du portfolio — MANDATORY
trigger: always
scope: company
priority: 3
status: active
---

<!-- Generated from rules/rule_126_ebbinghaus_review.md — DO NOT EDIT. scope=company priority=3 status=active -->

# RULE 126: Revue Espacée Ebbinghaus — Mémoire du Portfolio — MANDATORY

## Purpose

Ebbinghaus mesure l'oubli de la **mémoire humaine**, pas l'état d'un dépôt Git.
Le code ne s'oublie pas : ce qui s'oublie, c'est le **modèle mental** de chaque
projet — où il en est, pourquoi une décision a été prise, quelle est la
prochaine action, quel risque couve.

R126 impose une révision espacée de ce modèle mental, avec **rappel actif**
(répondre de mémoire puis vérifier) et mesure du **drift** : l'écart entre ce
que l'on croit et ce qui est réellement. Une revue sans drift n'apprend rien ;
une revue qui détecte un fait périmé est une revue réussie.

Cette règle ne remplace ni R85 (complétude portfolio) ni R86 (surveillance) :
elle mesure la **fraîcheur de la mémoire de l'opérateur**, pas la santé du repo.

## Trigger

- Au début de toute session portfolio, et au début de toute session sur un
  projet dont la revue est due.
- Après toute mise à jour de `Epingle_Projets.md` (R80) — lancer `sync`.
- Après tout `SESSION_SUMMARY` (R82) : la carte du projet doit être mise à jour.
- Chaque jour : la file `due` est la première action de la journée de travail.

## Buckets — ne pas réviser 50 projets de la même façon

`kuro_review.py sync` classe automatiquement chaque projet de l'Épinglé :

| Bucket | Statut Épinglé | Traitement |
|--------|----------------|------------|
| `active` | Actif | SRS complet, intervalles courts, cap 160 j |
| `paused` | En Pause, Prototypage, Validation, Nouveau, Outil, Externe | SRS ralenti (intervalle ×2, cap 180 j) |
| `archive` | Archive | Hors file quotidienne (balayage annuel : 320 j) |
| `fixed` | Tout projet R90 | Cadence mensuelle **prioritaire** sur le SRS, plafond 30 j |

Un projet `paused` qui redevient `Actif` est dû **immédiatement** : sa mémoire
est périmée par définition.

## Courbe — boîtes de Leitner

| Boîte | Délai actif | Délai pause | Délai archive |
|-------|-------------|-------------|---------------|
| 0 | J+1 | J+2 | — |
| 1 | J+3 | J+6 | — |
| 2 | J+7 | J+14 | — |
| 3 | J+16 | J+32 | — |
| 4 | J+35 | J+70 | — |
| 5 | J+75 | J+150 | — |
| 6 | J+160 | J+180 (cap) | — |
| 7 | — | — | J+320 |

Après un **rappel actif**, notation 0-3 :

| Note | Sens | Effet |
|------|------|-------|
| 0 | Blanc | retour boîte 0 (lapse), échéance J+1 |
| 1 | Vague | même boîte, nouvelle échéance |
| 2 | Correct | +1 boîte |
| 3 | Instantané | +2 boîtes (l'intervalle était trop court) |

Une revue R90 est toujours plafonnée à J+30, même si le SRS propose plus loin.

## Séance — 12 minutes, 3 projets maximum

1. `python scripts/kuro_review.py due` → la file du jour (max 3).
2. `python scripts/kuro_review.py card "<projet>"` → la carte.
3. Répondre **de mémoire** aux 4 questions, sans ouvrir le repo :
   - Où en est le projet, factuellement ?
   - Quelle est la prochaine action concrète ?
   - Quelle décision / zone de l'architecture est fragile ?
   - Qu'est-ce qui a changé depuis la dernière revue ?
4. **Puis** vérifier : `git log -1`, dernier `SESSION_SUMMARY`, tests / CI.
5. `python scripts/kuro_review.py grade "<projet>" <0-3> [--drift "fait observé"]`.

Si la file dépasse 8 projets, ce n'est pas un problème de mémoire : il y a trop
de projets marqués `Actif`. Corriger l'Épinglé (R80/R85), pas la cadence.

## Commandes

```bash
python scripts/kuro_review.py sync --apply          # aligne l'état sur l'Épinglé + git
python scripts/kuro_review.py sync --apply --no-git # sans scan des commits
python scripts/kuro_review.py due                   # file du jour (3 max)
python scripts/kuro_review.py due --all --json      # audit complet
python scripts/kuro_review.py card "<projet>"       # carte de rappel actif
python scripts/kuro_review.py grade "<projet>" 2    # replanifie
python scripts/kuro_review.py stats                 # KPI
python scripts/kuro_review.py stats --json          # pour dashboard / weekly_report
python scripts/kuro_review.py digest --post         # Discord si webhook configuré
```

État : `~/.kuro/review_state.json` — cartes : `~/.kuro/review_cards/<projet>.md`.
Écriture atomique ; jamais d'écrasement d'une carte remplie.
Le digest quotidien ne poste que s'il y a des revues dues (ou le lundi).

## KPI — ce que l'on mesure enfin

| KPI | Formule | Cible | Signal d'alerte |
|-----|---------|-------|-----------------|
| **Drift** | revues avec fait contredit / revues | ≤ 20 % | > 40 % : cartes trop narratives, ancrer sur des faits vérifiables |
| **Rétention** | rappels ≥ 2 / rappels | ≥ 80 % | < 60 % : intervalles trop longs ou cartes trop denses |
| **Lapse** | rappels = 0 / rappels | ≤ 20 % | > 40 % : le projet a changé plus vite que la courbe |
| **Couverture actifs** | projets actifs revus / actifs (30 j) | ≥ 80 % | < 50 % : backlog qui pourrit |
| **Couverture globale** | projets éligibles revus / éligibles (30 j) | informatif | très basse : intervalles pause trop longs |
| **Ponctualité** | revues à J+2 max / revues | ≥ 80 % | < 50 % : la file est subie, pas pilotée |
| **Backlog** | dus / éligibles | ≤ 20 % | > 30 % ou > 8 dus : réduire le nombre d'actifs |
| **Commits non revus** | `changed_pending` | ≤ 2 | > 5 : la mémoire est en retard sur le code |

`stats` expose aussi : `never_reviewed`, `overdue_max_days`, intervalle médian
par bucket, top lapses, derniers drifts. Ces variables sont les entrées du
bilan hebdomadaire et du résumé investisseur (R83).

## Comportement obligatoire de l'agent

```
DÉBUT DE SESSION :
1. `python scripts/kuro_review.py sync --apply` si l'Épinglé a changé (R80).
2. `python scripts/kuro_review.py due` — si des revues sont dues, les AFFICHER
   avant de commencer le travail sur un projet.
3. Ne jamais présenter un projet comme "à jour" sans avoir vérifié son échéance.

FIN DE SESSION SUR UN PROJET :
1. Mettre à jour la carte (`~/.kuro/review_cards/<projet>.md`) avec les faits
   vérifiés et la prochaine action.
2. Si une revue était due et a été faite : `grade` avec la note réelle.
3. Ne jamais noter 2 ou 3 sans avoir répondu de mémoire d'abord.
```

## Enforcement

**VIOLATION** : terminer une session portfolio sans afficher les revues dues.
**VIOLATION** : noter une revue sans avoir répondu de mémoire avant de vérifier.
**VIOLATION** : déclarer un drift qui n'a pas été constaté (ou l'inverse).
**VIOLATION** : gonfler la couverture en marquant `Actif` des projets dormants.
**VIOLATION** : `sync --apply` sans relire les orphelins signalés.
**CORRECT** : détecter un fait périmé, le corriger dans l'Épinglé, et le noter
avec `--drift` — c'est le signal que le système fonctionne.

## References

- R80 : `Epingle_Projets.md` auto-update (source de vérité des projets)
- R82 : `SESSION_SUMMARY` (matière première des cartes)
- R85 : complétude portfolio
- R86 : surveillance Kuro
- R90 : livrables mensuels (cadence fixe prioritaire)
- R3.5 : budget temps (12 min/jour, 30 min/semaine)

---

**Créé** : 2026-11-20
**Applique à** : tout le portfolio lambda-Section suivi dans `Epingle_Projets.md`
**Enforcement** : MANDATORY — aucune exception
**Révision** : mettre à jour les buckets si un nouveau statut apparaît dans l'Épinglé
