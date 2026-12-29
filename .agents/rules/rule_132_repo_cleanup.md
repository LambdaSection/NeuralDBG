---
name: rule-132-repo-cleanup
description: 'Protocole 7 phases de nettoyage de depot : inventaire, matrice, verification,
  rapport'
trigger: always
scope: company
priority: 3
status: active
---

<!-- Generated from rules/rule_132_repo_cleanup.md — DO NOT EDIT. scope=company priority=3 status=active -->

# RULE 132: Nettoyage de dépôt — protocole structuré obligatoire — MANDATORY

## Problem

Répondre « le repo est propre » parce que `git status` est vide est faux : la racine
peut contenir 80 scripts, données et résultats mélangés, des dossiers legacy en
double (`rules/` vs `.agents/rules`), des caches et environnements dupliqués
(`venv/` + `.venv/`), des outputs temporaires, des chemins personnels codés en dur
(`C:\Users\...`) et des fichiers non classés. Un nettoyage improvisé casse les
imports, les workflows et les liens de documentation.

## Rule

Tout nettoyage de dépôt suit le protocole en 7 phases ci-dessous. Aucune phase ne
peut être sautée. Un compte rendu avant/après est obligatoire.

### Phase 1 — Inventaire exhaustif (lecture seule)

Collecter avant de toucher quoi que ce soit :

1. `git status --ignored --short` : suivis modifiés, non suivis, ignorés.
2. Arborescence suivie par dossier (`git ls-files`) et fichiers racine hors standard.
3. Tailles disque des dossiers ignorés (`.venv/`, `venv/`, `artifacts/`, `outputs/`, `mlruns/`, etc.).
4. Doublons et legacy (`rules/` local vs `.agents/rules`, `config/` vs `.github/`).
5. Références croisées : pour chaque fichier déplacé/supprimé, lister tous les
   fichiers qui citent son nom (code, imports, workflows, Makefile, pyproject, docs, tests).
6. État git : branches, stashes, worktrees, fichiers protégés (R76/R101).

### Phase 2 — Matrice de décision

Classer chaque élément dans une seule catégorie :

| Catégorie | Action | Exemple |
|---|---|---|
| `keep-root` | reste à la racine | README, LICENSE, CHANGELOG, CONTRIBUTING, GOVERNANCE, SECURITY, ROADMAP, Makefile, pyproject, requirements, configs |
| `classify` | `git mv` vers un dossier dédié | scripts de validation → `benchmarks/`, recherche → `research/`, données → `data/` |
| `archive` | conserver hors suivi ou dans un dossier dédié | brouillons anciens, prototypes |
| `delete-tracked` | `git rm` après preuve d'absence de référence | dossier legacy dupliqué, fichier généré suivi par erreur |
| `delete-local` | supprimer le dossier ignoré régénérable | caches, `venv/` dupliqué, logs, `mlruns/`, `tensor_cache/` |
| `protect` | ne jamais supprimer | `.venv/`, docs privées protégées, données non régénérables |

Règles de sûreté : jamais de suppression sans inventaire ; jamais `git clean -Xfd`
aveugle ; jamais supprimer `.private/`, `PLAN.md`, `SESSION_SUMMARY.md` ou les
fichiers protégés R76 ; en cas de doute, `archive`.

### Phase 3 — Cible d'arborescence

La racine est une **vitrine minimale** : documents d'entrée, gouvernance, build et
configs. Le reste est classé par rôle, par exemple :

```text
benchmarks/   scripts de validation, stress, fuzzing + benchmarks/results/
research/     génération de données, évolution, reproduction d'articles
data/         jeux de données suivis (data/training/), profils, pointeurs DVC
examples/     démos exécutables, quickstarts, exports d'exemple
scripts/      outillage de maintenance et CI (scripts/manual/ pour le scratch)
docs/         documentation publique et index docs/README.md
tests/        tests unitaires et d'intégration
```

### Phase 4 — Déplacement et mise à jour des références

1. `git mv` uniquement (pas de copier-coller) pour garder l'historique.
2. Mettre à jour TOUTES les références dans le même changement : imports, chemins
   d'I/O, workflows GitHub Actions, Makefile, pyproject, tests, README, docs.
3. Remplacer les chemins personnels codés en dur par des chemins relatifs au dépôt
   (`Path(__file__).resolve().parents[...]`) ou `Path.home()` / variables d'environnement.
4. Les scripts déplacés écrivent leurs résultats dans le dossier cible prévu
   (`benchmarks/results/`), pas dans la racine.
5. Aucune copie dupliquée : une seule source de vérité par fichier.

### Phase 5 — Nettoyage local

Supprimer les caches et artefacts régénérables (`.pytest_cache/`, `.mypy_cache/`,
`.ruff_cache/`, `__pycache__/`, `.coverage`, `htmlcov/`, `dist/`, `*.egg-info/`,
`mlruns/`, `tensor_cache/`, logs `*_output.txt`, environnements dupliqués).
Conserver `.venv/`, les docs privées et les données non régénérables. Lister dans
le rapport final ce qui reste ignoré et pourquoi.

### Phase 6 — Vérification

1. Tests unitaires : `pytest tests/unit -q` (et scripts CI déplacés exécutés).
2. Test de cohérence doc (R131) : `pytest tests/unit/test_docs_consistency.py -q`.
3. Grep des anciens chemins : aucune référence morte (code, workflows, docs).
4. `git status --ignored --short` relu : chaque entrée restante est classée/justifiée.
5. Rapport avant/après : nombre de fichiers racine, dossiers créés/supprimés,
   octets libérés, éléments restants.

### Phase 7 — Traçabilité

- Un changement dédié : branche `chore/...` ou `refactor/...`, PR dédiée.
- Mettre à jour `docs/STRUCTURE.md`, `docs/README.md`, `README.md` si des chemins
  changent, et `CHANGELOG.md` sous `[Unreleased]` (R131).
- Fournir le rapport avant/après dans la PR et la réponse finale.

## Verification

- [ ] Inventaire avant/après produit (suivis, ignorés, tailles).
- [ ] Chaque fichier déplacé a ses références mises à jour.
- [ ] Aucun chemin personnel codé en dur dans les fichiers suivis.
- [ ] Aucun dossier legacy dupliqué.
- [ ] Tests + test de cohérence doc verts.
- [ ] `git status` propre et ignorés restants justifiés.
- [ ] `docs/STRUCTURE.md` et `CHANGELOG.md` à jour.

## References

- R101 / R76 : fichiers protégés et privés
- R115 : pipeline de validation
- R116 : regression guards
- R131 : documentation propre à mise à jour progressive

---

**Créée**: 2026-12-29
**Source**: demande utilisateur — « méthode avancée et structurée pour nettoyer un repo ».
**Applies to**: tous les projets.
**Enforcement**: MANDATORY — protocole en 7 phases + rapport avant/après.
