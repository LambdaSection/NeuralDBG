---
name: rule-131-docs-progressive
description: Documentation propre, vraie, mise a jour dans la meme PR que le code
trigger: always
scope: company
priority: 3
status: active
---

<!-- Generated from rules/rule_131_docs_progressive.md — DO NOT EDIT. scope=company priority=3 status=active -->

# RULE 131: Documentation propre à mise à jour progressive — MANDATORY

## Problem

La documentation dérive quand elle est écrite une fois puis oubliée : le README
annonce des chiffres contredits par les artefacts, des liens pointent vers des
fichiers absents ou privés, la version est dupliquée à trois endroits, et chaque
PR ajoute du comportement sans mettre à jour ce que lit l'utilisateur.
« On mettra la doc à jour plus tard » produit une documentation fausse.

## Rule

La documentation est un livrable du produit, pas une annexe. Elle est **propre**
(vraie, liée aux preuves, sans duplication) et **mise à jour progressivement** :
chaque changement la met à jour dans le même commit/PR.

### 1. Sources de vérité (ne pas dupliquer)

| Document | Rôle | Règle |
|---|---|---|
| `README.md` | vitrine + quickstart | Pas de numéro de version en dur, pas de chiffre non reproductible. Liens vers `docs/` et `CHANGELOG.md`. |
| `CHANGELOG.md` | histoire | Section `[Unreleased]` mise à jour à chaque PR (Keep a Changelog). |
| `docs/README.md` | index documentaire | Toute page ajoutée, renommée ou supprimée y est répercutée. |
| `docs/...` | référence, guides, architecture | Une page = un sujet. |
| `pyproject.toml` / `__version__` / `CHANGELOG.md` | version | Une seule valeur de version, vérifiée par test/CI (R91). |
| Code + artefacts (`*.json`, tests, commandes) | preuve | Un chiffre ou une affirmation en doc cite l'artefact ou la commande qui permet de le vérifier. |

### 2. Mise à jour progressive obligatoire (Definition of Done)

Pour chaque changement (feature, fix, API, config, perf, structure), dans le
même commit/PR :

1. `README.md` si le changement est visible de l'utilisateur (usage, install,
   API, intégration, limite).
2. Entrée dans `CHANGELOG.md` sous `[Unreleased]`.
3. Page `docs/...` concernée mise à jour (ou créée).
4. `docs/README.md` mis à jour si une page est ajoutée, renommée ou supprimée.
5. Vérification des liens : tout lien ou image relatif existe dans le dépôt et
   est suivi par git ; aucun lien vers un fichier privé/ignoré (R76/R106) ni
   vers une branche non mergée.

Un travail sans ces mises à jour n'est pas terminé — le merge est refusé.

### 3. Règles de véracité

- Chaque affirmation est vérifiable : commande exécutable, test, fichier suivi.
  Un chiffre sans artefact lié est retiré.
- Ne pas recopier un résultat d'une branche non mergée ou d'un run local non
  committé.
- Marquer explicitement ce qui est retiré ou obsolète au lieu de laisser une
  affirmation périmée (traçabilité R116).
- Pas de section « Latest vX » codée en dur dans le README : la version est
  dans `CHANGELOG.md`, le badge PyPI et `pyproject.toml`.
- Pas de « TODO », « TBD », « à venir » dans la documentation publiée.

### 4. Vérification automatisée

Chaque projet avec documentation publique fournit un test
(ex. `tests/unit/test_docs_consistency.py`) vérifiant :

- les liens et images relatifs du README et de `docs/README.md` existent ;
- version `pyproject.toml` == `__version__` == entrée `## [x.y.z]` de `CHANGELOG.md` ;
- `## [Unreleased]` est présent dans `CHANGELOG.md` ;
- aucun lien vers un fichier ignoré ou privé.

Le test tourne en CI (R115). Un échec bloque le merge.

### 5. Rythme

- Petites mises à jour au fil de l'eau (chaque PR), pas de réécriture de fin de
  session.
- Revue doc mensuelle (R90) : relire README + index, supprimer les sections
  obsolètes, vérifier les liens externes.
- Toute réécriture majeure du README part d'un audit des faits (version, API,
  artefacts, liens) avant rédaction.

## Verification

- [ ] `README.md` ne contient pas de version en dur ni de chiffre sans artefact lié.
- [ ] `CHANGELOG.md` contient `## [Unreleased]` avec l'entrée du changement.
- [ ] Liens et images relatifs de README et `docs/README.md` valides et suivis.
- [ ] Aucun lien vers fichier ignoré/privé ou branche non mergée.
- [ ] Test de cohérence doc vert en CI.
- [ ] `docs/README.md` reflète la liste réelle des pages.

## References

- R76 / R101 : fichiers protégés privés
- R106 : PLAN privé / ROADMAP public
- R116 : regression guards — la preuve empêche un chiffre non vérifié
- R118 : clarté permanente
- R91 : hardened versioning
- R115 : validation pipeline

---

**Créée**: 2026-12-28
**Source**: demande utilisateur — « documentation propre avec mises à jour progressives obligatoires ».
**Applies to**: tous les projets.
**Enforcement**: MANDATORY — mise à jour dans le même commit/PR + test de cohérence doc en CI.
