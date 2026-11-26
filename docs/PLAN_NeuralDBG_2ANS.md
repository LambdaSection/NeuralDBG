# PLAN_NeuralDBG_2ANS.md — Cap 24 mois (R13b)

> Créé le 2026-11-26. Ce fichier ne remplace pas [PLAN.md](../PLAN.md) :
> PLAN.md décrit le produit, ce cap décrit **où on va et quand on décide d'arrêter**.
> Mesuré : 1 740 commits, vélocité 0,7 commit/semaine, dernier commit 2026-11-08.

## 1. La question à laquelle ce cap répond

NeuralDBG est techniquement solide (PyPI, CI, intégrations W&B/Lightning,
5 chemins de validation) mais a **0 utilisateur externe** et **0 revenu**
après 1 740 commits. Le risque n'est plus la technique : c'est de continuer
à construire sans preuve d'usage.

**Décision du cap : dans 24 mois, NeuralDBG est soit un produit avec des
utilisateurs payants, soit un projet maintenu en mode minimal. Pas entre les deux.**

## 2. Horizon 1 — 0 à 6 mois : première preuve externe

Objectif unique : **3 utilisateurs réels** qui l'ont lancé sur un vrai
entraînement (pas une démo).

| Gate | Mesure | Seuil |
|---|---|---|
| Publication | arXiv soumis (PDF compilé) | 1 soumission |
| Usage | Personnes ayant exécuté `pip install neuraldbg` sur un vrai run | ≥ 3 |
| Retour | Issues/discussions externes qualifiées | ≥ 3 |
| Intégration | W&B ou Lightning callback utilisé par un tiers | ≥ 1 |

Si à 6 mois : 0 utilisateur externe → **arrêt du développement produit**,
passage en maintenance (corrections de bugs uniquement).

## 3. Horizon 2 — 6 à 18 mois : distribution ou arrêt

Objectif : transformer l'usage en revenu. Trois modèles possibles, un seul
à choisir :

1. **Open-core** : package MIT + version team payante (dashboard, historique,
   support) — cible : équipes ML en production.
2. **Support/consulting** : diagnostic de trainings cassés, facturé à la
   mission — cible : PME ML.
3. **Sponsoring/recherche** : grants + intégrations framework — cible :
   laboratoires.

| Gate | Mesure | Seuil |
|---|---|---|
| Revenu | Premier dollar encaissé et enregistré dans `finances.local.json` | ≥ 1 $ |
| Rétention | Utilisateurs actifs à 30 jours | ≥ 3 |
| Coût | Temps passé/semaine | ≤ 5 h (sinon ce n'est pas un produit) |

Si à 18 mois : 0 $ de revenu → **passage en maintenance définitive**,
aucune nouvelle fonctionnalité.

## 4. Horizon 3 — 18 à 24 mois : consolidation ou sortie

- Si revenu ≥ burn du projet : continuer, éventuellement embaucher.
- Si revenu = 0 : archiver proprement (README « maintenance only », issues
  fermées, dernier release taggé), garder le papier et les intégrations.

## 5. Critères d'arrêt (kill criteria)

On arrête **immédiatement** si :

- 6 mois sans utilisateur externe malgré arXiv + annonces.
- Le projet consomme > 10 h/semaine sans revenu ni usage.
- Une dépendance critique casse et la réparation coûte > 2 semaines.

## 6. Ce qu'on refuse

- Ajouter des détecteurs pour battre un benchmark interne.
- Relancer les PR PyTorch (3 zombies, 1 fermée) sans nouveau signal.
- Confondre « ça marche sur mes tests » avec « quelqu'un l'utilise ».

## 7. Revue

Ce cap se relit **tous les 6 mois** (R90) et se met à jour avec des chiffres,
pas des impressions. Prochaine revue : 2027-05-26.
