---
name: rule-96-community-posts
description: 'RULE 96: Community Post Protocol (Reddit + Discord)'
trigger: always
scope: company
priority: 2
status: active
---

<!-- Generated from rules/rule_96_community_posts.md — DO NOT EDIT. scope=company priority=2 status=active -->

# RULE 96: Community Post Protocol (Reddit + Discord)
## Trigger
Lors d'un lancement (Show HN, release, ou milestone public).
## Principes généraux
- Ne JAMAIS poster un lien froid sans contexte
- Toujours cadrer le post comme une question ou un problème, pas une promo
- Toujours répondre aux commentaires dans les 24h
- Jamais de cross-post identique — adapter le ton à chaque plateforme
## Reddit
### Subreddits cibles
Subreddit | Type de post | Tag
--- | --- | ---
r/MachineLearning | Technique, problème/solution | [Discussion] ou [Project]
r/PyTorch | Technique détaillée | [P]
r/rust (si Rust utilisé) | Technique infra | —
r/opensource | Philosophy, contribution | —
### Template de post Reddit
Titre :
[Project] NeuralDBG – Causal root cause analysis for PyTorch training (open source)
Contenu (markdown) :
## Le problème
Quand un training échoue (NaN loss, vanishing gradients), les outils existants (TensorBoard, W&B) montrent *quand* ça arrive mais pas *pourquoi*.
On passe des heures à debugger manuellement des bugs qui sont en fait des patterns silencieux et récurrents.
## Ce qu'on a construit
NeuralDBG analyse les activations, gradients et données pendant le training et répond :
> "La perte a explosé à l'étape 234, origine dans 'layer4.0.conv1' — cause probable : learning rate trop élevé combiné à une activation ReLU en saturation."
... [12 lignes archivees : rules/_details_2026-12-25.md]
### Règles Reddit
- Ne pas poster plus d'1 fois par mois sur le même subreddit
- Ne pas DM les modérateurs
- Si le post est supprimé : ne pas insister, passer au subreddit suivant
- Loguer le résultat dans docs/tracking/acquisition_tracker.md
## Logging
Après chaque post, ajouter une entrée dans docs/tracking/acquisition_tracker.md :
| Plateforme | Audience | Post | Résultat |
|---|---|---|---|
| Reddit r/MachineLearning | Devs ML | Lien vers post | X upvotes, Y commentaires |
| Discord FrancophonIA | Devs FR | Lien vers salon | Z réponses, feedback : ... |
