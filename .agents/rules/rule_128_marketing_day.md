---
name: rule-128-marketing-day
description: 'Marketing Day: one project, one proof, one publication, 3 contacts'
trigger: manual
scope: team
priority: 1
status: active
paths:
- MARKETING_MEMORY/**
- docs/**
---

<!-- Generated from rules/rule_128_marketing_day.md — DO NOT EDIT. scope=team priority=1 status=active -->

# RULE 128: Marketing Day — Un Projet, Une Preuve, Une Publication
## Sélection du projet
Choisir un seul projet actif, avec une avancée réelle démontrable des sept
derniers jours (commit, test, benchmark, capture, prototype). Sans preuve
disponible, le projet n'est pas éligible cette semaine.
Faire tourner les projets : un projet ne prend pas deux séances de suite s'il
n'a pas la plus forte actualité. Source de vérité : Epingle_Projets.md et
TRUTH_DAILY.md — jamais un souvenir ni une estimation.
## Les quatre catégories éditoriales
Catégorie | Contenu | Exemple
--- | --- | ---
Build in public | Ce qui est construit et pourquoi | décision d'architecture, dette assumée
Technical insight | Une idée technique, mathématique ou scientifique expliquée | métrique, garde-fou, benchmark
Product demonstration | Une fonctionnalité en action | capture, démo courte, avant/après
Research & vision | Le problème que le projet cherche à résoudre | hypothèse, protocole, limites
Une séance produit une catégorie. La rotation évite le fil monotone
« changelog » et couvre progressivement les quatre angles.
## Honnêteté de la preuve (non négociable)
- Ne jamais présenter un prototype comme un produit terminé.
- Montrer le travail réel : prototype, recherche, échec documenté, avancée
mesurée. C'est l'identité éditoriale, pas un aveu de faiblesse.
- Chaque chiffre ou capacité vient d'une source vérifiable du dépôt ou de
TRUTH_DAILY.md (R94, R120).
- Zéro promesse de date ou de fonctionnalité future (R62).
- Anonymiser secrets, chemins locaux, emails, données personnelles et alpha
avant publication (R94-v2, R76).
## Diffusion
Publier sur un seul réseau principal par séance (X, Reddit, Discord, HN ou
blog). Le multicanal systématique dilue l'effort et multiplie le risque de spam.
Contacter ensuite trois personnes maximum, choisies pour leur intérêt réel
au problème (pas une liste d'envoi) : message personnalisé, contexte, une
question ouverte. Jamais de DM de masse (R119).
L'humain valide le texte final et poste lui-même quand la plateforme l'exige ;
le pipeline Kuro reste la source des brouillons et du tracking (R120).
## Definition of Done
Une séance n'est terminée que si les quatre preuves existent :
1. Publication en ligne (URL ou capture).
2. Trois contacts envoyés et tracés.
3. docs/tracking/acquisition_tracker.md mis à jour sous 5 min (R99).
4. Session notée dans MARKETING_MEMORY/marketing-day-YYYY-MM-DD-<projet>.md
avec la catégorie et le prochain projet pressenti.
Sans les quatre, statut incomplet — ce n'est pas un Marketing Day.
## Limites
Cette règle est la couche humaine hebdomadaire de visibilité. Elle ne remplace
ni R94/R120 (pipeline quotidien automatisé), ni R119 (aide technique en
public), ni R110 (blog). Elle les alimente en preuves et en retours terrain.
Procédure pas à pas : runbooks/marketing-day.md (75 minutes).
## Verification
- [ ] Un seul projet choisi, justifié par une avancée des sept derniers jours.
- [ ] Une seule catégorie éditoriale pour la séance.
- [ ] Une preuve réelle produite (capture, démo, schéma ou vidéo).
- [ ] Un seul réseau principal et trois contacts personnalisés maximum.
- [ ] Aucun claim non sourcé, aucune promesse future, aucun prototype déguisé.
- [ ] Publication, contacts et tracking R99 tracés.
- [ ] Session sauvegardée dans MARKETING_MEMORY avec le prochain projet.
