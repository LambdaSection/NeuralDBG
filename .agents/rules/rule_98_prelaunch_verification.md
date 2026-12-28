---
name: rule-98-prelaunch-verification
description: 'RULE 98: Pre-Launch MVP Verification Protocol'
trigger: always
scope: company
priority: 2
status: active
---

<!-- Generated from rules/rule_98_prelaunch_verification.md — DO NOT EDIT. scope=company priority=2 status=active -->

# RULE 98: Pre-Launch MVP Verification Protocol
## Trigger
Avant tout lancement public (Show HN, Product Hunt, release blog, etc.).
## Objectif
Vérifier que le MVP fait CE QU'IL DIT et pas seulement qu'il s'installe. Un import réussi ne prouve pas que le produit marche.
## Niveaux de vérification
### Niveau 1 — Installation (obligatoire, J-7)
- [ ] pip install {package} dans un venf frais
- [ ] Import réussi : from {package} import {main_class}
- [ ] Version correspond au CHANGELOG
- [ ] Dépendances installées correctement (vérifier torch, psutil, etc.)
### Niveau 2 — Quickstart (obligatoire, J-3)
- [ ] Le quickstart du README peut être copié-collé et s'exécute sans erreur
- [ ] Le quickstart produit un résultat visible (pas juste "pas d'erreur")
- [ ] Si le produit doit détecter des défaillances : tester UN scénario qui échoue volontairement
### Niveau 3 — Tests fonctionnels (obligatoire, J-1)
Exécuter un script qui test LES PROMESSES DU README :
- [ ] Cas normal : le produit fait ce qui est annoncé sur un cas simple
- [ ] Cas d'échec : le produit détecte correctement un problème
- [ ] Export : les formats de sortie (JSON, graph, etc.) sont valides
- [ ] Fallback : les fonctionnalités sans engine propriétaire ne cassent pas
### Niveau 4 — CI & Qualité (obligatoire, J-1)
- [ ] GitHub Actions / CI sont verts
- [ ] Tests unitaires passent (pytest)
- [ ] Badges README (PyPI, license, Python version) sont visibles
- [ ] Aucune issue critique ouverte
### Niveau 5 — Final (jour J, 2h avant)
- [ ] pip install {package} dans un venf FRAIS (pas le même que la veille)
- [ ] Quickstart exécuté une dernière fois
- [ ] URL GitHub accessible
- [ ] README lisible sur mobile
- [ ] License bien affichée
## Script de test minimal (template)
Ce script doit être adapté à chaque projet et exécuté avant lancement :
"""Pre-launch verification script for {PROJECT}."""
import sys
import subprocess
def test_install():
    """Niveau 1"""
    result = subprocess.run(
        [sys.executable, "-m", "pip", "install", "{package}"],
... [24 lignes archivees : rules/_details_2026-12-25.md]
## Fichier de sortie
Les résultats de vérification sont stockés dans docs/verification_report_{VERSION}_{DATE}.md.
