# 23. Correction de la notation et sélection par vote

## Le défaut

`grade()` exigeait que le texte se termine par `\boxed{n}`, après retrait des seuls espaces et points. Une réponse juste finissant par `\boxed{15}$$` était donc comptée fausse. Cette règle a servi à sélectionner les traces d'entraînement **et** à évaluer les modèles.

## Ce que donnent les textes archivés

Les trois collectes gardent leurs 7 200 textes. Les 900 réponses de référence ont été retrouvées dans MATH public par l'empreinte des questions. L'ancienne règle, rejouée, redonne chaque étiquette archivée.

| Modèle échantillonné | Ancienne règle | Règle réparée | IC 95 % | Au moins 1 succès sur 8 |
|---|---|---|---|---|
| Gelé | 48,5 % | 84,4 % | 80,9–87,7 | 281/300 |
| Après cycle 1 | 75,8 % | 88,4 % | 85,3–91,2 | 289/300 |
| Après cycle 2 | 79,0 % | 88,2 % | 85,3–91,0 | 290/300 |

Les lignes portent sur des problèmes différents. L'essentiel du gain annoncé était un changement de format. L'écart restant, d'environ 4 points, n'est pas établi.

Les évaluations gloutonnes (172/200, 252/300) n'ont pas gardé leurs textes. En supposant que toute réponse arrivée au plafond reste fausse, les maxima sont 163 (gelé) et 178 (R3B) sur 200, puis 270 et 274 sur 300. Le premier jeu laisse donc un gain d'au moins 9 problèmes sur 200, le second ne tranche pas.

## Sélection sans corrigé

On garde la réponse la plus fréquente si elle obtient au moins 5 voix sur 8, sans lire la référence.

- 796 réponses retenues sur 900, dont 788 justes (99,0 %), soit 91,6 % des 860 problèmes résolubles.
- Cycle 1 depuis le modèle gelé : 255 traces par vote, 281 avec corrigé, **253 traces identiques**.

À ce niveau de difficulté, le corrigé apporte donc peu à la sélection. Cela ne prouve ni que l'entraînement améliore le modèle, ni que le vote reste fiable sur des problèmes plus durs. MATH a pu figurer dans le pré-entraînement.

## Le verrou : les problèmes rarement réussis

Autre archive : 50 questions, 16 essais du modèle gelé. La règle des 5 voix est moyennée exactement sur tous les groupes de 8 essais.

| Questions | Justesse par essai | Précision du vote | Part récupérée |
|---|---|---|---|
| AIME 2024 (30) | 36,3 % | 94,3 % (IC 80,5–100) | 50,0 % |
| MATH-500 niveau 5 (15) | 76,3 % | 99,9 % | 73,6 % |
| Réussies au plus une fois sur deux (24) | 14,3 % | 40,6 % (moins d'une sélection attendue) | 3,1 % |

« Part récupérée » compare au nombre de questions exploitables avec corrigé. Le vote remplace le corrigé sur ce que le modèle sait déjà faire. Il ne fournit presque aucun signal là où il pourrait progresser. Il faut y ajouter une autre vérification (exécution de code, preuve formelle), encore non testée.

## Conséquences pour la boucle

1. Refaire l'évaluation gelé contre R3B, textes conservés, plafond 4 096.
2. Lancer un cycle 1 à deux bras depuis le modèle gelé : `sft_reference.jsonl` contre `sft_vote.jsonl`.
3. Choisir des problèmes plus durs, avec une vérification exécutable : avec 84 % de réussite initiale, la marge mesurable est faible.

Reproduction : `regrade_rollouts.py`, `label_free_consensus.py`, `build_cycle1_arms.py`, `vote_by_difficulty.py` et `eval_repaired_grader.py`. Les scripts lisent [MATH public](https://huggingface.co/datasets/nlile/hendrycks-MATH-benchmark/tree/465bcdb36f5962aa3512891498966df785fc3c18).
