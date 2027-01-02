# Index de scission du dépôt

Cet espace de travail a été **divisé en deux dépôts Git indépendants** dans `/home/agent/workspace/`. L'ancienne description du dépôt a été supprimée.

## Les deux dépôts

| Dépôt | Périmètre | Documents clés |
|---|---|---|
| **[`Rtvem/rsi-lora-posttraining`](https://github.com/Rtvem/rsi-lora-posttraining)** | **Amélioration auto-récurrente (RSI), post-entraînement LoRA & fusion d'adaptateurs LoRA** — fusion blanchie par Fisher & `HC-FMerge`, `consensus_fisher_svd`, `LoRA+`/`rsLoRA`, paradoxe de la perplexité, arrêt de Goodhart & ancre amortie, RLVR asynchrone Halo 1.3.0 & `DOP-GRPO`, Pass@$K$ corrélé & phase tricritique, STaR sous délai, lois à deux régimes Wake–Sleep, `COSTAR-SI`, vérification minimax hétérogène, toutes les expériences `Qwen3.5-9B` / `Qwen4-35B` (22 carnets) / `darwin_code_evo` / `Mistral 5 Nano`, oracles binaires et `data/train/` (`8 933` exemples vérifiés). | [`main.tex`](https://github.com/Rtvem/rsi-lora-posttraining/blob/main/main.tex) · [`PAPER_FULL.md`](https://github.com/Rtvem/rsi-lora-posttraining/blob/main/PAPER_FULL.md) · [`README.md`](https://github.com/Rtvem/rsi-lora-posttraining/blob/main/README.md) · [`README_FR.md`](https://github.com/Rtvem/rsi-lora-posttraining/blob/main/README_FR.md) |
| **[`Rtvem/lora-memory-packing`](https://github.com/Rtvem/lora-memory-packing)** | **Empaquetage de la mémoire utilisateur, des discussions et du contexte en adaptateurs LoRA (économies de cache KV & mémoire)** — `TurnLoRA` (issu de `turnlora-v0.1` : adaptateurs exacts rang 2 de `4,6 Ko – 7,2 Ko`, transfert contextuel rang 1 à norme de Frobenius minimale, pilote cache KV `36,04 Mo` vs. SVD rang 8 `21,75 Mo` vs. slot LoRA `4,67 Ko`), `CONVERSE-CL` Bilinear-LoRA à 3 niveaux (`slow`/`fast`/`user`, porte de vérité de Ville/MDL, `FG-CSD`, consolidation Fisher markovienne), capacité associative Wake–Sleep (Bessel–Jensen) et compression Fisher-Eckart–Young de rang $r$ à latence nulle. | [`main.tex`](https://github.com/Rtvem/lora-memory-packing/blob/main/main.tex) · [`PAPER_FULL.md`](https://github.com/Rtvem/lora-memory-packing/blob/main/PAPER_FULL.md) · [`README.md`](https://github.com/Rtvem/lora-memory-packing/blob/main/README.md) · [`README_FR.md`](https://github.com/Rtvem/lora-memory-packing/blob/main/README_FR.md) |

## Traçabilité complète des théorèmes (zéro oubli)

- **Tous les théorèmes et toutes les expériences** sont conservés dans les deux dépôts, avec des résumés croisés en annexe (`rsi-lora-posttraining` Annexe C et `lora-memory-packing` Annexe B) et les 12 résultats antérieurs/classiques consignés dans l'Annexe B de `rsi-lora-posttraining`.
- **Aucune branche locale existante n'a été supprimée :** `main`, `audit/cleanup` et `turnlora-v0.1` restent intactes ici.

## Caches locaux conservés sur place

Pour éviter de dupliquer des caches lourds ou d'exposer le coffre-fort privé d'évaluation, les dossiers suivants restent intacts ici :
- `verifiers/` (`7,8 Go`, cache Lean 4 / Mathlib précompilé)
- `data/benchmarks_holdout/` (coffre-fort privé ignoré par Git, `4 338` éléments)

---

*For the English index, see [`README.md`](README.md).*
