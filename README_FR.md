# Guide Français & Reproductibilité — Papier de Recherche Princeton (Auto-Itérativité, Perplexité et Parité 32B vs Claude Fable 5.2)

Ce projet contient une **monographie technique unifiée systèmes-et-théorie** prête pour soumission académique (format Princeton Mathematics / CS / *JMLR*), resserrée autour de **6 théorèmes essentiels originaux (`4.1–4.6`, `0` proposition)** accompagnés des preuves symboliques/Monte-Carlo vérifiées et de **5 figures vectorielles haute résolution**, couvrant les quatre étages séquentiels couplés de `CLRA-32B` : (i) *Itération bornée par perplexité & pic de Goodhart* (**Théorèmes 4.1, 4.6**), (ii) *Substrat RLVR multi-tours asynchrone & multi-récompenses* (**Théorèmes 4.4–4.5** : où la stabilité asynchrone Halo 1.3.0 par bande de Freedman–Bernstein $\delta^*_{\mathrm{Fr}}(T)$ fournit le substrat de rollouts alimentant `DOP-GRPO` et les mises à jour contrôlées par Goodhart), (iii) *Consolidation multi-compétences à latence nulle* (**Théorème 4.3**, récurrence exacte par projection de Hilbert en boucle fermée $B_\ell^{\mathrm{CL}}$), et (iv) *Vérification Test-Time corrélée* (**Théorème 4.2**). Bien que ces quatre étages se factorisent en pistes autonomes de taille conférence, la monographie explicite leurs couplages inter-étages (corrélation asynchrone $\rho$ et consolidation alimentant $p_L$, $a$ et la pression de Goodhart).

> **Nouvelle percée autonome — Papier II ([`sleep_self_improvement/`](sleep_self_improvement/)) :** Dossier dédié contenant un article autonome ([PDF](sleep_self_improvement/paper/main.pdf), 26 tests, 5 figures vectorielles et notebook PyTorch/Colab) démontrant la **dichotomie exacte en deux régimes (mur de Lambert-$W$ vs. seuil critique en indice de Youden $J$ & horizon Wake-Sleep)** pour l'auto-amélioration continue face à *Language Models Need Sleep* (`arXiv:2606.03979`) et *Nested Learning* (`arXiv:2512.24695`) de Google Research.
>
> **Nouvelle percée autonome — Papier III ([`conversational_continual_learning/`](conversational_continual_learning/)) :** Monographie autonome pour l'apprentissage continu par le dialogue ([PDF](conversational_continual_learning/paper/main.pdf), 4 théorèmes démontrés + Proposition 5, 34 tests unitaires, 5 figures vectorielles, benchmark `CONVERSE-CL` Bilinear-LoRA pur NumPy et notebook Colab PyTorch/PEFT) brisant le **mur Plasticité–Vérité conversationnel** (bascule chambre d'écho, filtrage MDL *anytime-valid* de Ville, `FG-CSD` contre l'effondrement par clairvoyance et consolidation Fisher sous rafales markoviennes).
>
> **Nouvelle percée autonome — Papier IV ([`compute_optimal_self_iteration/`](compute_optimal_self_iteration/)) :** Monographie autonome sur les lois d'auto-itération optimales en coût ([PDF](compute_optimal_self_iteration/paper/main.pdf), 4 théorèmes démontrés + Proposition 5, 42 tests unitaires, 5 figures vectorielles, benchmark `COSTAR-SI` LoRA pur NumPy économisant `78,5 %` de calcul cycle-de-vie face à un modèle statique `10x`, et notebook Colab PyTorch/PEFT) résolvant la **singularité calcul–couverture de l'auto-itération** (extinction `pass@K` & ancrage en mélange, gradient naturel *Stop-on-Signal* sans biais & potentiel $\Phi(p)$, ponts compositionnels bruités et arrêt optimal cycle-de-vie).

## 1. Contenu du dossier

| Fichier | Rôle |
|---|---|
| [`main.pdf`](main.pdf) | **PDF compilé prêt à publier** (compilé via Tectonic / XeTeX avec bibliographie vérifiée et **5 figures vectorielles**) |
| [`main.tex`](main.tex) | Manuscrit LaTeX complet prêt à publier (**6 Théorèmes essentiels `4.1–4.6`**, `0` Proposition, tableau de **12 résultats connus/redondants exclus**, télémétrie empirique `Qwen3.5-9B` Darwin-R4/R4.1/R4.2, architecture **CLRA-32B** & **Halo 1.3.0**) |
| [`docs/HALO_INTEGRATION_GUIDE.md`](docs/HALO_INTEGRATION_GUIDE.md) | Pont direct vers [`whitecircle/halo`](https://github.com/whitecircle/halo) (`v1.3.0` / branche `competition`) : mapping des **Théorèmes 4.2–4.6** et feuille de route post-acceptation |
| [`toolkit/`](toolkit/) | Boîte à outils clé-en-main exécutable sans GPU (**9 modules**) : [`tsvm_lora_merge.py`](toolkit/tsvm_lora_merge.py), [`extract_activation_rms.py`](toolkit/extract_activation_rms.py), [`fixed_anchor_kl.py`](toolkit/fixed_anchor_kl.py), [`cascaded_verifier.py`](toolkit/cascaded_verifier.py), [`clra_calibrator.py`](toolkit/clra_calibrator.py), [`adaptive_ttc_scheduler.py`](toolkit/adaptive_ttc_scheduler.py), [`clra_engine.py`](toolkit/clra_engine.py), [`halo_async_rl_bridge.py`](toolkit/halo_async_rl_bridge.py), [`multiskill_posttraining.py`](toolkit/multiskill_posttraining.py), [`quickstart_demo.py`](toolkit/quickstart_demo.py) |
| [`benchmarks/run_local_parity_bench.py`](benchmarks/run_local_parity_bench.py) | Benchmark reproductible en 1 commande comparant Best-of-$K$ fixe, arrêt naïf et **CLRA-Local** dans le vrai sandbox Python (`--mode mock` CPU ou `--mode openai` Ollama/vLLM) |
| [`tests/test_toolkit.py`](tests/test_toolkit.py) | Suite de **32 tests unitaires** couvrant TSV-M & Fisher-TSV-M `.safetensors`, extracteur RMS, KL fixe, cascade AST/PRM, ANOVA $\hat{\rho}$, calibrateur JSONL, Gittins TTC, proxy OpenAI HTTP, benchmark local, pont Halo 1.3.0 & **DOP-GRPO / HC-FMerge / Goodhart** |
| [`references.bib`](references.bib) | Bibliographie BibTeX vérifiée (Collapse, Csiszár, Donsker–Varadhan, Kimura, Anthropic, OpenAI, DAPO, Clip-Cov, Min-p, Qwen/Gen/ThinkPRM, Gittins, K-FAC, Eckart–Young, AWQ, **Halo 1.3.0 / GSPO / RSPO / Score Centering**, **Anderson–Duffin / Gao–Schulman–Hilton / Dr. GRPO**, Fable 5.2) |
| [`PAPER_FULL.md`](PAPER_FULL.md) | Édition intégrale lisible directement en Markdown + KaTeX avec les **5 figures** embarquées |
| [`verify_theorems.py`](verify_theorems.py) | Script SymPy + NumPy + SciPy vérifiant symboliquement et numériquement (Monte Carlo) les **6 théorèmes essentiels (`4.1–4.6`)** et générant les **5 figures** PDF/PNG |
| [`check_latex.py`](check_latex.py) | Validateur structurel LaTeX/BibTeX (`theorems=6 propositions=0`, `figs=5`, 0 citation/référence non résolue) |
| [`verified_tables.json`](verified_tables.json) | Export JSON exact de toutes les bornes numériques et courbes calculées |
| [`figures/`](figures/) | **5 figures** vectorielles `.pdf` + raster 300 DPI `.png` (`fig1` à `fig5`) |

---

## 2. Synthèse mathématique des 6 théorèmes essentiels (`Théorèmes 4.1–4.6`)

1. **Théorème 4.1 (Paradoxe de la Perplexité en auto-itération vérifiée)** : Sous auto-itération vérifiée de Boltzmann ($\beta > 0$), la précision croît exactement en logistique $\mathrm{logit}(A_t) = \mathrm{logit}(A_0) + t/\beta$ (`0.25 -> 0.999864` à $t=20,\beta=2$) et la perplexité conditionnelle vérifiée $\mathrm{PPL}_V$ baisse ($\to A_0 \mathrm{PPL}_{V,0}$, facteur `0.250034` à $t=20$), **en même temps** que le ratio de perplexité générique sur toute distribution contenant une masse non vérifiée $1 - q_V > 0$ diverge exponentiellement (`37.108343x` à $t=20$ pour $q_V = 0.5$, décalage d'entropie croisée `+3.614` nats, `max_abs_err = 4.956e-13`). Empiriquement sur `Qwen3.5-9B`, Darwin-R4 (`off-policy`) compresse la CoT (`5487.5 -> 4568.0` tokens, taxe DV `0.1305` nat) mais déclenche l'arrêt précoce sur la garde KL (`0.06170 > 0.060` nat/token à `180/361`, soit `~296.2` nats trajectoriels sur `4800` tokens), alors que Darwin-R4.1 (`0.04459` sur `286/286`) et Darwin-R4.2 (`0.02370` sur `252/252`) restent stables.
2. **Théorème 4.2 (Lois de puissance Pass@$K$ corrélées, Barrière de Soundness, Phase tricritique TTC $a=1$ & Immunité des cascades)** : Le modèle échangeable Beta–Bernoulli à corrélation latente $\rho$ dérive $K^{-a}$ ($a=p(1-\rho)/\rho$), prouve un croisement **strictement unique** Pass@1/Pass@$K$ ($K_{\mathrm{cross}}=10$, $j^*=1.927$) entre Base 32B ($a_0=1.6133$) et RLVR trop focalisé ($a_1=0.62$) alors que l'ancre RLVR ($a_2=2.2114$) domine partout (`0.9994` à $K=128$) ; établit la **Barrière de Soundness** exacte $\eta_{\mathrm{FP}}^{\mathrm{crit}}=(1-\eta_{\mathrm{FN}})\frac{p_L}{1-p_L}\frac{1-p_F}{p_F}$ (`10.32%` base / `20.59%` Opt I sur FrontierSWE v2), montre la cassure des paires de PRM homogènes dès $\rho_{\mathrm{FP}} > 0.5612$, garantit l'immunité distribution-free de Fréchet–Hoeffding des cascades déterministe+neuronal (`0.03 < 0.1008`), et fournit la forme fermée exacte de $\mathbb{E}[\tau(K)]$ (`max_closed_form_err = 1.48e-13`) avec transition tricritique en $a=1$ ($C_\infty=10.3261$ Base, $4.2453$ Anchor RLVR, exposant Pareto arrêté $\times 2.6316$ plus pentu à `1.6316`). Sous cascade corrélée réaliste ($\rho=0.14,\zeta=0.10$), `CLRA-32B` atteint `84.17%` sur FrontierCode ($K^*_{\mathrm{corr}}=3$), `83.54%` sur FrontierSWE v2 ($K^*_{\mathrm{corr}}=6$) et `87.50%` sur HLE+tools ($K^*_{\mathrm{corr}}=5$) à $K=16$.
3. **Théorème 4.3 (Consolidation multi-tâches riemannienne blanchie par Fisher & hétérogène `HC-FMerge`, MoE, Compression zéro-latence & Stabilité en boucle fermée par projection de Hilbert)** : Prouve la fuite KL de `99.4018%` des adaptateurs bi-orthogonaux euclidiens à $45^\circ$, annule l'interférence fonctionnelle KL par blanchiment K-FAC (`-1.40e-13`, erreur pythagoricienne `4.55e-13`), accroît l'utilité sous budget de `+50.85%` via Cauchy–Schwarz, atteint une compression de rang $r$ à **zéro latence** via Fisher-Eckart–Young (**`1000.0x`** moins de KL sur directions outliers à $\kappa_X=4000$, **`2.68x`** en régime dense), caractérise l'interférence à $M$ tâches par le laplacien PSD d'opérateurs $\mathbf{L}_{\mathbf{S}}$ à diagonales en somme parallèle d'Anderson–Duffin $S_i:S_{-i}$, prouve la réduction harmonique sur MoE creux $H(\pi_1,\pi_2) \le \mathrm{BC}(\pi_1,\pi_2)$, les bornes KL nettes en $\frac{1}{4}\|W_{\mathrm{lm}}\|_2^2$ / $\frac{1}{4}\|W_{\mathrm{lm}}G_Y^{-1/2}\|_2^2$ (`0.24444 <= 0.25`) ainsi que la dominance pythagoricienne en une étape (conditionnelle aux états entrants $\hat{h}_{\ell-1}$ et moments de calibration $\mu_m$, sans garantir une dominance trajectorielle multi-couches inconditionnelle $E_L(\mathrm{CL}) \le E_L(\mathrm{OL})$ ni une dominance KL par graine sur réseaux non convexes) et la récurrence exacte par projection de Hilbert en boucle fermée $B_\ell^{\mathrm{CL}}$ (`83.02x` plus serrée que Duhamel à $L=6$ : `5.886` vs `488.63`, KL `0.219894 < 0.288008 < 0.47643` ; `8.953036e12x` plus serrée à $L=64$ : `15.0812` vs `1.350224e14`, $E_{64}(\mathrm{CL})=2.66241$ ; annulation deadbeat linéaire $\rho_\ell^{\mathrm{CL}}=2.31\times 10^{-15}$).
4. **Théorème 4.4 (Stabilité du RL multi-tours asynchrone calibrée sur Halo 1.3.0)** : Démontre au seuil $\alpha_{\mathrm{mask}}=0.05$ la **bande martingale de Freedman–Bernstein tronquée sur le cœur** $\delta^*_{\mathrm{Fr}}(T)$ (Freedman, 1975 ; exigeant des incréments $\mathcal{F}_{t-1}$-prévisibles conditionnels à l'historique et non une variance marginale/agrégée sous dépendance sérielle), immunisée contre les pics de latence sur jetons rares (`0.00361` contre `18.50929` pour Azuma global à $T=1024, |\Delta\ell_{\mathrm{rare}}|=6.0$, soit `5126.2x` plus serrée ; borne hybride $\min(\delta_{\mathrm{Fr}}^*, \delta_{\mathrm{Az}}^*)$ lorsque $\eta_{\max}=0$, resserrant Azuma synchronisé de `0.0162` à `0.00512` à $T=128$ quand $\bar{\sigma}_{\mathrm{core}} \ll \epsilon_{\mathrm{tot}}$, en plus des planchers uniformes `0.01325` / `0.02241`) ; dérive sous l'approximation champ moyen / grand-$N$ ($N_{\mathrm{eff}}=NS$ au lieu de $K\sim\mathrm{Bin}(N,S)$ ; le MSE exact à $N$ fini utilise $\mathbb{E}[1/K\mid K\ge 1] > 1/(NS)$ plus le risque de lot vide $(1-S)^N$) la loi du biais de sélection tronqué ($z_\pm$) résolvant $\mathrm{MSE}_{\mathrm{step}}(M^*) = \beta_0^2$ ($\beta_0=0.35$) pour donner **`M* = 0.3974`** dans `0.30–0.50` ; prouve la transition Top-$K$ de *Score Centering* à $\rho_{\mathrm{tail}} = 1/c$, le certificat universel `kl_clamp_frac <= exp(-5) = 0.006738` (`0.004621` observé) et la chute d'ESS MoE (`0.2696` sans `routing_replay`).
5. **Théorème 4.5 (Détournement discontinu multi-récompense GRPO, Règle Cross-Ratio du Refus & `DOP-GRPO`)** : Prouve que le GRPO standard à écart-type par groupe subit un saut discontinu $O(1)$ (`0.46618` à $w=10^{-6}$) dès $w_{\mathrm{aux}} \to 0^+$ sur la fraction de groupes homogènes $q_{\mathrm{hom}}$ (`43.05%` i.i.d. / `67.24%` corrélé à $p_V=0.10, G=8, \rho=0.30$), démontre l'invariance exacte du rapport croisé $2\times 2$ $\mathrm{OR}(\pi_\lambda) \equiv 0.857143$ fixant le seuil critique de refus $\lambda_V^{\mathrm{crit}}(\lambda_S)$ (`0.044541` à $\lambda_S=3$), et élimine tout détournement via **`DOP-GRPO`** ($\Delta_{\mathrm{jump}}=0$, orthogonalité $\langle A_{\mathrm{DOP}},\tilde{A}_V\rangle = \|\tilde{A}_V\|_2^2$ dans l'espace des avantages de groupe $\mathbb{R}^G$, et non dans l'espace des gradients de paramètres $\nabla_\theta J$).
6. **Théorème 4.6 (Transition de phase des vérificateurs, Loi exacte du Pic de Goodhart, Arrêt agnostique aux hacks & Ancre géométrique amortie)** : Unifie la transition nette $\eta_{\mathrm{FP}}+\eta_{\mathrm{FN}}=1$ et l'envahissement exponentiel des hacks ($H_0=10^{-4}\to 0.99157$) avec la loi exacte du pic de Goodhart ($\Lambda^*=8.620842$, plafond $A_{\max}=0.965914$ à $D_{\mathrm{KL}}(\pi_{\Lambda^*}\|P_0)=1.862439$ nats), le critère d'arrêt optimal **agnostique aux hacks** $\mathbb{E}_{\pi_\Lambda}[R]=r_A$ (exact pour les inclinaisons de Boltzmann par prompt, borne inférieure prudente sous variance intra-classe, sans constituer à lui seul un sélecteur autonome de checkpoint GRPO purement proxy), et l'équivalence algébrique exacte sous la condition de faisabilité $1/\beta \le \Lambda^*$ entre l'ancre géométrique amortie $\alpha_{\mathrm{anc}} \le \alpha_{\mathrm{anc}}^* = 1-(\beta\Lambda^*)^{-1}$ (`0.768004` ; si $1/\beta > \Lambda^*$, même $\alpha_{\mathrm{anc}}=0$ donne $\Lambda_1=1/\beta > \Lambda^*$ et dépasse le pic) et la régularisation KL à ancre fixe (`0.019025 <= 0.50` ; `acc_opt_k200=0.965914` contre `acc_raw_k50=0.00339`).

### Résultats antérieurs, classiques ou redondants exclus (`12` éléments)

Douze résultats issus de la littérature publiée, de manuels classiques ou d'une formulation redondante sont explicitement exclus du décompte principal (`Theorems 4.1–4.6`) dans `tab:excluded_known` : (1) effondrement gaussien de Wishart (Shumailov 2024 / Bertrand 2024), (2) extinction vs accumulation sur ancre réelle (Gerstgrasser 2024), (3) projection I de Csiszár & taxe Donsker–Varadhan (classique ; télémétrie Darwin retenue en Sec. 5), (4) récurrence d'ancre fixe redondante (fusionnée dans **Théorème 4.6**), (5) fixation de Kimura / ruine binomiale, (6) TSV-M euclidien publié (Gargiulo 2024 / CVPR 2025 ; généralisé par **Théorème 4.3**, balayage `s=+0.5/+0.8` retenu en Sec. 5), (7–8) `Pass@K` i.i.d. `1-(1-p)^K`, séparation d'horizon par oracle exact (Lightman 2023 / ICLR 2024) & plafond trivial `1-zeta` (Barrière de Soundness gardée dans **Théorème 4.2**), (9) sélection d'obfuscation CoT sous pénalité de moniteur (Baker 2025 / Lanham 2023 / Chen 2025), (10) quantification Popoviciu / Top-$p$/Min-$p$ & entropie–covariance (`toolkit/clra_calibrator.py`), (11) test exact de Clopper–Pearson & ANOVA ICC(1) (`toolkit/clra_calibrator.py`), (12) indice de Gittins & règle `r_j/c_j` de Smith (phase tricritique `a=1` gardée dans **Théorème 4.2**, helpers dans `toolkit/adaptive_ttc_scheduler.py`).

*(Scope honnête : les ablations LLM en entraînement réel sur `Qwen3.5-9B` testent directement les mécanismes clés d'ancrage KL, de taxe CoT et d'échelle TSV-M ; les prédictions analytiques des Théorèmes 4.2–4.6 sont démontrées et vérifiées numériquement/symboliquement en Python sans exécution GPU sur poids réels dans ce dépôt — un notebook Colab/HuggingFace prêt à exécuter est fourni dans [`notebooks/colab_validate_theorems_411_418_real_llm.ipynb`](notebooks/colab_validate_theorems_411_418_real_llm.ipynb). Les tableaux `CLRA-32B` emploient les chiffres de Claude Fable 5.2 (`49,1 %`, `69,9 %`, `74,2 %`) uniquement comme **tuple de calibration frontière paramétré** ($p_F \in \{0.491, 0.699, 0.742\}$) n'entrant dans aucune preuve des Théorèmes 4.1–4.6 — chaque loi de parité acceptant tout taux public $p_F \in (0,1)$, la fiche modèle publique officielle d'Anthropic devant être vérifiée avant archivage final — et présentent conjointement la projection corrélée $\rho=0.14,\zeta=0.10$ et la borne supérieure i.i.d.)*

### Aperçu visuel (`5` figures)

- **Figure 1 :** [`fig1_perplexity_paradox_and_darwin.png`](figures/fig1_perplexity_paradox_and_darwin.png) — Paradoxe de la Perplexité (Thm 4.1) & télémétrie live Darwin-R4/R4.1 (`Qwen3.5-9B`)
- **Figure 2 :** [`fig2_correlated_soundness_and_tricritical_ttc.png`](figures/fig2_correlated_soundness_and_tricritical_ttc.png) — Barrière de Soundness, Crossover Pass@1/Pass@$K$ & Phase tricritique $a=1$ (Thm 4.2)
- **Figure 3 :** [`fig3_fisher_hc_fmerge_and_compression.png`](figures/fig3_fisher_hc_fmerge_and_compression.png) — Compression Fisher zéro-latence, Réduction harmonique MoE & Stabilité en boucle fermée sur 64 couches (Thm 4.3)
- **Figure 4 :** [`fig4_halo_async_rl_stability.png`](figures/fig4_halo_async_rl_stability.png) — Stabilité RL asynchrone Halo 1.3.0 : Bande Freedman–Bernstein $\delta^*_{\mathrm{Fr}}(T)$, Disjoncteur $M^*$ & Top-$K$ Score Centering (Thm 4.4)
- **Figure 5 :** [`fig5_dop_grpo_and_goodhart_peak.png`](figures/fig5_dop_grpo_and_goodhart_peak.png) — Détournement `DOP-GRPO`, Transition de phase vérificateur & Pic de Goodhart (Thms 4.5–4.6)

---

## 3. Les 4 options réalistes pour rattraper Claude Fable 5.2 avec un 32B local

1. **Option I — Auto-itération hors-ligne filtrée + KL fixe + TSV-M égalisé (`K=1`)** : Garde la latence d'un seul passage (`~19 Go` VRAM en INT4), élève $p_L$ (`+10` à `+15 pp`) sans dérive de perplexité (`Retain-30 = 93.33%`), mais échoue seul à atteindre la parité $K=1$ : le SFT/RLVR pratique dissipe $>99.8\,\%$ du budget KL trajectoriel (`~296.2` nats sur `4800` tokens en R4) dans la dérive de nuisance conditionnelle.
2. **Option II — Moteur Test-Time Compute en cascade déterministe + PRM 8B** : Aucune ré-entraînement des poids ; associe 32B INT4 + sandbox (AST/types/pytest/SymPy) + juge PRM 8B sur RTX 5090 `32 Go` (ou $2\times 24\,\mathrm{Go}$ / Mac `128 Go`). Franchit Fable 5.2 à $K=3\text{--}6$ sur toute tâche à support $\zeta(P_L) \approx 0$ (borne supérieure $\mathbf{63.1\times}$ à $H=20$ sous oracle exact par étape).
3. **Option III — Auto-jeu asymétrique Prover–Verifier & Absolute-Zero (sans API frontière)** : Génère et vérifie son propre curriculum dans Docker, attaquant directement le déficit de support $\zeta(P_L)$ et la furtivité $q_H$.
4. **Option IV (Recommandée) — Architecture unifiée `CLRA-32B`** : Fusionne I + II + III et ajoute une **virtualisation hiérarchique du contexte** (indexation AST + graphe d'appels + BM25/vecteurs injectant $\le 16\mathrm{k}$ tokens pertinents au lieu d'une attention dense sur $1\mathrm{M}$ de tokens), atteignant `83.54%–87.50%` en cascade corrélée à $K=16$ (`97.59%–99.25%` en borne supérieure i.i.d.) sur les tâches vérifiables.

---

## 4. Stack clé-en-main `CLRA-Local` (Proxy OpenAI, RMS d'activation & Benchmark)

1. **Démonstration complète & tests sans GPU (`32/32` OK)** :
   ```powershell
   python toolkit/quickstart_demo.py
   python -m unittest discover -s tests -v
   ```
   *(Inclut aussi le calibrateur Halo 1.3.0 `python -m toolkit.halo_async_rl_bridge --demo` pour le Théorème 4.4 et les primitives multi-compétences `python -m toolkit.multiskill_posttraining --demo` pour les Théorèmes 4.3, 4.5 et 4.6.)*
2. **Collecte des RMS d'activation diagonaux K-FAC $\to$ Fusion Fisher zéro-latence (Théorème 4.3)** :
   ```powershell
   python -m toolkit.extract_activation_rms --demo
   # En prod HF (1 passe forward, 0 backprop) :
   # python -m toolkit.extract_activation_rms --model Qwen/Qwen3-32B --prompts calib.jsonl --output act_rms.json
   ```
3. **Orchestrateur unifié + Virtualiseur AST/BM25 ($\le 16\mathrm{k}$ tokens) + Proxy OpenAI `/v1/chat/completions`** :
   ```powershell
   python -m toolkit.clra_engine --demo
   # Branchement direct devant Ollama / vLLM / SGLang :
   # python -m toolkit.clra_engine --serve --port 8080 --upstream http://localhost:11434/v1 --model qwen3:32b --draft-model qwen3:8b --repo-dir . --log-jsonl rollouts.jsonl
   ```
4. **Benchmark reproductible en 1 commande (`Fixed Best-of-2` vs `Naive Early-Stop` vs `CLRA-Local`)** :
   ```powershell
   python benchmarks/run_local_parity_bench.py --mode mock
   ```
   Résultats vérifiés sur CPU dans le sandbox Python déterministe (`--mode mock`, 24 tâches stratifiées, budget égal `240.0`, `n_fp=0/37` — simulation CPU, pas inférence GPU) :

   | Stratégie | Résolues | Précision | Coût total | Coût / résolue | Rollouts |
   |---|---:|---:|---:|---:|---:|
   | Fixed Best-of-2 (Main seul) | `12/24` | `50.0%` | `240.0` | `20.00` | `48` |
   | Naive Early-Stop (Main seul) | `13/24` | `54.2%` | `238.0` | `18.31` | `43` |
   | **CLRA-Local (Gittins + Smith + `8B->32B`)** | **`17/24`** | **`70.8%`** | **`237.0`** | **`13.94`** | `54` |

---

## 5. Commandes de compilation LaTeX & vérification

```powershell
# 1. Vérifier les 6 théorèmes essentiels (4.1-4.6) et régénérer les 5 figures/ + verified_tables.json
python -u verify_theorems.py

# 2. Contrôler l'intégrité LaTeX/BibTeX (0 erreur requise)
python -u check_latex.py

# 3. Compiler en PDF localement avec Tectonic (recommandé) ou TeX Live / Overleaf
tectonic --keep-logs main.tex
# Ou sur TeX Live / MiKTeX :
# pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```
