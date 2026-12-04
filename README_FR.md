# Guide Français & Reproductibilité — Papier de Recherche Princeton (Auto-Itérativité, Perplexité et Parité 32B vs Claude Fable 5.2)

Ce projet contient un article complet prêt pour soumission académique (format Princeton Mathematics / CS / *JMLR*), accompagné des preuves symboliques/Monte-Carlo vérifiées et de 9 figures vectorielles haute résolution.

> **Nouvelle percée autonome — Papier II ([`sleep_self_improvement/`](sleep_self_improvement/)) :** Dossier dédié contenant un article autonome ([PDF](sleep_self_improvement/paper/main.pdf), 26 tests, 5 figures vectorielles et notebook PyTorch/Colab) démontrant la **dichotomie exacte en deux régimes (mur de Lambert-$W$ vs. seuil critique en indice de Youden $J$ & horizon Wake-Sleep)** pour l'auto-amélioration continue face à *Language Models Need Sleep* (`arXiv:2606.03979`) et *Nested Learning* (`arXiv:2512.24695`) de Google Research.
>
> **Nouvelle percée autonome — Papier III ([`conversational_continual_learning/`](conversational_continual_learning/)) :** Monographie autonome pour l'apprentissage continu par le dialogue ([PDF](conversational_continual_learning/paper/main.pdf), 4 théorèmes démontrés + Proposition 5, 34 tests unitaires, 5 figures vectorielles, benchmark `CONVERSE-CL` Bilinear-LoRA pur NumPy et notebook Colab PyTorch/PEFT) brisant le **mur Plasticité–Vérité conversationnel** (bascule chambre d'écho, filtrage MDL *anytime-valid* de Ville, `FG-CSD` contre l'effondrement par clairvoyance et consolidation Fisher sous rafales markoviennes).
>
> **Nouvelle percée autonome — Papier IV ([`compute_optimal_self_iteration/`](compute_optimal_self_iteration/)) :** Monographie autonome sur les lois d'auto-itération optimales en coût ([PDF](compute_optimal_self_iteration/paper/main.pdf), 4 théorèmes démontrés + Proposition 5, 42 tests unitaires, 5 figures vectorielles, benchmark `COSTAR-SI` LoRA pur NumPy économisant `78,5 %` de calcul cycle-de-vie face à un modèle statique `10x`, et notebook Colab PyTorch/PEFT) résolvant la **singularité calcul–couverture de l'auto-itération** (extinction `pass@K` & ancrage en mélange, gradient naturel *Stop-on-Signal* sans biais & potentiel $\Phi(p)$, ponts compositionnels bruités et arrêt optimal cycle-de-vie).

## 1. Contenu du dossier

| Fichier | Rôle |
|---|---|
| [`main.pdf`](main.pdf) | **PDF compilé prêt à publier** (compilé via Tectonic 0.17.0 / XeTeX avec bibliographie complète de **51 références** et **9 figures vectorielles**) |
| [`main.tex`](main.tex) | Manuscrit LaTeX complet prêt à publier (**15 Théorèmes + 3 Propositions**, résultats **4.1--4.18** + preuves complètes, stack open-weight 2025--2026 **CLRA-32B** & **Halo 1.3.0**, tableaux empiriques avec IC de Wilson 95 % et annexes) |
| [`docs/HALO_INTEGRATION_GUIDE.md`](docs/HALO_INTEGRATION_GUIDE.md) | Pont direct vers [`whitecircle/halo`](https://github.com/whitecircle/halo) (`v1.3.0` / branche `competition`) : mapping des théorèmes et feuille de route post-acceptation |
| [`toolkit/`](toolkit/) | Boîte à outils clé-en-main exécutable sans GPU (**9 modules**) : [`tsvm_lora_merge.py`](toolkit/tsvm_lora_merge.py), [`extract_activation_rms.py`](toolkit/extract_activation_rms.py), [`fixed_anchor_kl.py`](toolkit/fixed_anchor_kl.py), [`cascaded_verifier.py`](toolkit/cascaded_verifier.py), [`clra_calibrator.py`](toolkit/clra_calibrator.py), [`adaptive_ttc_scheduler.py`](toolkit/adaptive_ttc_scheduler.py), [`clra_engine.py`](toolkit/clra_engine.py), [`halo_async_rl_bridge.py`](toolkit/halo_async_rl_bridge.py), [`multiskill_posttraining.py`](toolkit/multiskill_posttraining.py), [`quickstart_demo.py`](toolkit/quickstart_demo.py) |
| [`benchmarks/run_local_parity_bench.py`](benchmarks/run_local_parity_bench.py) | Benchmark reproductible en 1 commande comparant Best-of-$K$ fixe, arrêt naïf et **CLRA-Local** dans le vrai sandbox Python (`--mode mock` CPU ou `--mode openai` Ollama/vLLM) |
| [`tests/test_toolkit.py`](tests/test_toolkit.py) | Suite de **32 tests unitaires** couvrant TSV-M & Fisher-TSV-M `.safetensors`, extracteur RMS, KL fixe, cascade AST/PRM, ANOVA $\hat{\rho}$, calibrateur JSONL, Gittins TTC, proxy OpenAI HTTP, benchmark local, pont Halo 1.3.0 & **DOP-GRPO / HC-FMerge / Goodhart** |
| [`references.bib`](references.bib) | Bibliographie BibTeX de **51 références réelles vérifiées** (Collapse, Csiszár, Donsker–Varadhan, Kimura, Anthropic, OpenAI, DAPO, Clip-Cov, Min-p, Qwen/Gen/ThinkPRM, Gittins, K-FAC, Eckart–Young, AWQ, **Halo 1.3.0 / GSPO / RSPO / Score Centering**, **Anderson–Duffin / Gao–Schulman–Hilton / Dr. GRPO**, Fable 5.2) |
| [`PAPER_FULL.md`](PAPER_FULL.md) | Édition intégrale lisible directement en Markdown + KaTeX avec les **9 figures** embarquées |
| [`verify_theorems.py`](verify_theorems.py) | Script SymPy + NumPy + SciPy vérifiant symboliquement et numériquement (Monte Carlo) les **18 résultats** (**15 théorèmes + 3 propositions**) et générant les **9 figures** PDF/PNG |
| [`check_latex.py`](check_latex.py) | Validateur structurel LaTeX/BibTeX (accolades, environnements, `51/51` citations, `99` labels / `392` refs, `9` figures, hygiène typographique) |
| [`verified_tables.json`](verified_tables.json) | Export JSON exact de toutes les bornes numériques et courbes calculées |
| [`figures/`](figures/) | **9 figures** vectorielles `.pdf` + raster 300 DPI `.png` |

---

## 2. Synthèse mathématique des 15 théorèmes et 3 propositions démontrés

1. **Proposition 4.1 (Collapse Gaussien exact)** : Sans ancre réelle, le ré-échantillonnage récursif de taille $n > d+2$ fait diverger géométriquement $\mathbb{E}[D_{\mathrm{KL}}(P^* \| \hat{P}_t)]$ selon $\gamma_W^t = \big(\frac{n-1}{n-d-2}\big)^t$ (vérifié à $0.51\,\%$ d'erreur relative sur $10^4$ tirages Monte Carlo ; $\times 18.32$ de perplexité à $t=6$ pour $d=3, n=25$).
2. **Proposition 4.2 (Extinction discrète vs Accumulation réelle)** : Le remplacement pur détruit exponentiellement la diversité de Gini–Simpson $(1 - 1/n)^t D_2^*$ avec $100\,\%$ de perte de support sur nos $5\,000$ trajectoires Zipf à $t=40$ ($D_2 : 0.7529 \to 0.3356$). À l'inverse, l'accumulation préservant un socle réel $n_0$ garantit $\mathbb{E}[D_2(\bar{p}_t)] \ge (1-1/n_0)^2 D_2^*$ uniformément pour tout $t$ ($0.7288 \ge 0.7231$).
3. **Théorème 4.3 (Paradoxe de la Perplexité)** : Sous auto-itération vérifiée de Boltzmann ($\beta > 0$), la précision croît exactement en logistique $\mathrm{logit}(A_t) = \mathrm{logit}(A_0) + t/\beta$ et la perplexité conditionnelle vérifiée $\mathrm{PPL}_V$ baisse ($\to A_0 \mathrm{PPL}_{V,0}$, soit $\times 0.25$ à $t=20$), **en même temps** que la perplexité générique sur toute distribution contenant une masse non vérifiée $1 - q_V > 0$ diverge exponentiellement ($\times 37.11$ à $t=20$ pour $q_V = 0.5$).
4. **Théorème 4.4 (Limite de vitesse KL trajectorielle & Taxe Donsker–Varadhan de raccourcissement CoT)** : Par décomposition pythagoricienne de Csiszár en unités trajectorielles cohérentes, égaler Fable 5.2 ($69.9\,\%$) en un seul tirage ($K=1$) depuis $p_0=0.22$ exige au strict minimum $B_{\mathrm{traj}}^{\min}=0.5215$ nats par trajectoire (qui chute à $65.64\,\%$ sous la taxe de raccourcissement CoT de $0.1305$ nat/solution ; un budget trajectoriel serré $B_{\mathrm{traj}}=0.20$ plafonne à $50.92\,\% \to 45.94\,\%$). Côté Darwin-R4, la garde par token ($\overline{D}_{\mathrm{KL},\mathrm{tok}} = 0.06170$ nat/token sur $\bar{T}\approx 4\,800$ tokens $\equiv 296.2$ nats/trajectoire) dissipe $>99.8\,\%$ du budget KL dans le bruit conditionnel off-policy.
5. **Théorème 4.5 (Transition de phase des vérificateurs & Contraction KL à ancre fixe)** :
   - Transition nette à $\eta_{\mathrm{FP}} + \eta_{\mathrm{FN}} = 1$ (au-dessus, le modèle s'inverse et s'effondre vers $A_t \to 0$).
   - Domination exponentielle du reward hacking lorsque $q_H > 1 - \eta_{\mathrm{FN}}$ ($H_0 = 10^{-4} \to 0.9916$ en $150$ itérations).
   - Seule une régularisation KL vers l'**ancre fixe** $P_0$ ($\lambda_{\mathrm{traj}} > 0$, $\lambda_{\mathrm{tok}} = \bar{T}\lambda_{\mathrm{traj}}$, $\rho_{\mathrm{contr}} = \frac{\beta}{\beta+\lambda_{\mathrm{traj}}} < 1$) garantit un plafond global $D_{\mathrm{KL},\mathrm{traj}}(P_t \| P_0) < 1/\lambda_{\mathrm{traj}}$ et une perplexité universellement bornée par $\exp(1/\lambda_{\mathrm{traj}})$.
6. **Théorème 4.6 (Survie stochastique vs Extinction en échantillon fini)** : Sur $n$ rollouts par cycle, la surmartingale exacte $w^{-n A_t}$ ($w = (1-\eta_{\mathrm{FN}})/\eta_{\mathrm{FP}} > 1$) borne l'extinction avant fixation par $P_{\mathrm{ext}} \le (w^{-n A_0}-w^{-n})/(1-w^{-n})$ sans hypothèse asymptotique de Kimura ; le seuil minimum $n_{\min}$ diverge en $(1-\eta_{\mathrm{FP}}-\eta_{\mathrm{FN}})^{-1}$ près de la transition de phase ($14 \to 300$).
7. **Théorème 4.7 (Orthogonalisation spectrale TSV-M, Égalisation de norme & Échelle optimale $s^*$)** : La factorisation polaire de Löwdin annule exactement l'interférence croisée ($\|\widetilde{\Delta W}_1^\top \widetilde{\Delta W}_2\|_\mathrm{F} : 17.0536 \to 1.41\times 10^{-13}$), préserve la norme pythagoricienne, garantit $50/50$ d'énergie spectrale après égalisation, et explique qualitativement l'optimum intérieur $s^* \in [0.5, 0.8]$ observé dans Darwin-R4.1 (sans mesure directe de $\kappa$).
8. **Théorème 4.8 (Parité 32B vs Claude Fable 5.2, Barrière de Soundness & Séparation d'Horizon)** : Formule exacte $P_{\mathrm{solve}}(K)$, seuil critique $\eta_{\mathrm{FP}}^{\mathrm{crit}} = 10.32\,\%$ sur FrontierSWE v2, réduction maximale théorique de $\mathbf{63.1\times}$ à l'horizon $H=20$ sous **oracle exact par étape** ($\eta_{\mathrm{FP}}=\eta_{\mathrm{FN}}=0$), et double projection en cascade déterministe+PRM : $\mathbf{83.54\,\%}$ à $K=16$ ($K^*_{\mathrm{corr}}=6$) sous corrélation/support réaliste ($\rho=0.14,\zeta=0.10$) contre $97.59\,\%$ en borne supérieure i.i.d. ($\zeta=0,\rho=0$).
9. **Théorème 4.9 (Lois de puissance corrélées, Crossover unique Pass@1/Pass@$K$ & Cascades de Fréchet–Hoeffding)** : Un modèle échangeable de de Finetti Beta–Bernoulli à corrélation intra-classe $\rho \equiv \rho_{\mathrm{ICC}}$ dérive la loi de puissance $K^{-a}$ ($a=p(1-\rho)/\rho$), prouve l'existence d'un croisement **strictement unique** ($K_{\mathrm{cross}}=10$) où le RLVR trop agressif passe sous le modèle de base à grand $K$, montre que les paires de PRM homogènes cassent dès $\rho_{\mathrm{FP}} > 0.5612$, et garantit l'immunité inconditionnelle des cascades déterministe+PRM ($3.00\,\% < 10.08\,\%$).
10. **Proposition 4.10 (Sélection de l'obfuscation du `<think>`)** : Pénaliser directement un moniteur CoT ($-\gamma M$) en RL amplifie les hacks obfusqués face aux hacks visibles d'un facteur exact $\exp(\gamma/\lambda)$ ($\times 162\,754.8$ pour $\gamma=1.2, \lambda=0.1$) tout en laissant le ratio $P^*_\gamma(\mathcal{H}_{\mathrm{obf}})/P^*_\gamma(\mathcal{A})$ strictement inchangé ; la contraction de partition relève légèrement $P^*_\gamma(\mathcal{A})$ à un pas, mais couplée au Théorème 4.5(b) multi-tours ($q_H > 1-\eta_{\mathrm{FN}}$), l'envahissement des hacks obfusqués reste intact.
11. **Théorème 4.11 (Transformeurs Softmax réels : Quantization, Troncature Top-$p$/Min-$p$ & Entropie--Covariance)** : Borne exacte de Popoviciu sur le KL par token ($0.0002$ nat/token en INT4 calibré sur le support actif / top-$k$, vs borne $\ell_\infty$ uniforme pire cas) et trajectoriel ($T\epsilon_q^2/2 = 0.2048$ nats/traj à $T=1024$ tokens vs $1.8432$ nats/traj en INT4 mal calibré) + dérive Pinsker $\le \frac{\sqrt{T}}{2}\epsilon_q$, perte composée de support sous Top-$p$ ($86.49\,\%$ de traces valides perdues à $T=1000$ pour $\varepsilon_{\mathcal{A}}=0.002$) justifiant le décodage `Min-p`, et identité intégrale exacte $H(P_{\ell+\Delta\ell}) - H(P_\ell) = -\int_0^1 \mathrm{Cov}(\log P, \Delta\ell)\,ds$ reliant directement `DAPO`/`Clip-Cov` et l'ancre KL fixe au maintien de la diversité $\rho$.
12. **Théorème 4.12 (Calibration en échantillon fini : Estimateur U-Stat/ANOVA & Porte GO/NO-GO Clopper–Pearson)** : Estimateur exact sans biais $\hat{\rho}_{\mathrm{U}} \equiv \frac{\mathrm{MSB}-\mathrm{MSW}}{\mathrm{MSB}+(K-1)\mathrm{MSW}}$ éliminant le biais $+\frac{1-\rho}{K}$ à petit $K$ ($0.5594 \to 0.1189$ à $K=2$), couplé à un test conjoint de Clopper–Pearson à $1-\alpha_{\mathrm{sig}}=95\,\%$ sur la barrière de Soundness exigeant seulement $N_0^{\mathrm{zero}}=38$--$57$ échecs audités ($108$ traces pour $80\,\%$ de puissance à $\eta_{\mathrm{FP}}=1\,\%$), implémenté dans [`toolkit/clra_calibrator.py`](toolkit/clra_calibrator.py).
13. **Théorème 4.13 (Transition tricritique du Test-Time Compute à $a=1$, Ordonnanceur de Gittins & Règle de Smith)** : Formule exacte fermée de $\mathbb{E}[\tau(K)]$ révélant 3 phases selon $a=1 \iff \rho_{\mathrm{crit}}=\frac{p}{1+p}$ ($C_\infty=4.25$–$10.33$ rollouts bornés quand $a>1$ ; gain $\times 2.6316$ sur l'exposant Pareto en phase effondrée $a_1=0.62$) ; prouve l'optimalité globale de l'indice bayésien de Gittins $I_i(k_i)=h_i(k_i)/c_i$ (**$2.34\times$** moins de compute TTC que Best-of-$K$ fixe à $70\,\%$ sur $M=1\,200$ tâches) et de l'ordre en cascade $r_j/c_j$ (**$5.4\times$** plus rapide), implémentés dans [`toolkit/adaptive_ttc_scheduler.py`](toolkit/adaptive_ttc_scheduler.py).
14. **Théorème 4.14 (TSV-M Riemanien blanchi par Fisher & Compression zéro-latence de rang $r$)** : Prouve l'effondrement en $\frac{\kappa_Y-1}{\kappa_Y+1}\frac{\kappa_X-1}{\kappa_X+1}$ (`99.40%` de fuite KL sur des adaptateurs bi-orthogonaux euclidiens à $45^\circ$), annule exactement l'interférence KL par blanchiment K-FAC (`-1.40e-13`), donne les échelles optimales de Cauchy–Schwarz sous poids $u_m$ et budget $B_{\mathrm{KL}}$ (`+50.85%` d'utilité) et compresse le merge à **latence zéro (`--target-rank r`)** via Fisher-Eckart–Young (**$1000\times$** moins de distorsion KL sur directions alignées outliers à $\kappa_X=4000$, **$2.68\times$** sur mélanges gaussiens denses) dans [`toolkit/tsvm_lora_merge.py`](toolkit/tsvm_lora_merge.py).
15. **Théorème 4.15 (Stabilité du RL multi-tours asynchrone calibrée sur Halo 1.3.0)** : Démontre au seuil de faux masquage $\alpha_{\mathrm{mask}}=0.05$ sous borne totale point-à-point des logits $\epsilon_{\mathrm{tot}}=\epsilon_{\mathrm{num}}+\epsilon_{\mathrm{lag}}$ le plancher négatif $-\frac{1}{2}\epsilon_{\mathrm{tot}}^2$ de `logratio_mean` et la bande géométrique minimale sûre d'Azuma–Hoeffding $\delta^*(T)$ (`0.01325` synchronisé à $T=128,\epsilon_{\mathrm{tot}}=0.05$ ; `0.02241` asynchrone à $\epsilon_{\mathrm{num}}=0.05,\epsilon_{\mathrm{lag}}=0.03$) ; dérive la loi exacte du biais de sélection tronqué ($z_\pm$) résolvant $\mathrm{MSE}_{\mathrm{step}}(M^*) = \mathrm{Bias}^2+\mathrm{Var} = \beta_0^2$ ($\beta_0 = 0.35$) pour donner l'optimum continu exact **`M* = 0.3974`** dans `0.30–0.50` ; prouve la transition exacte du *Score Centering* ($\alpha_{\mathrm{sc}}$) Top-$K$ à $\rho_{\mathrm{tail}} = 1/c$, le certificat universel $\texttt{kl\_clamp\_frac} \le e^{-5} = 0.006738$ et la contraction d'ESS MoE (`0.2696` sans `routing_replay`), implémentés dans [`toolkit/halo_async_rl_bridge.py`](toolkit/halo_async_rl_bridge.py).
16. **Théorème 4.16 (Détournement discontinu multi-récompense GRPO, Règle Cross-Ratio du Refus & `DOP-GRPO`)** : Prouve que le GRPO standard à écart-type par groupe subit un saut discontinu $O(1)$ dès $w_{\mathrm{aux}} \to 0^+$ sur la fraction de groupes homogènes $q_{\mathrm{hom}}$ (`67.24%` à $p_V=0.10, G=8, \rho=0.30$), démontre l'invariance exacte du rapport croisé $2\times 2$ $\mathrm{OR}(\pi_\lambda) \equiv \mathrm{OR}(P_0)$ fixant le seuil de refus $\lambda_V^{\mathrm{crit}}(\lambda_S)$, et élimine tout détournement via **`DOP-GRPO`** ($\Delta_{\mathrm{jump}}=0$, préservation exacte $\langle A_{\mathrm{DOP}},\tilde{A}_V\rangle = \|\tilde{A}_V\|_2^2$).
17. **Théorème 4.17 (Fusion Fisher Hétérogène `HC-FMerge`, Laplacien d'Opérateurs, MoE & Annulation de Dérive en Boucle Fermée)** : Résout l'optimum global de rang $r$ avec interférence irréductible donnée par le laplacien PSD $\mathbf{L}_{\mathbf{S}}$ (somme parallèle d'Anderson–Duffin $S_i : S_{-i}$), démontre la réduction harmonique sur MoE $H(\pi_1,\pi_2) \le \mathrm{BC}(\pi_1,\pi_2)$, établit la borne KL de Duhamel à constante nette $\frac{1}{4}\|W_{\mathrm{lm}}\|_2^2$, et annule séquentiellement la dérive non linéaire sur 6 blocs $\tanh$ (`0.2199` vs `0.2880` boucle ouverte et `0.4764` moyenne naïve).
18. **Théorème 4.18 (Loi exacte du Pic de Goodhart, Arrêt agnostique aux hacks & Ancre reparamétrée)** : Sous homogénéité intra-classe de la récompense ($R(y) \equiv r_S$ sur $\mathcal{A}, \mathcal{H}, \mathcal{B}_0$), donne les formes fermées exactes $\Lambda^*$ et $A_{\max} = \frac{p_0}{p_0 + e^{H_2(\theta)} h_0^\theta q_0^{1-\theta}}$ (`0.9659`), prouve un critère d'arrêt optimal **agnostique aux hacks** (exact pour un vérificateur binaire $r_A=1-\eta_{\mathrm{FN}}$, ou borne inférieure prudente $\Lambda_{\mathrm{stop}} < \Lambda^*$ sous variance intra-classe continue $\mathrm{Var}_{P_0}(R\mid\mathcal{A})>0$, sans connaître $h_0$ ni $r_H$) à $\mathbb{E}_{\pi_\Lambda}[R] = r_A$ où $D_{\mathrm{KL},\mathrm{traj}}(\pi_{\Lambda^*}\|P_0) = \log(A_{\max}/p_0)$ (`1.8624` nats), et identifie l'ancre géométrique amortie $\alpha_{\mathrm{anc}} \le \alpha_{\mathrm{anc}}^* = 1 - (\beta \Lambda^*)^{-1}$ (`0.7680`) comme reparamétrisation sûre du Théorème 4.5(c).

*(Scope honnête : les ablations LLM en entraînement réel sur `Qwen3.5-9B` valident directement les Théorèmes 4.3–4.8 ; le Théorème 4.9, la Proposition 4.10 et les Théorèmes 4.11–4.18 sont démontrés mathématiquement et vérifiés numériquement/symboliquement en Python sans exécution GPU sur poids réels dans ce dépôt — un notebook Colab/HuggingFace prêt à exécuter est fourni dans [`notebooks/colab_validate_theorems_411_418_real_llm.ipynb`](notebooks/colab_validate_theorems_411_418_real_llm.ipynb). Les tableaux `CLRA-32B` présentent conjointement la projection corrélée $\rho=0.14,\zeta=0.10$ et la borne supérieure i.i.d.)*

---

## 3. Les 4 options réalistes pour rattraper Claude Fable 5.2 avec un 32B local

1. **Option I — Auto-itération hors-ligne filtrée + KL fixe + TSV-M égalisé (`K=1`)** : Garde la latence d'un seul passage (`~19 Go` VRAM en INT4), élève $p_L$ (`+10` à `+15 pp`) sans dérive de perplexité (`Retain-30 > 93%`), mais échoue seul à atteindre la parité $K=1$ : bien que $B_{\mathrm{traj}}^{\min}=0.5215$ nat soit faible ($\approx 0.00011$ nat/tok), le SFT/RLVR pratique dissipe $>99.8\,\%$ de son budget KL dans la dérive de nuisance conditionnelle.
2. **Option II — Moteur Test-Time Compute en cascade déterministe + PRM 8B** : Aucune ré-entraînement des poids ; associe 32B INT4 + sandbox (AST/types/pytest/SymPy) + juge PRM 8B sur RTX 5090 `32 Go` (ou $2\times 24\,\mathrm{Go}$ / Mac `128 Go`). Franchit Fable 5.2 à $K=4\text{--}7$ sur toute tâche à support $\zeta(P_L) \approx 0$ (borne supérieure $\mathbf{63.1\times}$ à $H=20$ sous oracle exact par étape).
3. **Option III — Auto-jeu asymétrique Prover–Verifier & Absolute-Zero (sans API frontière)** : Génère et vérifie son propre curriculum dans Docker, attaquant directement le déficit de support $\zeta(P_L)$ et la furtivité $q_H$.
4. **Option IV (Recommandée) — Architecture unifiée `CLRA-32B`** : Fusionne I + II + III et ajoute une **virtualisation hiérarchique du contexte** (indexation AST + graphe d'appels + BM25/vecteurs injectant $\le 16\mathrm{k}$ tokens pertinents au lieu d'une attention dense sur $1\mathrm{M}$ de tokens), atteignant $>92\,\%$ conditionnel à $K=8$ sur les tâches vérifiables.

---

## 4. Stack clé-en-main `CLRA-Local` (Proxy OpenAI, RMS d'activation & Benchmark)

1. **Démonstration complète & tests sans GPU (`32/32` OK)** :
   ```powershell
   python toolkit/quickstart_demo.py
   python -m unittest discover -s tests -v
   ```
   *(Inclut aussi le calibrateur Halo 1.3.0 `python -m toolkit.halo_async_rl_bridge --demo` et les primitives multi-compétences `python -m toolkit.multiskill_posttraining --demo`.)*
2. **Collecte des RMS d'activation diagonaux K-FAC $\to$ Fusion Fisher zéro-latence** :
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
# 1. Vérifier toutes les preuves et régénérer figures/ + verified_tables.json
python -u verify_theorems.py

# 2. Contrôler l'intégrité LaTeX/BibTeX (0 erreur requise)
python -u check_latex.py

# 3. Compiler en PDF localement avec Tectonic (recommandé) ou TeX Live / Overleaf
tectonic --keep-logs main.tex
# Ou sur TeX Live / MiKTeX :
# pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```
