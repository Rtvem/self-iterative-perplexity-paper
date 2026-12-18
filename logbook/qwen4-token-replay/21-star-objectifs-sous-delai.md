# STaR sous contrainte de longueur : que renforce le choix de la réponse la plus courte ?

**Proposition pour le 2 janvier.** Pour savoir si une préférence pour les réponses courtes aide un modèle à résoudre le même problème plus tôt, conserver les problèmes longs et faire lire aux deux modèles les mêmes réponses dans le même ordre. Transférer du poids des succès longs aux succès courts uniquement lorsque les deux existent. Sur les archives Qwen4, cette comparaison porte directement sur 130 problèmes ; retirer les 43 problèmes sans succès court teste une autre hypothèse. [Calculs](../../audit/star_deadline_theory.json) [Audit du filtre](../../audit/qwen4-star-compression-r4/r4_filter_audit.json)

Le point de départ proposé, R3B, est l’adaptateur LoRA obtenu après trois cycles d’auto-entraînement sur Qwen4-35B-A3B-NVFP4. [Résultats R3B](../../logbook/qwen4-token-replay/13-qwen4-self-iterative-gradient-star-darwin.md)

La difficulté théorique est de distinguer **la réponse choisie pour économiser du calcul** de **la réponse que l’on veut renforcer**. Une sélection déterministe du minimum confond les deux. Les résultats ci-dessous portent sur l’espérance d’une mise à jour et le coût du choix des exemples. Ils ne prédisent pas la précision d’un modèle entraîné.

## 1. Deux notions de gradient

Dans la procédure STaR étudiée ici, le modèle produit plusieurs réponses à une question et réapprend à partir de celles qu’un vérificateur accepte. Pour Qwen4, le vérificateur contrôle le dernier entier encadré, pas la validité de chaque étape du raisonnement. [Vérificateur](../../benchmarks/train_qwen4_darwin_math.py) La collecte retient le succès le plus court et lui attribue le poids $w_n=2-n/K$ pour $n>0$ succès sur $K$ essais ; la perte moyenne les log-probabilités sur les tokens supervisés. [Collecte](../../benchmarks/harvest_qwen4_verified_traces.py) [Perte](../../benchmarks/train_qwen4_star_dpo_lora.py)

Sur un corpus **figé**, la perte est bien une fonction scalaire différentiable. La question est différente si l’on **régénère** les réponses avant chaque pas sans différencier la sélection : l’espérance du gradient d’imitation est-elle le gradient d’une même fonction de la politique courante ? L’analyse concerne le gradient brut, avant AdamW, écrêtage ou normalisation aléatoire par le nombre de problèmes résolus.

Fixons une question. Sous une politique différentiable de support fixe, supposons $K$ tirages indépendants de cette même politique. Les trois événements sont : succès court de probabilité $s$, succès long de probabilité $l$, échec de probabilité $1-s-l$. Posons $p=s+l$. « Court » signifie ici qu’une réponse acceptée dans la génération complète a une longueur au plus $D$. Ce n’est pas forcément le résultat d’une génération coupée à $D$ : la fin du texte peut changer la note. [Vérificateur](../../benchmarks/train_qwen4_darwin_math.py)

## 2. Quand une règle de sélection admet-elle un objectif ?

Dans un groupe comptant $i$ succès courts et $j$ longs, soient $A_{ij}$ et $B_{ij}$ les coefficients totaux moyens appliqués respectivement aux scores de séquence $\nabla\log\pi(y)$ courts et longs. Ils sont nuls pour une catégorie absente. On suppose les tirages traités uniformément dans chaque catégorie, ou une seule réponse possible par catégorie. Les échecs reçoivent un coefficient nul. La contribution moyenne vaut alors, dans les coordonnées libres du triangle ouvert :

$$
\omega=\frac{\mathbb E[A]}s\,ds+\frac{\mathbb E[B]}l\,dl.
$$

En effet, le score conditionnel moyen d’un succès court vaut $\nabla s/s$ ; le même calcul vaut pour les longs. Ce modèle suffit pour réfuter une garantie universelle, sans supposer que tous les réseaux explorent librement le triangle.

**Proposition 1.** Pour des coefficients ne dépendant que des comptes, la forme $\omega$ est une différentielle exacte si et seulement s’il existe une table $f_{ij}$ telle que, sur les arêtes où les indices existent,

$$
A_{ij}=i(f_{ij}-f_{i-1,j}),\qquad B_{ij}=j(f_{ij}-f_{i,j-1}).
$$

**Preuve.** Notons $P^K_{ij}$ la probabilité multinomiale des comptes. Dériver $F=\sum P^K_{ij} f_{ij}$ par rapport à $s$ donne $K\sum P^{K-1}_{ij}(f_{i+1,j}-f_{ij})$, car augmenter $s$ retire de la masse aux échecs. L’identité $iP^K_{ij}/s=K P^{K-1}_{i-1,j}$ donne le premier coefficient ; le second suit par symétrie. Réciproquement, les composantes de $\omega$ sont des polynômes de degré au plus $K-1$. Si un potentiel existe, il est polynomial de degré au plus $K$ par intégration sur un segment. Son développement dans la base de Bernstein multinomiale de degré $K$ est unique, ce qui impose les deux formules. On peut fixer $f_{00}=0$.

**Conséquence.** Le coefficient total $W_{ij}=A_{ij}+B_{ij}$ détermine entièrement la seule allocation compatible avec un potentiel, car pour $n=i+j>0$,

$$
f_{ij}=\frac{W_{ij}+i f_{i-1,j}+j f_{i,j-1}}n.
$$

Les termes hors domaine ont un coefficient nul. Si $W_{ij}=w_n$, la récurrence donne $f_{ij}=\sum_{m=1}^n w_m/m$, donc $A_{ij}=iw_n/n$ et $B_{ij}=jw_n/n$. **À poids total fixé par le seul nombre de succès, la seule allocation exacte au niveau des catégories est proportionnelle à leurs effectifs.** Cela contraint les coefficients moyens, pas le mécanisme de tirage.

### Pourquoi la moyenne par token ne répare pas le minimum

Considérons deux réponses acceptées de longueurs supervisées fixes $T_S<T_L$ et une réponse fausse. Multiplions le champ par la constante $T_S$ et posons $r=T_S/T_L$. Avec le minimum, $A_{ij}=w_{i+j}$ dès que $i>0$ ; $B_{ij}=0$ dans ce cas et $B_{0j}=r w_j$. D’après la proposition, les deux chemins vers la case $(1,j)$ doivent donner la même valeur de $f$ :

$$
A_{1j}-A_{1,j-1}=\frac{B_{1j}-B_{0j}}j
\quad\Longrightarrow\quad -\frac1K=-\frac{r w_j}j.
$$

Pour $K=8$, les cases $j=1$ et $j=2$ exigent simultanément $r=1/15$ et $r=1/7$. La contradiction vaut aussi pour la somme non normalisée ($r=1$). Le contrôle symbolique vérifie ces deux conditions et les identités de gradient ci-dessous sur les 45 états de comptes. [Calculs](../../audit/star_deadline_theory.json)

Cela n’implique ni que la sélection échoue en pratique, ni que l’apprentissage supervisé sur les archives est dépourvu de perte. Cela exclut l’interprétation comme gradient exact universel de la procédure régénérée, sous les hypothèses données.

## 3. Un bonus de délai qui préserve les succès longs

Pour chaque succès $k$, notons $S_k$ l’indicatrice de longueur au plus $D$. Affectons-lui le coefficient de **séquence**

$$
a_k^{(\lambda)}=\frac{w_n}{n}+\lambda\frac{S_k}{i},\qquad \lambda\ge0,
$$

avec terme court nul si $i=0$ et groupe nul si $n=0$. Le poids total devient $W_\lambda=w_n+\lambda\mathbf 1_{i>0}$ pour les groupes résolus. Chaque succès long garde son coefficient de base. Les problèmes sans aucun succès ne reçoivent toujours aucun signal positif.

**Proposition 2.** Cette règle estime sans biais, dans le cadre de la section 1, le gradient de

$$
J_\lambda=2\Phi_K(p)-p+\lambda\Phi_K(s),\qquad
\Phi_K(z)=\sum_{m=1}^{K}\frac{1-(1-z)^m}{m}.
$$

**Preuve.** En posant $w_0=0$, l’espérance du poids de base vaut $2[1-(1-p)^K]-p$. Le succès choisi uniformément parmi les succès a pour score moyen $\nabla p/p$ conditionnellement à tout compte total positif. Le terme court donne de même $\lambda[1-(1-s)^K]\nabla s/s$. Or $\Phi'_K(z)=[1-(1-z)^K]/z$, avec limite $K$ à zéro. L’addition donne la formule. La vérification polynomiale indépendante porte sur les deux extrémités $\lambda=0,1$ ; la dépendance est affine. [Calculs](../../audit/star_deadline_theory.json)

Ainsi le bonus porte sur une somme pondérée de probabilités de réussir en plusieurs tentatives, pas directement sur l’exactitude du décodage glouton. Il favorise un succès court sans pénaliser explicitement les réponses fausses et longues. Il ne garantit donc aucune baisse du coût moyen en production.

## 4. Un tirage commun de coût minimal

Pour comparer les deux objectifs $\lambda=0,1$ avec une seule réponse supervisée par problème et par bras, posons $u_k^b=a_k^{(b)}/W_b$. Tirons le même indice $k$ sous une loi commune $q$ et appliquons au score de séquence le poids $W_b u_k^b/q_k$. À paramètres fixés avant le tirage, l’identité $\sum_k q_k (W_b u_k^b/q_k)\nabla\log\pi(y_k)=\sum_k a_k^{(b)}\nabla\log\pi(y_k)$ vaut même sur un groupe archivé. Le calcul vérifie ces coefficients en fractions exactes. [Calculs](../../audit/star_deadline_theory.json) Cette égalité ne s’étend pas automatiquement à une trajectoire d’optimisation ni à un dernier exemple écarté en fonction de sa longueur.

**Proposition 3.** Pour borner les deux rapports $u_k^b/q_k$ par $R$, il faut et il suffit que $R\ge\sum_k m_k$, où $m_k=\max(u_k^0,u_k^1)$. Pour un coût linéaire par exemple $c_k$, la loi commune de coût minimal est

$$
q_k^*=\frac{m_k}{R}+\left(1-\frac{\sum_h m_h}{R}\right)\mathbf 1_{k=k_*},\qquad k_*\in\arg\min_k c_k.
$$

**Preuve.** Les contraintes équivalent à $q_k\ge m_k/R$. Une fois ces minima servis, toute probabilité restante coûte le moins sur un minimiseur. La somme des maxima vaut un plus la distance de variation totale entre les deux lois. Pour $i>0$ elle vaut $1+j/[n(w_n+1)]$, sinon 1. Le maximum est atteint pour $i=1,n=K$. À huit tirages, le seuil universel est donc $23/16$, également atteint dans les archives. [Calculs](../../audit/star_deadline_theory.json)

### Ce que coûtent les exemples, avant tout entraînement

Sur les 794 groupes résolus, 621 n’ont que des succès courts, 130 ont les deux types et 43 n’ont que des succès longs au seuil de 768 tokens. Le bonus change la distribution relative des succès dans les 130 groupes mixtes ; dans les 621 autres groupes courts, il augmente seulement le poids du problème. [Calculs](../../audit/star_deadline_theory.json)

Avec $c_k$ égal à la longueur archivée, la moyenne exacte sur les groupes de l’espérance sous $q^*$ vaut, à l’arrondi près, $305{,}0063+93{,}7923/R$ tokens. Elle exclut les prompts, la collecte des essais et tout coût d’inférence après entraînement. [Calculs](../../audit/star_deadline_theory.json)

| Borne du rapport | Tokens attendus par réponse retenue | Surcoût sur le minimum | Second moment moyen du rapport, base / bonus |
|---:|---:|---:|---:|
| 1,4375 | 370,25 | 21,39 % | 1,23 / 1,23 |
| 2 | 351,90 | 15,38 % | 1,64 / 1,62 |
| 3,0751 environ | 335,51 | 10,00 % | 2,44 / 2,40 |
| 4 | 328,45 | 7,69 % | 3,14 / 3,07 |

Table: Espérances conditionnelles, sans simulation. Le second moment est la moyenne par groupe de $\sum_k (u_k^b)^2/q_k$, pas la variance du gradient. [Calculs](../../audit/star_deadline_theory.json)

**Choix proposé :** commencer à $R=3{,}1$ si l’on accepte 10 % de surcoût moyen sur la seule longueur archivée. Le seuil de 10 % est un choix de conception. Le coût réellement supervisé et la dispersion des gradients devront être mesurés. [Calculs](../../audit/star_deadline_theory.json)

## 5. Expérience qui distingue préférence et changement de population

Le test principal proposé est **différent du filtre R4** et ne modifie pas ses plans. Pour isoler la préférence à l’intérieur d’un problème, le contrôle utilise $W_1 u_k^0/q_k$ et le traitement $W_1 u_k^1/q_k$. Les deux ont donc le même poids total en espérance conditionnelle. Leur différence est nulle hors des groupes mixtes. Pour un groupe mixte, l’écart de gradient attendu est exactement le score moyen des succès courts moins le score moyen de tous les succès, soit $j/n$ fois la différence des scores moyens courts et longs. C’est le contraste à mesurer en premier.

Ce contrôle n’est pas le gradient de $J_0$ : il a volontairement reçu $W_1$. Si le budget le permet, ajouter un troisième bras $W_0 u_k^0/q_k$ pour isoler séparément la repondération des problèmes. Comparer directement ce troisième bras au traitement mélangerait les deux effets.

- **Appariement.** Partir du même adaptateur R3B. Figer l’ordre des groupes et la graine, puis préparer une seule liste de lots pour les deux bras. Garantir une exposition des groupes mixtes et consigner leur fréquence ; corriger les probabilités d’inclusion si on les suréchantillonne pour viser la moyenne globale. Le contraste de gradients s’entend au même point de départ ; les paramètres divergent ensuite. [Calculs](../../audit/star_deadline_theory.json)
- **Arrêt avant tirage.** Fixer un plafond commun de tokens supervisés. Pour chaque prochain lot, calculer la somme des longueurs supervisées maximales, fin de séquence comprise, de ses groupes. Arrêter si cette somme dépasse le solde ; sinon tirer les indices et débiter les longueurs réelles. Cette règle laisse une réserve inutilisée mais préserve la loi de tirage dans chaque lot admis : accepter après le tirage multiplierait la contribution de chaque réponse par l’indicatrice qu’elle tient dans le solde. Vérifier séparément que tous les candidats tiennent dans le contexte.
- **Perte.** Pour une perte moyenne par token, multiplier par $T_k W_b u_k^b/(T_0 q_k)$, où $T_k$ est le nombre exact de cibles supervisées et $T_0$ une constante commune ; remplacer $W_b$ par $W_1$ dans le contrôle apparié. Ne pas diviser ensuite par la somme aléatoire des poids. Le plafond $R$ ne borne ni $T_k$ ni la norme du gradient. [Perte](../../benchmarks/train_qwen4_star_dpo_lora.py)
- **Portée.** Avec les archives issues de politiques passées et du filtrage top-p, le tirage corrige le choix de trace dans le corpus, pas l’écart entre politiques. Pour tester l’identité en ligne, il faudra des tirages indépendants de la politique effectivement différentiée, les identifiants de tokens originaux et le vrai motif d’arrêt. Ne pas ajouter d’EOS fictif après une coupure pour estimer le score de la politique. [Collecte](../../benchmarks/harvest_qwen4_verified_traces.py)
- **Décision.** Réserver avant ajustement un nouveau lot disjoint des collectes et des évaluations déjà consultées. Critère primaire proposé : gain apparié de réponses correctes à 768 tokens. N’adopter la variante que si la borne inférieure unilatérale à 95 % du gain dépasse zéro et si la borne supérieure unilatérale à 95 % du ratio des tokens moyens ne dépasse pas 1,02. Fixer l’effectif avant le test, rééchantillonner par problème en gardant les paires, rapporter aussi les désaccords et le temps réel. Une seule graine ne renseigne pas la dispersion entre entraînements.

## 6. Ne pas confondre la préférence apprise avec une prolongation

Les registres historiques ne conservent que le verdict, l’identifiant et la longueur de la sortie par modèle. Le diagnostic antérieur utilisait une marge de quatre tokens. [Vérificateur](../../benchmarks/train_qwen4_darwin_math.py) [Diagnostic](../../benchmarks/analyze_qwen4_lora_forensics.py)

À politique et préfixes inchangés, si seules les sorties ayant atteint exactement le plafond peuvent changer, avec $F_C$ échecs et $V_C$ succès à cette frontière sur $N$ questions, le gain en points est compris entre $-100V_C/N$ et $100F_C/N$. Cela découle du pire cas où tous ces succès sont perdus et du meilleur où tous ces échecs sont résolus.

Pour R3B, ces bornes valent **[0 ; +11]** sur les 200 questions à 768 tokens et **[−0,33 ; +8,67]** sur les 300 questions MATH-500 à 1 024 tokens. Un succès du second lot atteint lui aussi le plafond. Ce sont des bornes logiques, pas des intervalles de confiance. [Calculs](../../audit/star_deadline_theory.json)

Le contrôle économique consiste à régénérer avec journalisation des identifiants de tokens et des motifs d’arrêt, puis à prolonger uniquement les sorties effectivement interrompues, succès inclus. Vérifier l’identité du préfixe, conserver le même vérificateur et compter séparément gains, pertes et tokens additionnels. Cette mesure de récupération à politique fixe ne teste pas l’apprentissage.

## Sources et reproduction

La sélection du minimum correct est aussi employée en apprentissage supervisé dans [Correct, Concise and Complete, §2](https://arxiv.org/html/2601.02972v1). L’optimisation directe d’un maximum de récompenses est un objectif distinct, traité dans [The Best of N Worlds](https://arxiv.org/abs/2510.23393). Les propositions ci-dessus concernent une règle de pondération précise ; elles ne revendiquent pas la priorité sur l’idée de sélection courte.

Depuis la racine du projet, avec Python et SymPy : `python benchmarks/star_deadline_theory.py`. Le [script](../../benchmarks/star_deadline_theory.py) vérifie les identités polynomiales, recoupe les minima et les poids avec le corpus SFT, puis produit les [résultats numériques](../../audit/star_deadline_theory.json). Aucun modèle n’est chargé.
