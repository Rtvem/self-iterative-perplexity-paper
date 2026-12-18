# Quand deux essais suffisent à certifier un progrès

Un vérificateur peut sembler excellent simplement parce qu’il accepte souvent sur les questions faciles. Sait-il départager deux réponses **à la même question** ? Cette distinction importe pour l’auto-entraînement : dans les essais du projet, le seuil de récompense moyenne n’a pas toujours signalé à temps la baisse de justesse. [Diagnostic neuronal](../../audit/nonconvex_measurements.json)

## 1. Le seuil exact

Soient $Y$ la justesse réelle et $V$ le verdict d’acceptation, tous deux binaires. On connaît, pour chaque question $x$ d’une population finie pondérée, $z(x)=P(V=1\mid x)$, et seulement deux agrégats de vérité : $m=E[Y]$ et $b=E[YV]$. Les essais sont indépendants et identiquement distribués conditionnellement à la question. On ne sélectionne qu’avec les verdicts, sans diminuer la probabilité d’acceptation ni modifier la loi des réponses à verdict fixé. Pas de nouvelle information sur la vérité entre les tours.

Définissons le **plafond entre questions**

$$
U(m)=\max_{0\le h(x)\le1,\ E h=m} E[zh].
$$

On trie les questions par $z$ décroissant, puis on remplit une masse $m$, en fractionnant la dernière si besoin. C’est optimal : transférer une unité de masse d’un petit $z$ vers un grand ne diminue jamais le produit.

**Théorème 1.** Un gain strict sur le modèle initial, uniforme sur toutes les lois compatibles, est possible **si et seulement si** $b>U(m)$. Deux essais suffisent alors : garder la première réponse si elle est acceptée, sinon prendre la seconde. [Vérification exacte](../../benchmarks/verifier_minimax_exact.py)

**Preuve.** Écrivons $p(x)=E[Y\mid x]$. La règle à deux essais gagne exactement

$$
E[V_1Y_1+(1-V_1)Y_2]-m=b-E[zp]\ge b-U(m).
$$

À la frontière, prendre $P(Y=1\mid x,V)=h(x)$ avec $h$ maximiseur : le verdict ne sert à rien. En dessous, diminuer la justesse des acceptés et augmenter celle des refusés, en gardant $m$ constant. C’est toujours possible : les capacités disponibles sont $U(m)$ et $E[1-z]-m+U(m)$, toutes deux au moins $U(m)-b$ par faisabilité. Le verdict devient partout inutile ou nuisible. Aucune sélection qui le favorise ne garantit mieux. ∎

La quantité $b-E[zp]$ est la covariance moyenne **à question fixée**. Le seuil concerne le signe garanti, pas la taille du gain, et suppose des probabilités de population. Un taux empirique par question n’est pas une valeur exacte de $z$.

**Extension à plusieurs verdicts, sans contrainte de sens.** Pour un signal fini $j$ dont on autorise le reclassement, posons $z_j(x)=P(V=j\mid x)$ et $b_j=P(Y=1,V=j)$. Deux essais suffisent pour garantir un gain strict si et seulement si le vecteur $b$ est hors du convexe $\{E[zh]:0\le h\le1\}$. Dedans, la justesse peut ne dépendre que de la question. Dehors, un hyperplan séparateur donne des scores $s_j\in[0,1]$ tels que $s\cdot b>\sup_{0\le h\le1,\ E h=m}E[h(s\cdot z)]$ : séparer sur la tranche $E h=m=\sum_j b_j$ puis normaliser les scores. Garder la première réponse avec probabilité $s_{V_1}$, sinon prendre la seconde. Le gain vaut $s\cdot b-E[p(s\cdot z)]>0$. ∎

## 2. La meilleure garantie avec un plafond de calcul ou de dérive

Notons $a(x)$ et $c(x)$ les probabilités de justesse parmi les acceptés et les refusés. Si la sélection fait passer l’acceptation de $z$ à $z+d$, son gain est $E[d(a-c)]$. On impose $0\le d\le D(z)$, où $D$ est concave, nulle aux extrémités et au plus $1-z$.

**Théorème 2.** Trier les questions une seule fois par $z$ décroissant. Dans cet ordre, remplir les deux colonnes suivantes, en utilisant le même ordre pour les ex æquo :

- $a_*$ : masse $b$ sous les poids des questions multipliés par $z$ ;
- $c_*$ : masse $m-b$ sous ces mêmes poids multipliés par $1-z$.

Chaque colonne vaut 1 jusqu’à sa frontière, puis 0, avec fraction éventuelle. La meilleure garantie est

$$
\max_{0\le d\le D}\ \min_{a,c\ \mathrm{compatibles}} E[d(a-c)]
=\max\{0,E[D(a_*-c_*)]\}.
$$

**Preuve.** Pour $d=D$, le prix par unité de masse correcte acceptée, $D(z)/z$, décroît au sens large ; celui d’une unité correcte refusée, $D(z)/(1-z)$, croît au sens large, par concavité. Les deux remplissages minimisent donc ensemble le gain. Si $b>U(m)$, le premier dépasse le remplissage de la section 1 et le second s’arrête avant : $a_*\ge c_*$ là où $0<z<1$. Contre cette loi, aucun $d$ ne bat $D$. Sinon, s’abstenir est optimal par le théorème 1. ∎

Pour $d=D$, remplir les deux colonnes dans l’ordre inverse donne aussi la borne supérieure exacte. Pour un autre $d(x)$ fixé, il suffit de trier séparément par $d/z$ croissant et $d/(1-z)$ décroissant pour le minimum, puis d’inverser pour le maximum. Les questions à verdict constant ne contribuent pas au gain.

**Calcul.** Avec au plus $K$ essais, $D_K(z)=1-(1-z)^K-z$ : aucune règle ne peut obtenir d’acceptation si tous les essais sont refusés. Prendre le premier accepté, sinon le dernier, atteint cette borne concave.

**Dérive.** Si la divergence KL de la nouvelle loi vers l’ancienne est limitée à $\varepsilon$ **par question**, ajouter le plafond $D_\varepsilon(z)=\max\{d\in[0,1-z]:\mathrm{kl}(z+d\Vert z)\le\varepsilon\}$, avec $\mathrm{kl}$ la divergence de Bernoulli. Cette réduction est exacte sur la loi jointe réponse-verdict puisque les lois conditionnelles au verdict ne changent pas. Sur la réponse seule, elle est exacte si le verdict est déterministe et donne sinon une borne supérieure de la divergence. La convexité jointe de la KL rend la frontière supérieure concave. Le minimum des deux plafonds reste concave et s’obtient en mélangeant la sélection et le tirage initial selon la question. Ce résultat ne traite pas une contrainte KL moyenne.

## 3. Répéter peut faire régresser. Comment préserver le gain ?

**Théorème 3.** Appliquons à chaque tour la règle « premier accepté, sinon dernier », sans mélange ni plafond KL. Si chaque élève imite exactement cette loi avec le même vérificateur déterministe, $t$ tours à $K$ essais équivalent à $K^t$ essais initiaux pour la loi de sortie, pas pour le coût. **Preuve :** la masse rejetée devient sa puissance $K$ à chaque tour, sans changement des lois internes aux deux catégories. ∎

Le minimum garanti face au départ peut donc croître sans que la justesse réelle augmente à chaque tour. Voici deux mondes mathématiques, pas des mesures de Qwen4. Les questions ont pour poids $(1/5,4/5)$ et pour probabilités d’acceptation $(1/4,3/4)$. Dans les deux mondes $a=(0,1)$ ; seul $c$ change. Tous deux ont $m=3/4$, $b=3/5>U(m)=9/16$. [Contre-exemple](../../audit/verifier_minimax_exact.json)

| Essais équivalents | Acceptation, deux mondes | Justesse si $c=(1,0)$ | Justesse si $c=(0,3/4)$ |
|---:|---:|---:|---:|
| 1 | 65,00 % | 75,00 % | 75,00 % |
| 2 | 83,75 % | 86,25 % | 78,75 % |
| 4 | 93,36 % | 86,02 % | 79,92 % |
| 8 | 98,00 % | 82,00 % | 80,00 % |

Table: Même historique d’acceptation, sens de progression opposés après le premier tour. [Contre-exemple](../../audit/verifier_minimax_exact.json)

**Remède à cible fixe.** Soit $Q$ une loi sélectionnée qui garantit un gain $G>0$ face à $P$. Pour $P_s=(1-s)P+sQ$ et $s<t$ dans $[0,1]$, la linéarité donne $A(P_t)-A(P_s)\ge(t-s)G$, où $A$ désigne la justesse. Si les élèves réels sont à distance de variation totale au plus $e_s,e_t$ de leurs cibles sur la loi jointe question-réponse, retrancher $e_s+e_t$. **Le pas reste certifié si son gain dépasse les deux erreurs cumulées.** Mélanger des lois de sortie ne revient pas à interpoler des poids LoRA.

## Conséquence pour le prochain essai

Avec deux réponses indépendantes par question, une seule vérité auditée suffit en moyenne pour estimer le gain : $E[Y_1(V_1-V_2)]=b-E[zp]$. On peut même éviter l’audit quand les verdicts concordent : la contribution est alors nulle, mais la question reste dans le dénominateur. Ce test ne nécessite pas de connaître $z(x)$. Il exige une référence de vérité distincte du vérificateur étudié et mesure le sélecteur avant distillation, pas l’élève.

[Contrôle exact](../../benchmarks/verifier_minimax_exact.py) : sur trois types de questions, énumération des sommets compatibles pour 49 couples de moments et cinq plafonds d’essais. Les deux extrêmes et la borne minimax coïncident avec les formules ; ce calcul fini ne remplace pas les preuves. [Vérification exacte](../../benchmarks/verifier_minimax_exact.py) [Fractions et résultats](../../audit/verifier_minimax_exact.json).

Cadre connexe : [classification minimax sous contraintes de moments](https://www.jmlr.org/papers/v24/22-0339.html). La note étudie une sélection binaire spécifique, sans revendication de priorité générale.
