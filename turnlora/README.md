# TurnLoRA 0.1.2 · mémoire personnelle locale

**Usage recommandé :** stocker les valeurs importantes par `/remember clé = valeur`, relire par `/get clé`, vérifier la provenance et laisser la capture d’épisodes désactivée pour les usages sensibles. Le [rejeu de deux sessions](../audit/turnlora/updates.json) montre une limite : sur 263 tours libres, le parseur ne crée aucun champ structuré. Avec les épisodes activés, le routeur automatique ne retrouve la réponse actualisée que dans 2/16 cas positifs et ne s’abstient dans aucun des 6 cas négatifs. La mémoire ne doit pas décider seule.

Le [test de transfert](../audit/turnlora/scale.json) vérifie aussi [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) sur huit chaînes connues, pas sur la compréhension des deux sessions. Les tests de rappel libre complets restent limités aux modèles 135M et 0,5B.

**Modèles quantifiés :** créer le connecteur avec `Connector(model, tok, memory, stepwise=True)`. En INT8 dynamique, les états dépendent de la forme de l'appel. Sur [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28), la compilation en une passe restitue [1/8 valeur](../audit/turnlora/int8.json). Celle qui suit le chemin de génération restitue [8/8](../audit/turnlora/int8-stepwise.json), puis [56/56 autres valeurs](../audit/turnlora/int8-confirm.json). Compter environ 11 Go de RAM. La qualité générale de cette conversion INT8 n'a pas été évaluée. `generate_slot` désactive la pénalité de répétition du modèle : avec la valeur par défaut de Qwen2.5-0.5B, [60/64 valeurs](../audit/turnlora/native.json) seulement étaient restituées, contre 64/64 sans elle.

[Article anglais](../papers/06-turnlora/main.pdf) · [Résultats](../audit/turnlora/summary.json) · [Contrôles natifs](../audit/turnlora/integration.json)

La bibliothèque traite chaque message utilisateur avec `Session.turn`. Elle mémorise des champs courts, construit un adaptateur de rang au plus deux dans la tête de sortie du modèle, réutilise les facteurs si la version n'a pas changé et les retire de la requête suivante. Pas d'optimiseur ni de modification des poids de base. L'archive durable est le texte, pas un modèle dérivé. Il s'agit d'un prototype local pour champs personnels et citations, pas d'un entraînement continu général.

## Essayer avec un petit modèle

Python 3.10+ et `curl`. Dans le dossier du dépôt, installer `python -m pip install ./turnlora`, ou installer la roue fournie à la place. Les poids ne sont pas inclus. Le premier téléchargement nécessite un accès à Hugging Face ; la boucle de conversation est ensuite locale.

```sh
python -m turnlora.fetch .turnlora --only smol
python -m turnlora --model .turnlora/smol --db .turnlora/perso.sqlite
```

```text
Mon projet est TurnLoRA.
Quel est mon projet ?
/remember projet = Darwin Research Initiative
/get projet
/keys
/forget projet
/get projet
/clear
/quit
```

Pour changer de modèle, exécuter `python -m turnlora.fetch .turnlora --only qwen`, puis `python -m turnlora --model .turnlora/qwen --db .turnlora/perso.sqlite`. Conserver un champ avant de quitter pour tester le transfert. `--lazy` reporte le calcul au premier rappel. Sans `--db`, fermeture = perte de la base en mémoire vive. Par défaut `--episodes` est désactivé.

## Intégration dans un hôte

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from turnlora import Connector, Memory, Session
from turnlora.native import generate_slot

path = '.turnlora/smol'
model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True)
tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
store = Memory()  # RAM, pas de transcription par défaut
connector = Connector(model, tok, store)
session = Session(connector, 'local')  # identité fixée par l’application
try:
    print(session.turn('Ma ville est Lyon.').mode)
    print(session.turn('Quelle est ma ville ?').text)
    print(generate_slot(session, 'ville'))  # génération native, aucun repli texte
    session.forget('ville')
finally:
    session.clear_cache()
    store.close()
```

`Session.turn` attend exclusivement un tour utilisateur, jamais une réponse de modèle, un document externe ou un résultat d'outil. Les commandes de la CLI sont locales. L'intégration ne se branche pas d'elle-même sur le compte, le chat courant ou d'autres applications. Elle accepte un décodeur causal Transformers à tête linéaire, sur un seul appareil, avec gabarit de chat et EOS. Le connecteur place le modèle en inférence et désactive ses gradients : fournir une instance dédiée. Sérialiser les requêtes. Les tests CPU FP32 portent sur SmolLM2-135M-Instruct et Qwen2.5-0.5B-Instruct. Ne pas supposer la compatibilité avec les services API, les modèles répartis, vLLM, les projections quantifiées ou un modèle plus grand sans essai.

## Ce que fait chaque voie

- **Champs.** `Mon … est …`, `Ma … est …`, `Je m'appelle …`, `Je préfère …`, `My … is …`, `I prefer …` et `/remember clé = valeur` suivent des règles explicites, pas un extracteur sémantique. Le dernier champ gagne. Le modèle reçoit une question canonique par clé. Il voit la valeur pendant la compilation, pas dans la requête de rappel. La voie `literal-lora` décode avec des matrices fixes ; `literal-fallback` renvoie le texte si la compilation, le budget de 23 tokens de valeur ou le décodage échoue. `generate_slot` n'utilise pas ce repli. Les facteurs de `Patch.factors(head)` donnent `B, A` et l'échelle est 1 : `W_eff = W + B @ A`. Ne jamais fusionner ces matrices de rappel dans le modèle global : elles n'ont de sens que pour leur requête canonique.
- **Questions libres.** `auto` reste sur le modèle initial pour les messages ordinaires. Une demande explicite de champ inconnu n'invente pas de valeur. Avec `--episodes`, les énoncés non structurés ne se terminant pas par `?` peuvent aussi être conservés. Pour certaines questions personnelles libres, `auto` montre un extrait brut marqué `unverified-extract`. Ce n'est jamais une preuve. Les modes `direct` et `quote` demandent respectivement une citation brute et son rejeu par LoRA sur les questions. `text` place la première note dans le contexte. `lora` transfère l'état final de ce contexte avec un adaptateur de rang un ; il ne garantit que le premier token et nécessite deux préremplissages. `base` neutralise la recherche libre, pas les commandes explicites. Le banc à une session évalue les voies séparées. Le test `updates.py` utilise le routeur `auto` pour l’ingestion et compare les voies lors de la lecture finale.
- **Coût.** Pour lire un champ sans génération, utiliser `store.get(owner, key)`. C'est la voie la plus simple. La compilation de rang deux nécessite un passage avec la valeur et une petite pseudoinverse. Le cache garde au plus 32 adaptateurs par session. La taille rapportée exclut modèles, textes, clés de requête, cache KV et calculs transitoires.

## Confidentialité et limites

Utiliser un dossier privé et une base distincte par compte. SQLite est en clair, sans authentification intégrée. La CLI crée les fichiers privés sous Unix. Par défaut, seuls les formats de clés et jetons `sk-`, `ghp_`, `gho_`, `hf_` et `bearer …` sont refusés. Les adresses e-mail, les longues suites de chiffres et les mots « secret » ou « password » sont acceptés. `Memory(sensitive=None)` ou `--no-secret-filter` désactive ce filtre ; un autre motif compilé peut le remplacer. Il ne détecte pas tous les secrets. Le propriétaire est imposé par l'hôte, jamais choisi par le modèle. Vérifier `reply.mode` et montrer la provenance. Ne pas exécuter d'action à partir d'un souvenir. Ne pas présenter un extrait comme une réponse vérifiée. L'oubli `/forget clé` retire une entrée ; il ne recherche pas les doublons dans les autres épisodes. `/clear` efface les entrées de ce propriétaire. L'effacement est logique, pas une garantie sur les sauvegardes ni sur la RAM d'autres sessions. Fermer les anciennes sessions avant de remplacer la base ou le modèle. Capacité par défaut : 128 champs et, sur consentement, 128 épisodes limités à 1 600 caractères chacun. Les notes ne remplacent pas l'historique multi-tour de l'application.

## Reproduire depuis la racine

```sh
python -m turnlora.fetch .turnlora
python -m turnlora.check .turnlora
python -m turnlora.benchmark .turnlora
python -m turnlora.quote_check .turnlora
python -m turnlora.direct .turnlora
python -m turnlora.kv_check .turnlora
python -m turnlora.updates .turnlora
# Complément facultatif : environ 3 Go de poids supplémentaires
python -m turnlora.fetch .turnlora --only large
python -m turnlora.scale .turnlora .turnlora/large
# Qwen2.5-7B INT8 : environ 15 Go de poids et 11 Go de RAM
python -m turnlora.fetch .turnlora --only seven
python -m turnlora.quantized .turnlora .turnlora/seven
python -m turnlora.quantized .turnlora .turnlora/seven --stepwise
python -m turnlora.quantized .turnlora .turnlora/seven --confirm
python -m turnlora.cold_start .turnlora/seven
python -m turnlora.kernel_bench
python -m turnlora.native_check .turnlora
(cd papers/06-turnlora && latexmk -norc -pdf -halt-on-error main.tex)
```

`fetch.py` épingle [SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac), [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) et [LongMemEval nettoyé](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/tree/98d7416c24c778c2fee6e6f3006e7a073259d48f). Exécuter dans un répertoire d'entrées neuf. Aucun poids ni dialogue n'est livré. Tests avec Python 3.12, PyTorch CPU 2.15 et Transformers 4.57.3. Le banc écrit les résultats sous `audit/turnlora/`. Les diagnostics de citation et KV impriment leurs agrégats. `-1` dans les tableaux indique une métrique non applicable. Les résultats `slot` sont des tests de copie d'une valeur connue, jamais des réponses à des questions ouvertes. L'option interne `--capture` des scripts d'évaluation est facultative et nécessite Qualia.
