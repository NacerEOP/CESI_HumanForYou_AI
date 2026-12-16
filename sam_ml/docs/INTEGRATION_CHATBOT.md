# Raccordement du chatbot local

Actualisation Ollama du 16 décembre : un backend prêt à lancer est maintenant
livré dans `integration/backend.py`, avec client TypeScript et page de démo.
Commencer par [DEMARRAGE_NACER.md](DEMARRAGE_NACER.md). L'adaptateur d'outils décrit
ci-dessous reste disponible pour une autre orchestration ; le backend fourni
calcule le score depuis le profil confirmé avant la reformulation par Ollama.

La livraison contient tout ce qui est nécessaire **côté ML** : pipelines entraînés,
prétraitements appris, seuils, classes de compatibilité, API, contrat et tests.
Elle contient également l'adaptateur d'outils à intégrer au backend du LLM. Le
serveur LLM, son modèle de langue et le frontend seront ceux de votre équipe.

## Échanges entre composants

1. Le frontend transmet le message au backend du chatbot.
2. Le backend peut demander une réponse générale au LLM local, sans appel au ML.
3. Pour une simulation demandée par l'utilisateur, le backend recueille les
   caractéristiques du contrat et propose au LLM les outils autorisés.
4. Si le LLM renvoie un appel `predict_attrition_a` ou `predict_attrition_c`, le
   backend valide ses arguments avec `dispatch_tool_call` et appelle l'API ML.
5. Le backend renvoie le résultat structuré au LLM pour formuler une réponse,
   puis au frontend. Il conserve les nombres exacts du résultat comme référence.

Le LLM ne peut pas exécuter du Python arbitraire avec ce connecteur : seuls les
deux noms de fonctions sont acceptés. Les informations manquantes ne doivent
jamais être inventées par le LLM. Le backend doit demander confirmation des
caractéristiques extraites du dialogue avant une simulation.

## Adaptation à votre serveur LLM

Depuis un backend Python dont le dossier `sam_ml` est importable :

```python
from chatbot.bridge import SYSTEM_INSTRUCTIONS, tool_definitions, dispatch_tool_call

# Fournir ces schémas à l'API de tool calling de votre serveur LLM local.
tools = tool_definitions()
system_prompt = SYSTEM_INSTRUCTIONS

# Après réception ET confirmation d'un appel d'outil structuré :
resultat = dispatch_tool_call(nom_outil, arguments_json)

# Injecter resultat comme résultat de l'outil dans l'historique du LLM.
# La forme exacte du message dépend de l'API du serveur LLM retenu.
```

`arguments_json` contient uniquement les caractéristiques, sans enveloppe
`features` : le nom de l'outil détermine A ou C. Les schémas exigent tous les champs,
autorisent `null` là où le pipeline sait le traiter et interdisent les clés en plus.
Un exemple complet d'arguments est la propriété `features` de `examples/request_A.json`.

Cet adaptateur Python importe le validateur du service et ses bibliothèques de
référence. Si le backend a un environnement incompatible, conserver cet adaptateur
dans l'environnement ML ou reproduire uniquement les schémas JSON côté backend,
puis appeler `/predict` en HTTP. Le backend ne doit jamais charger lui-même le Joblib
avec une autre version de scikit-learn.

Pour un backend JavaScript, la requête HTTP minimale côté serveur est :

```javascript
const response = await fetch('http://127.0.0.1:8081/predict', {
  method: 'POST',
  headers: {'Content-Type': 'application/json'},
  body: JSON.stringify({model: 'A', features: formulaireConfirme}),
  signal: AbortSignal.timeout(30000),
});
if (!response.ok) throw new Error('Simulation ML indisponible');
const prediction = await response.json();
```

Les schémas d'outils exportés sont aussi dans `../chatbot/tools.json` et les
instructions dans `../chatbot/SYSTEM_PROMPT.txt` : le backend de l'équipe peut les
lire sans importer aucune bibliothèque ML. L'enveloppe de tool calling doit être
adaptée à l'API du LLM local retenu. Aucun fournisseur n'est supposé installé.

## Contrôles à conserver

Le backend décide quels outils sont accessibles, valide la requête et gère les
erreurs/délais. Une erreur de l'outil ne doit pas déclencher une réponse inventée.
Le frontend affiche clairement « simulation académique » et le statut du service.
Il n'envoie aucun nom, identifiant, genre, âge ou statut matrimonial aux outils ML.
Les descriptions du LLM ne sont pas des explications SHAP : aucune cause individuelle
n'est calculée par ce service. Le modèle de langue peut reformuler les limites et
les résultats, sans prétendre identifier les raisons d'un départ.

Le service ML écoute sur `127.0.0.1`. Dans des conteneurs ou sur plusieurs machines,
l'adresse ne désigne plus nécessairement le même hôte : prévoir un déploiement
réseau privé adapté avec authentification et TLS avant de changer cette architecture.

Le raccordement HTTP et le connecteur d'outils sont testés. La conversation complète
ne peut pas encore être testée sans le serveur LLM et le frontend de l'équipe.
