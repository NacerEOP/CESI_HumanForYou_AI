# Vérifications de l'intégration Nacer — 16 décembre 2026

**50 tests réussis**, zéro échec, zéro test ignoré, dans l'environnement de
référence. Ils regroupent les 37 contrôles ML/contrat/chargement précédents et
13 cas pour l'intégration Ollama. Rapport : `sam_ml/docs/tests_integration.xml`
dans SAM ; ce XML de développement n'est pas nécessaire au kit.

La chaîne utilise les **vrais modèles figés A et C**, un service ML HTTP local,
le backend et un **Ollama simulé** respectant son protocole natif (`/api/tags`,
`/api/chat`, `stream:false`). Le serveur simulé est une fixture de test et n'est
pas livré comme substitut à un LLM.

Contrôles effectués : probabilités et seuils identiques au chargeur de référence ;
profil confirmé nécessaire ; message libre sans déclenchement du ML ; refus des
rôles système envoyés par le navigateur et des identifiants ; résultat transmis au
LLM sans les caractéristiques détaillées ; score conservé si Ollama échoue ;
réponse d'outil inattendue jamais exécutée ; CORS ; appels depuis le client TypeScript.

TypeScript **6.0.2** valide `frontend/api.ts` ; Node **24.14.1** exécute ce client
dans les tests. La syntaxe JavaScript de la page de démonstration est contrôlée.

Ollama n'était **pas joignable** sur le poste de vérification. Aucun LLM n'a été
téléchargé ou exécuté. Le modèle choisi par Nacer, ses réponses réelles et le
build/visuel de son frontend complet restent à vérifier sur son PC, avec
`python integration/verifier_services.py --chat`.

A/C, leurs seuils et le test réservé sont inchangés. Aucun entraînement n'est
lancé par le kit. Le backend est un exemple local, sans streaming, avec historique
géré par le frontend. Les réponses du LLM peuvent contenir des erreurs : le bloc
structuré `prediction` constitue la référence chiffrée.
