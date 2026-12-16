# Vérifications de la livraison complète — 14 décembre 2026

Mise à jour du 16 décembre : le backend Ollama et le client TypeScript sont
ajoutés. **50 tests réussissent désormais**, dont les 37 précédents. Le rapport
XML est actualisé ; le périmètre réel (Ollama simulé, vrais modèles A/C) est décrit
dans [VERIFICATIONS_OLLAMA.md](VERIFICATIONS_OLLAMA.md). Les preuves historiques
ci-dessous documentent aussi la première livraison.

Cette révision complète la première livraison : **les deux poids et leurs manifestes
sont désormais inclus dans Git**, avec le code de recherche nécessaire. Leur
publication a été demandée explicitement par Sam. Les originaux restent inchangés.

## Contrôles réellement exécutés

- **37 tests d'intégration logicielle réussis**, zéro échec, zéro test ignoré.
  Rapport : [tests_integration.xml](tests_integration.xml).
- **206 tests unitaires de recherche réussis**, 30 intégrations historiques non
  exécutées. Rapport : [tests_research.xml](tests_research.xml). Les petits fits
  fictifs de ces tests ne relancent pas les campagnes sur les données du projet.
- Python 3.12.10 ; scikit-learn 1.9.1 ; Pandas 3.1.2 ; NumPy 2.5.5 ; SciPy 1.18.1 ;
  Joblib 1.6.0 ; Pytest 9.2.0. Environnement d'origine utilisé pour les vérifications.
- Modèles et manifestes contrôlés par leurs SHA-256 d'origine avant chargement.
  Paramètres effectifs, classes et caractéristiques vérifiés. Transformations de
  dimension 38 pour A et 39 pour C, avant le classifieur.
- Probabilités strictement identiques entre le module de compatibilité livré et
  le module original, dans deux processus séparés, sur les deux profils fictifs.
- Hash des modèles en mémoire inchangé après prédiction ; hash des fichiers
  inchangé. Aucun réajustement des modèles livrés et aucun seuil modifié.
- API réellement appelée en HTTP sur un port local temporaire. Contrôle du bon
  index de classe positive, du seuil inclusif exact, des schémas, catégories inconnues,
  valeurs manquantes admissibles et refus des modèles/manifestes altérés.
- Le pont chatbot ne laisse passer que les deux outils autorisés et leurs arguments
  validés. Une erreur de service reste une erreur, sans score de remplacement.
- Absence de journalisation des requêtes et réponses vérifiée par les tests HTTP.
- Notebook de démonstration exécuté sur les seuls profils fictifs, sans fit.
- Copie propre des fichiers préparés pour Git testée dans un dossier temporaire,
  sans accès au projet original : **37 tests ML/chatbot et 206 tests unitaires de
  recherche réussis**. Les 203 fichiers du manifeste ont été vérifiés avant et
  après ces tests, avec les poids inclus. Aucune dépendance à un chemin personnel.

SHA-256 du contrat de livraison `models.json` :

```text
3b4529fb2d0f5fb85f8d39f2b9e13d8779fd917130a0681432e03ef4da0fb2d3
```

L'ajout du chemin des manifestes au contrat a changé son empreinte par rapport à
la première livraison. Les poids, manifestes d'origine, seuils et paramètres n'ont
pas changé. Les copies de recherche et manifestes d'origine conservent leurs octets.
Le contrat d'inférence est imposé en LF pour être portable sous Git.

`DISTRIBUTION_MANIFEST.json` répertorie les fichiers livrés, tailles et SHA-256.
`tools/verify_distribution.py` les vérifie sans charger les Joblib. Il s'agit de
contrôles d'intégrité, pas de signatures cryptographiques ni d'une garantie de droits.

## Périmètre et limites

Les CSV individuels, OOF, folds individuels, test réservé, secrets, environnements
virtuels, archives ZIP, anciens poids et supports de cours tiers ne sont pas ajoutés.
Les notebooks de recherche sont exportés sans sorties ni pièces jointes.

Le backend Ollama et le client TypeScript sont désormais fournis. La conversation
a été testée via HTTP avec les vrais modèles A/C et un Ollama simulé. Le vrai LLM
et le frontend complet de Nacer restent à valider sur son poste.
Le test final reste fermé et aucune métrique de test final n'est annoncée.
