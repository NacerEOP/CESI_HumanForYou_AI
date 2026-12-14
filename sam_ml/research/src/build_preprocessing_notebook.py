"""Notebook pédagogique de l’étape 8 et documentation théorique associée."""
import nbformat as nbf
from merge_datasets import ROOT

def build():
    cells=[]
    def md(s):cells.append(nbf.v4.new_markdown_cell(s.strip()))
    def code(s):cells.append(nbf.v4.new_code_cell(s.strip()))
    def treatment(title,*items):
        labels=['Objectif','Notion théorique','Méthodes existantes','Avantages et inconvénients','Méthode choisie',
                'Justification HumanForYou','Code Python','Explication du code','Exemple avant/après','Résultats réels','Tests','Limites']
        if len(items)!=12:raise ValueError('Douze éléments pédagogiques attendus')
        md('## '+title+'\n\n'+'\n\n'.join(f'{i}. **{label}**\n\n{text}' for i,(label,text) in enumerate(zip(labels,items),1)))
    md('''# HumanForYou — 06 : Data Preprocessing

Étape 8 officiellement autorisée. Ce notebook teste des **prétraitements**, pas des classifieurs. Il réutilise les 3 528 observations et 1 176 groupes du développement et les cinq folds figés. Le test de 882 observations reste réservé : aucune valeur de ce test n’est chargée pour l’analyse.

Les explorations/audits historiques ont déjà porté globalement sur le jeu ; il serait faux de prétendre que le test a toujours été totalement aveugle. Son isolement prospectif est respecté. Graine 42 et affectations inchangées. Aucun dataset global prétransformé n’est exporté.

Ouvrir avec **Python (HumanForYou)** et exécuter dans l’ordre. Les exemples individuels sont des sorties locales de travail, non destinées à une nouvelle publication sans revue des droits.''')
    code('''from pathlib import Path
import sys,inspect,html,json
import pandas as pd
from IPython.display import display,HTML,Markdown,Image
ROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'src/merge_datasets.py').is_file())
assert Path(sys.prefix).resolve()==(ROOT/'.venv').resolve(),'Sélectionner Python (HumanForYou)'
sys.path.insert(0,str(ROOT/'src'))
from preprocess_validation import PreprocessingValidation,CONFIGS,learned_parameters,assert_training_statistics
from development_protocol import make_preprocessor,OrdinalDomainValidator,NonEmptyMedianImputer,NominalModeImputer
from model_templates import make_model_pipeline,METRICS
validation=PreprocessingValidation(ROOT)
print('Développement :',validation.b.shape,'; groupes :',validation.controls.group_id.nunique())
print('Aucun fichier de test chargé pour l’analyse.')
def source_of(function):
    display(HTML('<details><summary>Lire le code utilisé</summary><pre>'+html.escape(inspect.getsource(function))+'</pre></details>'))
def show_figure(slug):
    item=next(r for r in validation.catalog if r['id']==slug)
    display(Image(filename=str(ROOT/item['image']),width=1150))
    display(Markdown((chr(10)*2).join(f'{i}. **{key} :** {item[key]}' for i,key in enumerate(['objectif','observation','justification','limites'],1))))''')
    treatment('1. Cleaning, preprocessing, sélection et organisation du code',
        'Passer de tables structurellement fiables à des représentations numériques utilisables par plusieurs familles de modèles, sans fuite entre les plis.',
        '**Cleaning** corrige noms, types et incohérences attestées ; il était terminé sans remplir statistiquement les NA. **Preprocessing** apprend des paramètres de représentation : valeurs d’imputation, catégories et échelles. **Feature Selection** choisit des entrées ; distinguer une exclusion déterministe (ID) d’un choix appris par performance, encore non fait.',
        'Appliquer des opérations manuelles, des fonctions isolées ou une composition sklearn. Le nettoyage déterministe peut précéder la séparation ; un traitement qui apprend la distribution doit rester dans l’apprentissage du pli.',
        'Les scripts isolés sont lisibles mais peuvent appliquer une médiane globale ou désaligner des lignes. Une composition conserve les mêmes étapes entre apprentissage et validation ; elle ne dispense pas de vérifier les schémas.',
        '`ColumnTransformer` affecte des blocs à des colonnes ; chaque bloc est un `Pipeline` ordonné. Le futur pipeline complet contiendra le preprocessor puis l’estimateur. Une nouvelle instance est créée dans chaque fold.',
        'La référence A conserve 21 variables professionnelles. Les exports historiques A/B de 27/38 colonnes restent intacts ; les sélections expérimentales sont lues depuis le JSON déjà validé et contrôlées contre le code.',
        '`prep = make_preprocessor(X_train, family="linear")` construit un objet non ajusté. `prep.fit(X_train)` apprend, `prep.transform(X_train)` et `prep.transform(X_validation)` appliquent les mêmes règles.',
        '`fit()` estime et mémorise des paramètres ; `transform()` utilise ces paramètres sans réapprentissage ; `fit_transform(X_train)` combine les deux sur l’apprentissage. **Ne jamais appeler fit_transform sur la validation.** La fonction de construction lit les noms/types, sans calculer une médiane sur tout le développement.',
        'Le salaire devient une valeur centrée/échelonnée dans le pipeline linéaire, et reste dans ses unités dans le pipeline arbre après imputation. Les métiers deviennent des indicatrices numériques dans les deux.',
        'Le code ci-dessous construit le dictionnaire de 42 lignes : 38 colonnes sources/agrégées, cible et trois contrôles. Les exclusions et variantes sont explicites ; dimensions avant encodage A/B/C/D/E = 21/31/22/24/3.',
        'Le chargeur vérifie les empreintes et l’alignement ; les tests bloquent cible, identifiants, groupe, partition, variables personnelles et constantes dans les premières sélections professionnelles.',
        'Exclure âge, genre et statut matrimonial ne supprime pas les proxys : métiers, salaire, expérience et non-réponse peuvent encore introduire des biais. Pas de PCA ni sélection automatique par corrélation.')
    code('''dictionary=validation.dictionary()
display(HTML('<div style="overflow-x:auto;max-width:100%;font-size:12px">'+dictionary.to_html(index=False,escape=True)+'</div>'))
source_of(make_preprocessor)''')
    treatment('2. Vérification réelle à l’intérieur des cinq folds',
        'Vérifier chaque variante et configuration sans utiliser la validation pour ajuster une statistique.',
        'Le **Data Leakage** survient si une information de validation/test contribue à apprendre le traitement ou à sélectionner la procédure. Le groupage évite aussi qu’un profil RH répété soit des deux côtés.',
        'Un prétraitement global avant CV serait plus court mais contaminant. Réajuster à chaque train est la procédure retenue. La séparation par groupes remplace une stratification naïve par ligne.',
        'Les schémas peuvent légitimement varier entre folds si les catégories apprises diffèrent ; le train et sa validation doivent avoir exactement les mêmes noms et la même largeur. Les niveaux ordinaux déclarés peuvent être fixés sans apprendre des catégories de validation.',
        'Neuf variantes × six configurations × cinq folds. Les six configurations couvrent standard/robuste, arbres, mode/explicite et masques NA. Toutes sont des tests fonctionnels, pas des configurations classées par performance.',
        'Réutiliser les indices déjà figés garantit la même cohorte pour A–E et les sensibilités. La graine 42 n’est pas recherchée ou modifiée.',
        '`prep.fit(train)` puis `train_transformed=prep.transform(train)` et `val_transformed=prep.transform(validation)`. Les indices pandas sont conservés avec `set_output(transform="pandas")`.',
        'La boucle vérifie séparément les médianes, modes et paramètres de scaling calculés depuis train. Un hash des paramètres avant/après transformation doit rester identique, même après mutation d’une copie de validation. Les matrices ne sont pas conservées entre folds.',
        'Les trains contiennent 2 823 lignes, sauf le fold 3 : 2 820. Les validations ont 705 lignes, sauf fold 3 : 708. Chaque validation conserve 114 départs et tous les groupes restent entiers.',
        'Les tableaux calculés ci-dessous donnent les dimensions par fold/variante/configuration et leur synthèse. Les résultats complets sont exportés en CSV, sans matrices transformées globales.',
        'Conservation des lignes et cibles, ordre par traitement individuel/lot, schéma unique, valeurs finies, zéro groupe partagé, immutabilité des paramètres, catégories synthétiques inconnues correctement gérées.',
        'Réussir ces contrôles garantit le fonctionnement observé, pas la performance prédictive ou la validité externe. Aucune comparaison d’algorithmes n’est effectuée.')
    code('''dimensions=validation.validate_folds()
display(dimensions.groupby(['variant','configuration']).agg(features_before=('features_before','first'),features_after_min=('features_after','min'),features_after_max=('features_after','max'),nonfinite=('nonfinite_after','sum')))
print('Ajustements de preprocessors dans les folds :',len(dimensions))
source_of(assert_training_statistics)''')
    treatment('3. Imputation quantitative : médiane et comptages',
        'Compléter une entrée quantitative pour le modèle sans inventer une mesure originale ni supprimer toute sa ligne.',
        '**Moyenne** = somme / nombre renseigné ; sensible aux extrêmes. **Médiane** = centre des valeurs triées ; moins sensible aux grandes valeurs. L’imputation remplace un manque par une estimation conditionnée au train, pas par la vérité du salarié.',
        'Suppression, moyenne, médiane, groupe, KNN ou prédiction. Les méthodes complexes demandent davantage d’hypothèses et de validation ; elles ne sont pas nécessaires comme premier traitement de ces rares NA.',
        'Médiane simple, reproductible et robuste ; elle réduit la variabilité et peut créer une concentration artificielle, modifier corrélations et incertitudes. Elle ne résout pas les mécanismes MAR/MNAR ni les biais de non-réponse.',
        '`SimpleImputer(strategy="median", keep_empty_features=True)` via sa sous-classe qui **bloque une quantité entièrement vide dans le train**, car sa médiane n’est pas connue. Aucun zéro monétaire fabriqué.',
        'NumCompaniesWorked et TotalWorkingYears sont discrets dans les fichiers. Une médiane décimale serait une représentation estimée possible pour le modèle, sans prétendre mesurer 1,5 entreprise ; nous ne l’arrondissons pas arbitrairement. Le tableau vérifie si ce cas apparaît réellement.',
        '`imputer.fit(train[columns])` ; `imputer.statistics_` contient les médianes. Le preprocessor réutilise ces valeurs pour les NA de train et de validation.',
        'Le nombre de valeurs imputées est calculé séparément dans les deux sous-ensembles. Aucun CSV n’est modifié ; les valeurs connues restent inchangées avant scaling. Un masque de manque peut préserver l’information qu’une estimation a été faite.',
        'Sur le train du fold 1, NumCompaniesWorked : NA→1 ; TotalWorkingYears : NA→10. Les exemples ci-dessous proviennent du vrai développement et sont conservés localement, sans identifiant affiché.',
        'Les médianes fractionnaires de comptage sont comptées dans tous les ajustements. Les statistiques apprises des cinq folds pour A sont affichées sans additionner les répétitions entre variantes.',
        'Exemples fictifs avec médiane 1,5, train inchangé, validation extrême sans effet sur les paramètres, erreur sur colonne entièrement vide ; vérification indépendante des médianes réelles dans 270 ajustements.',
        'Aucune valeur imputée n’est une mesure certifiée. Aucun horaire journalier manquant n’est rempli et aucune cible inconnue n’est remplacée.')
    code('''imputation_examples,scaling_examples=validation.examples_and_figures()
display(imputation_examples)
reference_stats=validation.imputations.query('variant=="A" and configuration=="tree_mode"')
display(reference_stats[reference_stats.missing_train.gt(0)|reference_stats.missing_validation.gt(0)])
display(validation.counts.query('variant=="A" and configuration=="tree_mode"'))
source_of(NonEmptyMedianImputer)''')
    treatment('4. Notes ordinales et indicateurs de manque',
        'Préserver les niveaux autorisés et distinguer une note inconnue d’une note moyenne.',
        'Une variable **ordinale** possède un ordre, mais la distance psychologique entre 1 et 2 n’est pas nécessairement celle entre 3 et 4. Une satisfaction manquante peut venir du refus ou de la collecte, sans permettre d’inférer la réponse.',
        'Mode parmi les notes connues du train ; catégorie manquante explicite suivie d’un One-Hot ; masques NA. La moyenne ou une médiane intermédiaire peut produire une fausse note : elle n’est pas retenue pour les scores.',
        'Le mode respecte l’échelle mais renforce sa modalité dominante. L’explicite ne prétend pas connaître la réponse, mais ajoute des colonnes et peut encoder le comportement de non-réponse. Les indicateurs peuvent être utiles ou stigmatisants.',
        'Mode comme référence ; explicite comme alternative. Domaines 1–4 pour les scores, 1–5 pour niveau d’étude/hiérarchie, 0–3 pour actions avec la réserve documentaire initiale. La validation du domaine ne calcule aucune statistique.',
        'Les enquêtes sont facultatives et les évaluations managériales peuvent être biaisées. La stratégie explicite réserve les colonnes de tous les niveaux autorisés plus manque, même si un niveau n’est pas présent dans un train.',
        '`OrdinalDomainValidator` contrôle et convertit les codes entiers ; l’imputeur mode bloque si aucune note n’est connue. L’explicite remplit par `Non renseigne`, puis encode les niveaux déclarés. `isna()` construit les masques optionnels.',
        'Les indicatrices de niveaux absents restent à zéro : cela ne crée aucune observation 1/2 de performance. Une note hors domaine déclenche une erreur, y compris en validation. Les masques sont calculés avant imputation et ne nécessitent pas de paramètre appris.',
        'Fold 1 : JobSatisfaction comporte dix NA dans train ; le mode 4 les remplace, faisant passer l’effectif de 866 à 876 pour la note 4. La stratégie explicite conserve ces dix non-réponses dans leur catégorie.',
        'La figure suivante est construite depuis les données réelles du train du fold 1. Le tableau des stratégies et nombres de NA figure dans statistiques_imputation.csv.',
        'Notes invalides bloquées, manque ordinal entièrement vide traité explicitement, mode parmi valeurs existantes, catégorie manquante reconnue même si le train n’avait pas de NA ; tests fictifs et vérifications réelles.',
        'Garder une seule colonne numérique ordinale suppose une forme d’espacement exploitable par le modèle linéaire ; l’alternative One-Hot relâche cette hypothèse. Aucune performance ne départage encore les stratégies.')
    code('''source_of(OrdinalDomainValidator)
show_figure('ordinal_imputation')
display(pd.read_csv(validation.metrics/'effets_imputation_ordinal.csv'))''')
    treatment('5. Encodage des catégories : métier, domaine, département, déplacements',
        'Transformer des textes en nombres sans attribuer une hiérarchie artificielle aux métiers ou services.',
        '**Label Encoding** attribue un entier à chaque classe, adapté notamment à une cible mais trompeur pour des métiers. **Ordinal Encoding** conserve un ordre déclaré, sans prouver des écarts égaux. **One-Hot** crée une colonne binaire par catégorie.',
        '**Frequency Encoding** remplace une catégorie par sa fréquence apprise sur train ; des catégories différentes peuvent devenir identiques. **Target Encoding** utilise la moyenne de y par catégorie : il peut fuiter la réponse et exige un protocole de cross-fitting à l’intérieur du train. Aucun des deux n’est appliqué ici.',
        'One-Hot évite de ranger les professions mais élargit la matrice et peut rendre certains blocs redondants. Les modèles linéaires régularisés peuvent gérer ce codage complet ; supprimer automatiquement une catégorie changerait l’interprétation des inconnus.',
        '`OneHotEncoder(handle_unknown="ignore", sparse_output=False, drop=None)` après imputation nominale au mode. Une colonne nominale entièrement vide reçoit une sentinelle textuelle, sans disparition ni faux zéro de catégorie.',
        'Les dimensions restent modestes. BusinessTravel possède un ordre sémantique mais est codée en One-Hot initialement, pour ne pas supposer une distance Rarely/Frequently.',
        '`encoder.categories_` expose les catégories apprises du train ; `get_feature_names_out()` donne leurs colonnes. Une catégorie inconnue devient un bloc de zéros, sans être assimilée à une catégorie connue.',
        'Le traitement texte normalise pd.NA en np.nan pour l’API de l’imputeur. Les catégories nominales sont apprises uniquement sur train ; les domaines ordinaux prédéclarés sont une autre source d’information, explicitement signalée dans le tableau.',
        'Les exemples ci-dessous montrent les indicatrices pour JobRole, EducationField, Department et BusinessTravel. Leurs blocs complets apparaissent dans les noms de caractéristiques exportés.',
        'Le tableau distingue les catégories réellement inconnues dans la validation et un test volontairement synthétique ajoutant une nouvelle catégorie. Dans le premier passage réel, aucun inconnu nominal n’a été observé, ce qui ne remplace pas le test artificiel.',
        'Transformation avec nouvelle catégorie, conservation de largeur train/validation, noms uniques, maintien d’une nominale entièrement manquante. Les paramètres restent identiques après transformation d’une validation modifiée.',
        'Un bloc de zéros peut manquer d’information et ne signifie pas une catégorie neutre. Frequency/Target Encoding et réduction complexe sont écartés de cette référence, sans affirmer leur inutilité générale.')
    code('''display(validation.encoding_examples)
display(pd.read_csv(validation.metrics/'categories_inconnues_validation.csv').groupby('variable').unknown_real_validation_values.max())
display(validation.encoded.query('variant=="A" and fold==1 and configuration=="linear_standard_mode"'))
source_of(NominalModeImputer)''')
    treatment('6. Standardisation, normalisation, robustesse et logarithme',
        'Comparer des variables d’unités différentes pour les modèles linéaires, sans redéfinir les valeurs originales.',
        '**StandardScaler :** z=(x−μ_train)/σ_train, avec σ calculé en ddof=0. **MinMaxScaler :** (x−min_train)/(max_train−min_train), intervalle [0,1] sur train si étendue non nulle. **RobustScaler :** (x−médiane_train)/IQR_train, quartiles 25/75 % par défaut. Une échelle nulle est gérée par l’API sans division par zéro.',
        '**Logarithme :** log1p(x)=ln(1+x), défini pour x>−1, comprime les fortes valeurs et change la forme de distribution. **Normalisation L2** d’une ligne : x/√(Σx²), répond à une question de direction/profil différente du MinMax ; elle n’est pas appliquée aux unités RH.',
        'Standard sensible aux extrêmes ; Robust moins sensible à leur influence sur le centre/échelle, sans les supprimer ; MinMax dépend du minimum/maximum et peut produire des valeurs hors [0,1] sur validation ; log1p change l’interprétation. Standard/Robust ne rendent pas la distribution normale.',
        'Imputer avant scaling. Standard pour linéaire, Robust en alternative ; aucun scaler pour arbres. MinMax et log1p sont seulement illustrés sur train fold 1.',
        'Le salaire atteint des montants bien supérieurs à l’ancienneté. Une échelle comparable facilite l’optimisation et la régularisation linéaires ; les coupures d’arbres n’exigent pas de standardisation. Aucune winsorisation ou suppression d’extrême.',
        '`Pipeline([("imputer", ...), ("scaler", StandardScaler())])` ; pour les figures, chaque scaler est fit sur le train du fold 1, puis applique ses paramètres au reste.',
        '`mean_`, `scale_`, `center_` sont vérifiés contre le train imputé. L’écart-type descriptif ddof=1 de l’EDA et celui du scaler ddof=0 ont des conventions différentes. Aucun paramètre n’est appris sur validation.',
        'Fold 1 : salaire 193 280 INR, μ≈63 933 et σ≈45 696 donne z≈2,831 ; ancienneté 5 ans donne z≈−0,341. Le signe négatif signifie sous la moyenne d’ancienneté, pas une ancienneté négative.',
        'Le tableau et les deux figures comparent les mêmes lignes avant/après ; les montants sont en INR/mois selon CESI. Le nombre éventuel de valeurs de validation hors [0,1] est calculé, sans les plafonner.',
        'Centres/échelles du train vérifiés à chaque fit ; modifier la validation ne change pas les paramètres ; aucun scaler dans les blocs d’arbres ; valeurs finies conservées.',
        'Ces représentations n’ont aucune performance prédictive comparée à ce stade. La standardisation des codes ordinaux suppose toujours leur représentation numérique ; l’explicite One-Hot reste une alternative.')
    code('''display(scaling_examples.round(6))
show_figure('scaling_monthly_income')
show_figure('scaling_years_at_company')''')
    treatment('7. Futurs modèles, biais de sélection et arrêt de l’étape',
        'Préparer les objets et le protocole d’évaluation, sans entraîner de classification avant l’étape 9.',
        'Le `Pipeline` complet doit être fit sur chaque train : il entraîne d’abord ses transformations puis son estimateur. Une validation utilisée de façon répétée pour choisir variables/modèles/hyperparamètres entraîne un biais de sélection, même sans contamination directe de paramètres.',
        'Dummy prior, régression logistique, arbre, Random Forest et Gradient Boosting sont disponibles comme objets non ajustés. class_weight peut être None/balanced pour les estimateurs compatibles. Gradient Boosting reçoit éventuellement des sample_weight calculés sur y_train, pas un paramètre class_weight inexistant.',
        'Plus d’essais augmente le coût et la chance de sélectionner une configuration favorable par hasard. Une CV imbriquée groupée sépare sélection interne et évaluation externe, au prix de nombreux fits et d’une variabilité restante.',
        'Référence professionnelle A, comparaison préspécifiée avec/sans badgeages et mêmes folds. Mesurer Precision, Recall et F1 pour Yes, Balanced Accuracy, ROC-AUC, Average Precision, temps et stabilité. Aucun objectif arbitraire de score, aucun choix de seuil ici.',
        'Un faux positif pourrait stigmatiser à tort un salarié ; un faux négatif manque un besoin de rétention. Aucun usage RH défavorable ou diagnostic individuel n’est justifié. Les biais seront étudiés avec effectifs et incertitude, pas supprimés par simple retrait de trois variables.',
        '`make_model_pipeline(frame, model="logistic", class_weight=None)` construit un objet. Le code suivant **n’appelle jamais fit** sur un classifieur. Aucun SMOTE ; un éventuel rééchantillonnage devra être à l’intérieur du train du pli.',
        'Les critères de classes positives sont explicites. La comparaison exploratoire utilise les folds figés, en journalisant tous les essais. Une optimisation limitée pourra garder ces cinq folds externes et construire seulement des plis internes groupés dans leurs trains, sans changer les fichiers existants.',
        'Exemple de budget à discuter pour les meilleurs candidats : au plus deux familles et six configurations incluant toutes les décisions de sélection, trois plis internes et cinq externes : au plus 180 fits internes + 10 refits externes. Aucun de ces entraînements n’a lieu maintenant.',
        'Seuls les prototypes non ajustés et un rapport de validation fonctionnelle sont produits. Le générateur horaire est inconnu ; le workshop officiel et les droits restent ouverts. Les modèles ne sont ni classés ni sélectionnés.',
        'Objets non ajustés contrôlés ; paramètres class_weight compatibles et métriques testés ; invariants des folds et intégrité des fichiers vérifiés dans le rapport de tests séparé.',
        'Le test n’est pas un outil de sélection. Le notebook final sera consolidé plus tard. Aucune publication GitHub nouvelle, aucun changement de visibilité ou d’historique sans autorisation.')
    code('''templates=validation.future_templates()
display(templates)
print('Métriques futures :',METRICS)
source_of(make_model_pipeline)
summary=validation.finalize()
display(pd.Series({k:v for k,v in summary.items() if k!='configurations'}))
print('Rapport : docs/RAPPORT_PREPROCESSING.md')
print('Tests et noyau neuf : docs/verification_etape_08.json')''')
    md('''## Sources et apprentissage personnel

Documents : rapport, dictionnaire HTML, tableaux détaillés dans results/metrics/preprocessing/, protocole des modèles et bibliographie. Exemples individuels locaux dans preprocessing_local/, non publiés. Sources officielles consultées : [SimpleImputer](https://scikit-learn.org/stable/modules/generated/sklearn.impute.SimpleImputer.html), [OneHotEncoder](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html), [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html), [RobustScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.RobustScaler.html), [MinMaxScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.MinMaxScaler.html), [validation imbriquée](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html).

À savoir expliquer au jury : pourquoi une médiane de train peut différer entre folds ; pourquoi dix NA ne sont pas dix notes moyennes ; pourquoi un One-Hot inconnu devient zéro ; pourquoi z<0 est normal ; pourquoi 270 prétraitements ne sont pas 270 modèles ; pourquoi la séparation des groupes et le pipeline sont deux protections complémentaires ; pourquoi un score de sélection est optimiste après de nombreux essais.''')
    notebook=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'humanforyou','display_name':'Python (HumanForYou)','language':'python'},'language_info':{'name':'python','version':'3.12.10'}})
    for i,c in enumerate(cells):c.id=f'preprocess-{i:02d}'
    path=ROOT/'notebooks/06_Preprocessing.ipynb';nbf.write(notebook,path)
    prose=[]
    for cell in cells:
        prose.append(cell.source if cell.cell_type=='markdown' else '```python\n'+cell.source+'\n```')
    (ROOT/'docs/ETAPE_08_PEDAGOGIE.md').write_text('\n\n'.join(prose)+'\n',encoding='utf-8')
    return path

if __name__=='__main__':print(build().name)
