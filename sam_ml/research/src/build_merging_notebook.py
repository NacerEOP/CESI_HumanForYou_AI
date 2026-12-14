"""Construire le notebook de fusion sans afficher de lignes du test final."""

from pathlib import Path
import nbformat as nbf

ROOT=Path(__file__).resolve().parents[1]


def main():
    cells=[]
    def md(text): cells.append(nbf.v4.new_markdown_cell(text.strip()))
    def code(text): cells.append(nbf.v4.new_code_cell(text.strip()))
    md("""
# HumanForYou — 04 : fusion et séparation protégée

Les trois tables RH nettoyées et les indicateurs annuels de badgeage sont rapprochés par `employee_id`. Les noms harmonisés de l'étape 4 sont utilisés. Le consolidé ne reçoit aucune imputation statistique. Une séparation commune A/B est ensuite figée par groupes de profils, sans modèle ni transformation apprise.

**Test final réservé :** les contrôles de constitution vérifient taille, classes et groupes ; ils ne servent pas à analyser les relations du test ou à choisir un modèle. Aucune ligne de test n'est affichée. Les exemples individuels de ce notebook appartiennent au développement. Le test n'était pas inconnu lors des audits globaux antérieurs ; cette limite reste déclarée.

Choisir **Python (HumanForYou)**, redémarrer le kernel puis exécuter dans l'ordre. Une réexécution réutilise les affectations figées ; changer les données ou la politique bloque au lieu de redessiner le test.
""")
    code("""
from pathlib import Path
import sys, inspect, html, json
import pandas as pd
from IPython.display import display, HTML

ROOT=next((p for p in [Path.cwd(),*Path.cwd().parents] if (p/'docs/inventaire_donnees.json').is_file()),None)
if ROOT is None: raise FileNotFoundError('Ouvrir depuis HumanForYou ou notebooks.')
assert Path(sys.prefix).resolve()==(ROOT/'.venv').resolve(), 'Choisir Python (HumanForYou)'
sys.path.insert(0,str(ROOT/'src'))
from merge_datasets import DatasetMerging, left_join_checked, create_groups, split_groups, load_development

fusion=DatasetMerging(ROOT)
def source_of(function):
    display(HTML('<details><summary>Code de cette étape</summary><pre>'+html.escape(inspect.getsource(function))+'</pre></details>'))
print('Quatre sources contrôlées par leurs empreintes, aucune transformation statistique apprise.')
""")
    md("""
## 1. Jointures et cardinalités : notions

| Jointure | Clés conservées | Conséquence pour HumanForYou |
|---|---|---|
| INNER | Seulement celles des deux côtés | Risque de perdre un salarié RH sans réponse à une enquête |
| LEFT | Toutes celles du tableau de référence gauche | Préserve la cohorte RH et sa cible ; c'est le choix principal |
| RIGHT | Toutes celles du tableau de droite | Pourrait introduire un salarié sans ligne RH/cible |
| FULL OUTER | Union des deux ensembles | Adapté au diagnostic des correspondances, pas à une cible inventée |

**One-to-One** : une ligne par clé dans chaque table, comme RH et évaluation annuelle. **One-to-Many** : une ligne RH peut avoir plusieurs journées de badgeage ; une jointure quotidienne multiplierait les lignes RH et la cible. **Many-to-Many** : plusieurs entrées et sorties pour une même personne produisent un produit de combinaisons si l'on oublie la date. L'étape 5 a utilisé personne+date puis agrégé à une ligne annuelle ; la présente étape revient à une cardinalité one-to-one.

Les démonstrations sur des sous-ensembles réels apparaissent après la réservation du test afin de choisir exclusivement des salariés de développement. Les absences créées par ces sous-ensembles illustratifs ne sont pas présentées comme des défauts des fichiers complets.
""")
    md("""
## 2. Audit des clés avant fusion

Les clés doivent être du même type chaîne, renseignées et uniques. Comparer les effectifs ne suffit pas : deux ensembles de même taille peuvent contenir des personnes différentes. Six jointures externes par paires mesurent `both`, `left_only`, `right_only`. Les identifiants non appariés sont enregistrés localement, sans supprimer ni inventer de salarié.
""")
    code("""
display(fusion.audit_matches())
display(pd.read_csv(fusion.metrics/'audit_cles.csv'))
print('Rapport individuel éventuel : results/metrics/fusion/identifiants_non_apparies.csv (local).')
""")
    md("""
## 3. Trois LEFT JOIN contrôlés

La table générale est la référence parce qu'elle porte Attrition. Managers, enquête puis badgeages sont ajoutés par clé, jamais par ordre des lignes. `validate='one_to_one'` interdit de multiplier les personnes. Les collisions de noms hors clé sont refusées plutôt que masquées par des suffixes.

Après chaque jointure : mêmes lignes, mêmes identifiants dans le même ordre et même cible textuelle cellule par cellule. La non-correspondance est distinguée d'un NA déjà présent dans la source d'enquête. Aucun tableau complet de valeurs n'est affiché ici avant la séparation.
""")
    code("""
display(fusion.merge())
print('Consolidé (lignes, colonnes) :',fusion.summary['merged_shape'])
print('Variables de A / B hors identifiant et cible :',len(fusion.a_columns),len(fusion.b_columns))
source_of(left_join_checked)
""")
    md("""
## 4. Chronologie et risques de fuite

Les timestamps d'entrée/sortie sont contrôlés intégralement en 2015. Le manager est daté de février 2015 et l'enquête de juin 2015 selon CESI. Les variables RH sont décrites comme une photographie de 2015, sans horodatage individuel de disponibilité : l'absence d'information postérieure explicite ne permet pas de certifier toute la chaîne de collecte indépendamment.

Attrition 2016 est exclue des prédicteurs et des signatures de groupes ; employee_id, groupe et partition restent des clés de contrôle, pas des entrées du modèle. Aucun score de corrélation avec la cible n'est recherché sur le futur test. Les futurs imputations, scalers, encodages appris et sélections de variables devront être ajustés sur train au sein des plis de développement.
""")
    code("""
display(fusion.temporal_checks())
print('Registre des 38 prédicteurs : results/metrics/fusion/provenance_temporelle_predictors.csv')
""")
    md("""
## 5. Séparation stratifiée au niveau des groupes

Le split de référence 80/20 par lignes ferait courir un risque de contamination entre les copies synthétiques. On utilise donc les 22 caractéristiques complètes déjà fixées pendant l'audit pour construire les mêmes 1 470 noyaux de trois, sans cible, identifiant, imputation ou badgeage. Une signature SHA-256 donne un identifiant de groupe stable ; le hash n'est pas une variable prédictive.

On contrôle ensuite que la cible est cohérente dans chaque groupe pour effectuer la stratification. On ne sépare jamais les membres d'un groupe selon leur réponse. Comme tous les groupes ont trois salariés, réserver 20 % des groupes réserve exactement 20 % des personnes. `train_test_split(..., stratify=labels_groupes, random_state=42)` s'applique aux unités de groupe ; aucune recherche de graine n'est menée.

Les deux versions utilisent la même affectation : A = RH/managers/satisfaction, B = A + onze badgeages. La cible No/Yes est encodée séparément en 0/1 sans réponse inconnue inventée. Les constantes et variables personnelles restent présentes pour traçabilité ; leur usage final sera décidé sur le développement.
""")
    code("""
display(fusion.split_and_export())
print('Groupes communs entre développement et test : 0')
print('Une seule affectation pour A et B, graine :',fusion.summary['seed'])
print('Affectations locales : data/processed/split_assignments.csv')
print('Verrou et empreintes : data/processed/split_manifest.json')
source_of(create_groups)
source_of(split_groups)
""")
    md("""
## 6. Exemples réels de jointures et réconciliation des salariés

Les trois personnes choisies ci-dessous proviennent exclusivement du développement. La gauche illustre les deux premières, la droite les deux dernières : leur intersection et union diffèrent parce que l'on a volontairement restreint les sources pour la démonstration. Sur les fichiers complets, les correspondances ont été contrôlées séparément.

La réconciliation de trois salariés compare ensuite chaque cellule fusionnée à sa source RH, manager, enquête ou badgeage ; elle couvre toutes les variables, pas seulement l'identifiant.
""")
    code("""
dev_ids=fusion.assignments.loc[fusion.assignments.partition.eq('development'),'employee_id'].head(3).tolist()
left=fusion.sources['general_data.csv'].set_index('employee_id').loc[dev_ids[:2],['age','attrition']].reset_index()
right=fusion.sources['manager_survey_data.csv'].set_index('employee_id').loc[dev_ids[1:],['job_involvement']].reset_index()
for mode in ['inner','left','right','outer']:
    print(mode.upper(),'JOIN — sous-ensembles réels de développement')
    display(left.merge(right,on='employee_id',how=mode,validate='one_to_one',indicator=True))
checks=pd.read_csv(fusion.metrics/'controles_exemples_developpement.csv',dtype={'employee_id_developpement':'string'})
print('Cellules source/fusion comparées :',len(checks),' ; toutes identiques :',checks.identique.all())
display(checks.groupby('source',sort=False).head(3))
""")
    md("""
## 7. Test final isolé : usage à partir de maintenant

Les fichiers de `data/processed/final_test/` ne servent plus à l'EDA, aux imputations, à l'échelle, aux variables, aux algorithmes, aux hyperparamètres ou au seuil. Les comptes de classes affichés auparavant sont seulement un contrôle de stratification, pas un score de généralisation.

Le consolidé complet reste un artefact de traçabilité. Pour toute prochaine étape, utiliser `load_development()` : cette fonction ne lit aucun fichier final_test. X ne contient pas les identifiants, y est séparé et les identifiants/groupes servent à contrôler les plis. La validation croisée devra conserver les groupes même dans le développement.

Une réexécution recharge les affectations figées sans relancer le tirage. Les exports et la politique sont protégés par comparaison d'empreintes ; un changement bloque au lieu d'écraser silencieusement. Cette protection est méthodologique et logique, pas une prétendue restriction de droits Windows.

Le jeu complet a déjà été audité et exploré avant ce découpage : il ne peut pas être présenté comme totalement aveugle depuis l'origine. La séparation réserve désormais des groupes sans recouvrement, mais n'est ni une validation externe ni une cohorte temporelle indépendante.
""")
    code("""
summary=fusion.finalize()
X_A_dev,X_B_dev,y_dev,controls_dev=load_development(ROOT)
print('Développement uniquement :',X_A_dev.shape,X_B_dev.shape,y_dev.shape,controls_dev.shape)
print('A est exactement la partie RH de B :',X_A_dev.equals(X_B_dev[X_A_dev.columns]))
print('IDs et cible exclus des entrées X :',not {'employee_id','attrition','group_id','partition'}.intersection(X_B_dev.columns))
print('Rapport : docs/RAPPORT_FUSION.md')
print('Aucune imputation statistique, aucun modèle entraîné.')
source_of(load_development)
# Fermer le contexte contenant le consolidé ; garder uniquement le développement.
del fusion
""")
    md("""
**Questions du jury :** Pourquoi LEFT ? La cible définit la cohorte de référence, une enquête manquante ne doit pas retirer un salarié. Pourquoi validate ? Une clé répétée multiplierait les lignes et la cible. Pourquoi stratifier les groupes ? Pour maintenir les proportions de classe sans partager des profils clonés. La cible construit-elle les groupes ? Non ; elle sert seulement à contrôler la cohérence et à stratifier les groupes déjà définis. Pourquoi ne pas prétendre à une indépendance totale ? Le jeu est généré, une seule cohorte est disponible et des analyses globales ont déjà eu lieu. Comment comparer A et B ? Mêmes personnes, y, groupes, partitions et protocole de validation ; seule l'ajout de badgeages doit changer.

Pédagogie : `docs/ETAPE_06_PEDAGOGIE.md`. Rapport : `docs/RAPPORT_FUSION.md`. Vérification réelle : `docs/verification_etape_06.json`. Données et affectations de test : locales et exclues de Git. Aucune ligne du test affichée dans ce notebook.

Références : [pandas.merge](https://pandas.pydata.org/docs/reference/api/pandas.merge.html), [train_test_split](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html) et [validation par groupes](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data).
""")
    notebook=nbf.v4.new_notebook(cells=cells)
    notebook.metadata.kernelspec={'display_name':'Python (HumanForYou)','language':'python','name':'humanforyou'}
    notebook.metadata.language_info={'name':'python','version':'3.12.10'}
    for i,c in enumerate(notebook.cells):c.id=f'merging-{i:02d}'
    nbf.validate(notebook)
    nbf.write(notebook,ROOT/'notebooks/04_Fusion_Datasets.ipynb')


if __name__=='__main__':main()
