"""Notebook EDA : données de développement et cinq commentaires sous chaque image."""

from pathlib import Path
import nbformat as nbf

ROOT=Path(__file__).resolve().parents[1]


def main():
    cells=[]
    def md(text):cells.append(nbf.v4.new_markdown_cell(text.strip()))
    def code(text):cells.append(nbf.v4.new_code_cell(text.strip()))
    md("""
# HumanForYou — 05 : analyse exploratoire approfondie

L'EDA utilise **exclusivement le développement** : X_A, X_B, y et groupes sont chargés par `load_development()`. Le consolidé complet, les sources brutes et les matrices du test ne sont pas utilisés pour les analyses. Le découpage reste figé. Aucune imputation statistique, sélection définitive ou modélisation n'est effectuée.

Ce notebook est créé pour le projet à partir des notions demandées : statistiques descriptives, analyses univariée/bivariée/multivariée, corrélations, contingences et critique des interprétations. Le support officiel `WS_Exploratory_Data_Analysis_Etudiant.ipynb` n'a pas été fourni : on ne prétend pas l'avoir consulté. Les consignes de l'utilisateur suffisent pour réaliser ce workshop appliqué.

Sélectionner **Python (HumanForYou)**, redémarrer et exécuter dans l'ordre. Chaque figure est suivie immédiatement de ses cinq commentaires. Les calculs couvrent toutes les données de développement, pas un échantillon illustratif du test.
""")
    code("""
from pathlib import Path
import sys, html, inspect
import pandas as pd
from IPython.display import display, Markdown, HTML, Image

ROOT=next((p for p in [Path.cwd(),*Path.cwd().parents] if (p/'docs/inventaire_donnees.json').is_file()),None)
if ROOT is None:raise FileNotFoundError('Ouvrir depuis HumanForYou ou notebooks.')
assert Path(sys.prefix).resolve()==(ROOT/'.venv').resolve(),'Choisir Python (HumanForYou)'
sys.path.insert(0,str(ROOT/'src'))
from eda_analysis import DevelopmentEDA,quantitative_stats,departure_rates,grouped_categorical_test,holm_adjust

eda=DevelopmentEDA(ROOT)
print('Développement :',eda.x.shape,'; groupes :',eda.group.nunique())
print('Aucune donnée de test chargée pour l’analyse.')

def source_of(function):
    display(HTML('<details><summary>Voir le code de cette étape</summary><pre>'+html.escape(inspect.getsource(function))+'</pre></details>'))

def show_figures(phase):
    labels=['Ce que le graphique représente','Ce que nous observons','Hypothèses possibles','Limites de l’interprétation','Utilité pour HumanForYou']
    keys=['represente','observation','hypothese','limites','utilite']
    for item in eda.catalog:
        if item['phase']==phase:
            display(Markdown('### '+item['titre']))
            display(Image(filename=str(ROOT/item['image']),width=1150))
            display(Markdown((chr(10)*2).join(f'{i}. **{label} :** {item[key]}' for i,(label,key) in enumerate(zip(labels,keys),1))))
""")
    md("""
## 1. Workshop de statistiques descriptives

**Moyenne** = somme / nombre renseigné. **Médiane** = centre de la série triée. **Mode** = modalité la plus fréquente ; plusieurs valeurs peuvent être ex æquo. Si chaque mesure continue est unique, toutes sont modales mais aucun mode dominant n'est informatif. Les modes complets et leur fréquence sont exportés.

**Variance échantillon** = somme des écarts à la moyenne au carré / `(n−1)`. Son unité est au carré. **Écart-type** = racine de la variance, dans l'unité initiale. Le choix `ddof=1` est explicite. Minimum/maximum décrivent les extrêmes observés. **Q1/Q2/Q3** sont les quantiles 25/50/75 % ; Q2 est la médiane. **IQR = Q3−Q1**. Pandas utilise ici l'interpolation linéaire pour les quantiles.

Fréquence = effectif d'une modalité ; proportion = fréquence / effectif du dénominateur annoncé. Pour les catégories, le tableau inclut les NA sous une étiquette d'affichage `<Manquant>`, sans remplir les données. Un code de satisfaction 1–4 reste ordinal : la moyenne des codes n'est pas interprétée comme une quantité à intervalles égaux.

Les quatre constantes sont décrites en tableau, sans histogrammes inutiles. Chaque autre quantité possède histogramme/boxplot et chaque catégorie un countplot. Les badges sont des mesures de présence, pas une productivité. Les noms et unités ambiguës du sujet restent explicités dans le dictionnaire.
""")
    code("""
display(eda.descriptives_and_univariate().round(5))
display(eda.outputs['constantes_developpement'])
display(eda.outputs['frequences_categories'])
source_of(quantitative_stats)
show_figures('univariee')
""")
    md("""
## 2. Cible : effectifs, proportions et contexte

La cible 2016 est décrite uniquement sur le développement. Les ~15 % et ~4 000 salariés du sujet sont un contexte approximatif ; ils ne doivent pas être confondus avec la taille du développement ou un chiffre réel certifié. L'écart à 15 % est exprimé en **points de pourcentage**, pas en variation relative.

Un déséquilibre de classes demande d'examiner précision, rappel et métriques adaptées plus tard. La proportion majoritaire seule n'indique pas une capacité à détecter un départ. Aucun modèle n'est entraîné ici et aucune métrique n'est calculée sur le test.
""")
    code("""
display(eda.target_analysis())
show_figures('cible')
""")
    md("""
## 3. Analyse bivariée : taux correctement calculés

Les quantités sont comparées par classe avec boxplots et histogrammes dont la densité est normalisée **dans chaque classe** : les deux groupes n'ont pas le même effectif. Les effectifs, moyennes, médianes et écarts en unités métier sont exportés.

Pour une catégorie, `taux = partants de cette catégorie / tous les salariés de cette catégorie`. Ce n'est pas la part de cette catégorie parmi les partants. Chaque barre indique n, départs et groupes distincts g. Un repère `*` signale n<30 ou g<10 comme prudence descriptive, pas un seuil de significativité. Les groupes peuvent compter dans plusieurs catégories si leurs copies diffèrent par le manque ou certaines mesures : ne pas additionner les g.

Les histogrammes et taux décrivent les salariés ; ils ne rendent pas les copies indépendantes. On n'ajoute pas d'intervalle de confiance naïf ni de test t sur les 3 528 lignes.
""")
    code("""
display(eda.bivariate())
display(eda.outputs['comparaisons_quantitatives_attrition'])
source_of(departure_rates)
show_figures('bivariee')
""")
    md("""
## 4. Pearson, Spearman, multicolinéarité, chi-deux et V de Cramér

**Pearson** décrit une relation linéaire, entre −1 et 1. **Spearman** décrit une relation monotone via les rangs et convient aussi à des niveaux ordonnés sans supposer des écarts égaux. Les NA sont exclus paire par paire ; les effectifs de paires sont disponibles. Les constantes n'ont pas de corrélation définie. Une corrélation faible n'exclut ni interaction, ni effet non linéaire, ni utilité prédictive.

Les matrices complètes sont exportées, les figures restent ciblées et les pairplots ne couvrent que trois variables. **Multicolinéarité** : plusieurs entrées portent une information très redondante, parfois une identité algébrique. Le seuil |r|≥0,8 est un repère descriptif, pas une règle de suppression. Les coefficients affichés sont arrondis ; consulter les valeurs complètes avant de parler d'égalité.

Le **chi-deux** compare les effectifs d'une contingence aux attendus sous indépendance. Une p-value mesure la compatibilité du résultat avec ce modèle nul, pas la probabilité qu'il soit vrai. Ici, on utilise une seule observation par groupe de profils, uniquement si toutes les copies ont la même valeur renseignée. Aucun NA n'est rempli depuis une autre copie. Les groupes incomplets ou divergents sont exclus pour la variable concernée ; leurs comptes sont affichés.

Le test asymptotique sans correction de continuité est exécuté seulement si tous les attendus sont ≥5 et les deux classes présentes. Sinon, p et V restent non rapportés. L'indépendance entre groupes reste une hypothèse sur ce jeu généré, pas une preuve acquise. Le **V de Cramér** décrit une taille d'association nominale, sans signe ni causalité. **Holm** ajuste les p-values de la famille effectivement testée pour limiter les rejets dus aux comparaisons multiples. Alpha 0,05 est exploratoire et ne sélectionne pas les variables.

Association, significativité, importance pratique et causalité sont quatre notions distinctes. Un petit p n'implique pas un grand effet ni un levier RH ; un p non concluant ne prouve pas l'absence d'association.
""")
    code("""
display(eda.associations().style.format({'p_brut':'{:.4g}','p_Holm':'{:.4g}'},na_rep='Non calculé'))
display(eda.outputs['redondances_pearson'])
display(eda.outputs['identites_badgeages'])
source_of(grouped_categorical_test)
source_of(holm_adjust)
show_figures('associations')
""")
    md("""
## 5. Plusieurs caractéristiques et facteurs de confusion

Les graphiques conditionnent les comparaisons sur le niveau, le métier ou la satisfaction. Les tableaux donnent les tailles de chaque strate/classe. Le croisement présence/satisfaction utilise des bandes descriptives ≤8 h, >8–9 h et >9 h ; le croisement évolution/satisfaction conserve l'ambiguïté promotion/augmentation et ne transforme pas les bandes en prédicteurs définitifs.

Un **facteur de confusion** peut contribuer à la fois à la caractéristique étudiée et au départ ; une tendance globale peut donc changer dans des sous-groupes. Une **interaction** signifie que la relation varie selon le contexte. Ces graphiques permettent de formuler ces hypothèses, sans les démontrer ni ajuster une procédure causale. Les cellules peu représentées sont signalées et un taux inconnu n'est jamais affiché comme zéro.
""")
    code("""
display(eda.multivariate())
display(eda.outputs['multi_taux_presence_satisfaction'])
for name in ['multi_monthly_income_job_level','multi_years_at_company_job_role','multi_AverageDailyHours_job_satisfaction']:
    display(eda.outputs[name])
show_figures('multivariee')
""")
    md("""
## 6. Synthèse, hypothèses et informations insuffisantes

Les observations confirmées sont les comptes, distributions, écarts et taux calculés dans le développement. Les explications en termes de conditions de travail, de rémunération ou de parcours restent des hypothèses ; les raisons des NA, la causalité et les performances futures ne sont pas établies.

Les noms personnels et les groupes ne deviennent pas des variables X. Aucune donnée n'est imputée, retirée ou plafonnée. Une borne de code/ratio n'est pas automatiquement un plafonnement de mesure ; un maximum salarial ne prouve pas une censure. La satisfaction et la performance peuvent aussi refléter des biais d'évaluation.

Les variables ne sont pas définitivement sélectionnées sur corrélations ou p-values. Les décisions seront testées par validation croisée groupée sur développement, avec les mêmes plis pour A/B ; le test final reste réservé. L'exposition globale des audits antérieurs reste une limite déjà documentée, sans nouvelle utilisation du test dans cette EDA.
""")
    code("""
display(eda.finalize())
print('Figures exportées et commentées :',len(eda.catalog))
print('Variables étudiées :',len(eda.x.columns),' ; données du test analysées :',eda.summary['test_data_read_for_analysis'])
print('Rapport complet : docs/RAPPORT_EDA.md')
print('Statistiques, contingences, commentaires et synthèses : results/metrics/eda/')
print('Contrôle d’intégrité et exécution : docs/verification_etape_07.json')
""")
    md("""
**Questions du jury :** Pourquoi pas de moyenne interprétée des codes nominaux ? Leurs numéros ne sont pas des quantités. Pourquoi pas de p-values sur tous les salariés ? Les profils répétés violent une indépendance naïve. Pourquoi exclure un groupe incomplet du chi-deux ? Pour ne pas imputer une copie depuis une autre et garder une unité définie. Pourquoi les taux ne suffisent-ils pas à recommander une hausse de salaire ? Des facteurs de poste/carrière et le mécanisme de génération peuvent expliquer le contraste. Pourquoi ne pas supprimer les variables faiblement corrélées ? Des relations non linéaires et interactions restent possibles ; l'utilité prédictive se juge dans les plis, pas sur ce seuil seul.

Les explications détaillées, erreurs rencontrées et tests figurent dans `docs/ETAPE_07_PEDAGOGIE.md`. Sources officielles : [SciPy chi2_contingency](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.chi2_contingency.html), [association](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.contingency.association.html), [pandas corr](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.corr.html), [NIST asymétrie](https://www.itl.nist.gov/div898/handbook/eda/section3/eda35b.htm), [R p.adjust](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/p.adjust.html) et [Seaborn pairplot](https://seaborn.pydata.org/generated/seaborn.pairplot.html). Voir la bibliographie annotée.
""")
    notebook=nbf.v4.new_notebook(cells=cells)
    notebook.metadata.kernelspec={'display_name':'Python (HumanForYou)','language':'python','name':'humanforyou'}
    notebook.metadata.language_info={'name':'python','version':'3.12.10'}
    for i,c in enumerate(notebook.cells):c.id=f'eda-{i:02d}'
    nbf.validate(notebook)
    nbf.write(notebook,ROOT/'notebooks/05_EDA_HumanForYou.ipynb')


if __name__=='__main__':main()
