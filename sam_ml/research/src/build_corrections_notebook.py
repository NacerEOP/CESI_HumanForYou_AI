"""Notebook complémentaire : les étapes achevées ne sont pas reconstruites."""
import nbformat as nbf
from merge_datasets import ROOT

def build():
    cells=[]
    def md(s):cells.append(nbf.v4.new_markdown_cell(s.strip()))
    def code(s):cells.append(nbf.v4.new_code_cell(s.strip()))
    md('''# HumanForYou — ajustements après audit externe, avant l’étape 8

Le split développement/test reste figé, graine 42. Ce complément charge uniquement le développement ; aucun modèle ni imputeur sur données réelles n’est ajusté. Le workshop officiel annoncé n’a pas été fourni. Les sept étapes existantes ne sont pas refaites.

Sélectionner **Python (HumanForYou)**. Le rapport des décisions et limites est `docs/AUDIT_EXTERNE_CORRECTIONS.md`.''')
    code('''from pathlib import Path
import sys,inspect,json
import pandas as pd
from IPython.display import display,Markdown,Image
ROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'src/merge_datasets.py').is_file())
sys.path.insert(0,str(ROOT/'src'))
from merge_datasets import load_development
from development_protocol import prepare,frozen_folds,cv_indices,feature_variants,make_preprocessor
from eda_supplement import run_supplement,grouped_bootstrap_difference
a,b,y,controls=load_development(ROOT)
print('Développement seulement :',len(b),'salariés ;',controls.group_id.nunique(),'groupes')''')
    md('''## Cinq folds communs et chargeur renforcé

Les empreintes de `feature_sets.json`, X_A, X_B, y et des clés sont vérifiées avant usage. Les contrôles sémantiques vérifient index, dimensions, clés, groupes complets et cohérents, cible 0/1 et absence de variables interdites.

**StratifiedGroupKFold** répartit les groupes entiers et cherche à maintenir les proportions des classes. Une stratification par salarié pourrait placer deux copies en apprentissage et la troisième en validation. Les folds enregistrés sont repris sans nouveau tirage et tous les modèles futurs partageront les mêmes indices.''')
    code('''counts,variants=prepare(ROOT)
display(pd.DataFrame(counts))
folds=frozen_folds(ROOT)
print('Folds figés, 3 observations par groupe ; aucune donnée du test lue.')
display(pd.DataFrame([{'variante':k,'variables':len(v),'colonnes':', '.join(v)} for k,v in variants.items()]))''')
    md('''## Prétraitements prêts, non ajustés

A à E désignent désormais des **sélections professionnelles expérimentales**, distinctes des exports A/B intégraux conservés. Les constantes, l’âge, le sexe/genre et le statut matrimonial sont exclus du premier protocole. Les trois variables personnelles restent séparées localement pour un audit ultérieur ; cela ne garantit pas l’absence de discrimination indirecte.

Quantitatif : médiane apprise dans l’apprentissage du pli. Ordinal : mode, ou catégorie explicite manquante encodée sans créer une fausse note. Nominal : One-Hot avec catégories inconnues ignorées. Modèles linéaires : StandardScaler, RobustScaler en option. Arbres : pas de scaler. Des indicateurs de NA déterministes par colonne peuvent être ajoutés. Les blocs seront intégrés au Pipeline du futur modèle, à l’intérieur de chaque fold ; jamais ajustés avant validation croisée.''')
    code('''example=b[variants['D']]
linear=make_preprocessor(example,family='linear',ordinal_strategy='mode',indicators=False)
tree=make_preprocessor(example,family='tree',ordinal_strategy='explicit',indicators=True)
display(linear)
display(tree)
print('Objets construits uniquement : aucune commande fit sur les données du projet.')''')
    md('''## Compléments ciblés et incertitude par groupes

Le bootstrap rééchantillonne **les groupes entiers**, séparément dans chacune des deux classes. Les sommes et nombres renseignés maintiennent le poids des observations connues ; les NA ne sont pas imputés. Graine 42, 2 000 répétitions ; bornes percentile 2,5/97,5 %. Il décrit la variabilité sous une hypothèse d’indépendance entre groupes, sans garantir une représentativité réelle ou un effet causal. Les intervalles sont exploratoires, sans correction pour multiplicité.

La comparaison salarié/groupe ne supprime personne : on compare deux unités descriptives. Pour les badgeages différents entre copies, moyenner le groupe change la dispersion de l’estimand. La faible dispersion des moyennes horaires peut aussi résulter du moyennage annuel ; elle ne prouve pas un mécanisme de fuite.''')
    code('''bootstrap,catalog=run_supplement(ROOT)
display(bootstrap)
display(pd.read_csv(ROOT/'results/metrics/corrections/observations_vs_groups.csv'))
display(pd.read_csv(ROOT/'results/metrics/corrections/within_group_badge_variation.csv'))
labels=['Représentation','Observation réelle','Hypothèse','Limites','Utilité pour HumanForYou']
keys=['represente','observation','hypothese','limites','utilite']
for item in catalog:
    display(Markdown('### '+item['title']))
    display(Image(filename=str(ROOT/item['image']),width=1100))
    display(Markdown((chr(10)*2).join(f'{i}. **{label} :** {item[key]}' for i,(label,key) in enumerate(zip(labels,keys),1))))
print(inspect.getsource(grouped_bootstrap_difference))''')
    md('''## Interprétation et limites restantes

Une présence moyenne plus élevée chez les partants est une association ; la causalité et l’utilité prédictive restent à établir. L’intervalle groupé de l’écart salarial moyen peut inclure zéro : ni la différence observée ni une petite corrélation ne suffisent à sélectionner un prédicteur.

Ni le code de génération des badgeages ni la licence précise du paquet CESI n’ont été établis par les sources accessibles. Le lien génération/Attrition n’est **pas démontré**. Voir `PROVENANCE_ET_LICENCES.md`, `ALTAI_AUTOEVALUATION.md` et `AUDIT_PUBLICATION.md`. La sélection des douze figures utiles est dans `SYNTHESE_GRAPHIQUES.md`.

La visibilité et l’historique GitHub restent inchangés. Ce complément s’arrête avant ajustement de prétraitements réels et entraînement. `HumanForYou_Final.ipynb` sera consolidé après les étapes restantes, sans inventer de résultats futurs.''')
    notebook=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'humanforyou','display_name':'Python (HumanForYou)','language':'python'},'language_info':{'name':'python','version':'3.12.10'}})
    for i,c in enumerate(notebook.cells):c.id=f'corrections-{i:02d}'
    path=ROOT/'notebooks/05bis_Ajustements_Audit_Externe.ipynb';nbf.write(notebook,path)
    return path

def shortlist():
    import json
    existing=json.loads((ROOT/'results/metrics/eda/catalogue_figures.json').read_text(encoding='utf-8'))
    new=json.loads((ROOT/'results/metrics/corrections/supplement_catalogue.json').read_text(encoding='utf-8'))
    chosen={
        'cible_developpement':'Introduire le déséquilibre : 83,84 % de restants ; l’accuracy seule serait trompeuse.',
        'uni_monthly_income':'Expliquer asymétrie et hauts salaires plausibles, sans suppression automatique.',
        'biv_years_at_company':'Poser une hypothèse de parcours et d’intégration, pas un effet causal d’ancienneté.',
        'biv_environment_satisfaction':'Comparer les taux avec effectifs ; distinguer satisfaction déclarée et causes du départ.',
        'biv_business_travel':'Présenter un contraste professionnel interprétable, à confirmer sous contrôle des contextes.',
        'biv_AverageDailyHours':'Montrer l’écart de présence de 0,775 h et la distinction présence/travail effectif.',
        'correlation_pearson':'Montrer les fortes redondances de badgeage et justifier les variantes compactes.',
        'multi_monthly_income_job_level':'Relativiser le salaire : médianes globales proches et contrastes variables selon niveau.'}
    selected=[r for r in existing if r['id'] in chosen]+new
    if len(selected)!=12:raise ValueError('Douze figures attendues')
    lines=['# Douze figures essentielles — fil conducteur provisoire de soutenance','',
        'Sélection narrative de développement, sans sélection définitive de variables. La présentation durera 20 minutes : ne pas afficher les douze simultanément ; choisir le sous-ensemble utile et garder le reste pour les questions. Aucun résultat de modèle n’existe encore.','']
    for i,r in enumerate(selected,1):
        title=r.get('titre',r.get('title'))
        lines += [f'## {i}. {title}','',f"[Ouvrir la figure](../{r['image']})",'',
                  '**Message à défendre :** '+chosen.get(r['id'],r['utilite']),'',
                  '**Observation calculée :** '+r['observation'],'',
                  '**Limite à annoncer :** '+r['limites'],'']
    lines += ['## Questions à préparer','',
        'Pourquoi garder les groupes dans un fold ? Pourquoi le salaire moyen et médian racontent-ils deux choses différentes ? Pourquoi un intervalle contenant zéro ne prouve-t-il pas l’inutilité d’une variable ? Pourquoi l’exclusion d’âge/genre/statut matrimonial ne garantit-elle pas l’équité ? Comment une variable de simulation peut-elle prédire sans justifier une action RH ? Les réponses doivent s’appuyer sur les tableaux et limites, sans résultat prédictif inventé.']
    (ROOT/'docs/SYNTHESE_GRAPHIQUES.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

if __name__=='__main__':print(build().name);shortlist()
