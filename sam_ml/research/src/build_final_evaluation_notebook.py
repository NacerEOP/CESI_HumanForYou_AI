"""Generer un notebook verrouille, sans evaluation ou ouverture du test."""
from pathlib import Path
import nbformat as nbf
ROOT=Path(__file__).resolve().parents[1]

def build():
    cells=[]
    def md(t):cells.append(nbf.v4.new_markdown_cell(t.strip()))
    def code(t):cells.append(nbf.v4.new_code_cell(t.strip()))
    md('''# HumanForYou — 10 : évaluation finale, entrée verrouillée

**Préparation uniquement. Le test final n’est pas autorisé à ce stade.** Ce notebook ne contient aucun résultat de test. L’audit de l’étape11 doit être validé et une autorisation utilisateur distincte doit être liée aux hashes exacts du protocole, du verrou et de l’exécuteur.

Les modèles A/C, leurs paramètres et leurs seuils sont figés. Aucune méthode fit/fit_transform/partial_fit, optimisation ou recalibration n’est permise pendant l’évaluation. Les sorties restent privées ; aucun push automatique. Lire `docs/PROTOCOLE_TEST_FINAL.md`.''')
    code('''from pathlib import Path
import sys,json
from IPython.display import display,Markdown,Image
import pandas as pd
ROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'src/final_evaluation.py').is_file())
sys.path.insert(0,str(ROOT/'src'))
from final_evaluation import run_final_evaluation
print('Entrée préparatoire : aucune donnée ou modèle chargé.')''')
    md('''## Spécification avant autorisation

Le document ci-dessous est une configuration, pas le contenu du test. Références naïves depuis le développement seulement ; audit démographique conditionnel aux attributs alignés, minimum30 groupes et10 de chaque classe ; bootstrap apparié2000, seed42. Les catégories insuffisantes donnent ND. Les durées de transformation et prédiction seront mesurées sans chiffre d’énergie inventé.''')
    code('''policy=json.loads((ROOT/'docs/FINAL_EVALUATION_LOCK.json').read_text(encoding='utf-8'))
display(pd.DataFrame([{'model':role,'config_id':entry['config_id'],'features':len(entry['features']),'threshold':entry['threshold'],'model_sha256':entry['model_sha256']} for role,entry in policy['models'].items()]))
display(pd.Series(policy['naive_references']))
print('Aucune autorisation active n’est créée par ce notebook.')''')
    md('''## Verrou fermé par défaut

Laisser la valeur ci-dessous à None pendant la préparation. Une copie privée du template ne pourra être renseignée qu’après autorisation explicite séparée de l’utilisateur. Le template fourni est désactivé. Une valeur de chemin seule ne suffit pas : contenu, références d’audit, périmètre et empreintes doivent correspondre. Ne pas contourner le verrou pour obtenir des résultats plus tôt.''')
    code('''AUTHORIZATION_PATH=None
result=None
try:
    result=run_final_evaluation(ROOT,AUTHORIZATION_PATH)
except PermissionError as error:
    display(Markdown('**VERROUILLÉ — test non ouvert.** '+str(error)))''')
    md('''## Rapport après une future exécution autorisée seulement

A/C seront comparés à leurs propres seuils, avec matrices et comptes, puis sur AP/ROC-AUC/Brier/Log Loss indépendants du seuil. Les références majoritaire/prior sont figées depuis le développement. Les intervalles appariés de groupes ne capturent pas toute l’incertitude d’apprentissage ; les résultats défavorables seront conservés. Aucun modèle ou seuil ne sera modifié d’après le test, y compris l’audit d’équité.''')
    code('''if result is None:
    print('ARRÊT : pas de prédiction, métrique, courbe ou bootstrap sur le vrai test.')
else:
    output=ROOT/result['private_output']
    display(pd.Series(result))
    for name in ['metrics.csv','resources.csv','confusion.csv','calibration_bins.csv','bootstrap_intervals.csv','fairness.csv']:
        display(pd.read_csv(output/name))
    for name in ['roc_pr.png','calibration.png','confusion.png']:
        display(Image(filename=str(output/name),width=1100))
    print('Notebook et résultats privés : aucune diffusion automatique.')''')
    for i,c in enumerate(cells):c.id=f'final-evaluation-{i:02d}'
    nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'humanforyou','display_name':'Python (HumanForYou)','language':'python'},'language_info':{'name':'python','version':'3.12.10'}})
    path=ROOT/'notebooks/10_Evaluation_Finale.ipynb';nbf.write(nb,path);return path

if __name__=='__main__':print(build().name)
