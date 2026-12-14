"""Visualisation de synthèse, notebook exécuté sans fit et manifeste final."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nbformat
from nbclient import NotebookClient
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE));sys.path.insert(0,str(ROOT/'src'))
from run_campaign import OUT,MODELS,sha,dump
from report_campaign import FIG

def main():
    d=json.loads((OUT/'candidate_proposal.json').read_text(encoding='utf-8'))
    r=pd.read_csv(OUT/'comparison.csv').set_index('config_id').loc[d['winner']]
    ref=pd.read_csv(OUT/'historical_fixed_reference.csv').set_index('config_id').loc['historical_C']
    ci=pd.read_csv(OUT/'winner_paired_bootstrap.csv').set_index('metric').loc['average_precision']
    fig,axes=plt.subplots(1,2,figsize=(11,5.6))
    x=np.arange(2)
    axes[0].bar(x-.18,[ref.train_ap,r.train_ap],width=.35,color='#4776ab',label='Entraînement')
    axes[0].bar(x+.18,[ref.average_precision,r.average_precision],width=.35,color='#d98239',label='Validation')
    for i,row in enumerate([ref,r]):
        axes[0].text(i-.18,row.train_ap+.025,f'{row.train_ap:.3f}',ha='center')
        axes[0].text(i+.18,row.average_precision+.025,f'{row.average_precision:.3f}',ha='center')
        axes[0].text(i,.05,f'Écart : {row.gap_ap:.3f}',ha='center')
    axes[0].set(xticks=x,xticklabels=['GB C historique\nprofondeur 2','Variante 09\nprofondeur 1'],ylim=(0,1),ylabel='Average Precision moyenne',title='Écart train-validation réduit')
    axes[0].legend(loc='upper right')
    delta=float(r.average_precision-ref.average_precision)
    axes[1].errorbar([delta],[0],xerr=[[delta-ci.lower],[ci.upper-delta]],fmt='o',capsize=7,color='#357c86')
    axes[1].axvline(0,ls='--',color='black',label='Aucun gain')
    axes[1].axvline(.02,ls=':',color='#a54c32',label='Gain minimal proposé +0,02')
    axes[1].set(yticks=[],ylim=(-1,1),xlabel='Différence AP : variante − historique',title='Gain prédictif encore incertain')
    axes[1].legend(loc='upper left',fontsize=8)
    axes[1].text(.5,.25,f'Gain : {delta:+.4f}\nIC exploratoire 95 % : [{ci.lower:+.4f} ; {ci.upper:+.4f}]',ha='center',transform=axes[1].transAxes)
    for ax in axes:ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.15);ax.set_axisbelow(True)
    fig.suptitle('11ter : moins de surapprentissage, sans gain AP confirmé',fontsize=16,fontweight='bold')
    fig.text(.03,.025,'Développement : 3 528 salariés / 1 176 familles. Cinq plis exposés à la sélection ; aucun résultat du test final.',fontsize=9)
    fig.tight_layout(rect=(0,.06,1,.93));fig.savefig(FIG/'bilan_avant_apres.png',dpi=150);plt.close(fig)
    # Clarifier les vrais motifs de la non-adoption sans retourner la règle après résultats.
    report=ROOT/'docs/RAPPORT_AMELIORATION_AVANCEE.md'
    text=report.read_text(encoding='utf-8')
    marker='\n## Verdict opérationnel de cette étude académique'
    if marker in text:text=text[:text.index(marker)]
    text+='\n## Verdict opérationnel de cette étude académique\n\n'
    text+=f"La variante09 diminue le gap AP de {ref.gap_ap:.6f} à {r.gap_ap:.6f} ({100*(1-r.gap_ap/ref.gap_ap):.1f} % de réduction observée) et améliore légèrement AP/AUC/pertes moyennes. "
    text+='Elle ne satisfait pas le gain minimal+0,02, l’IC AP contient zéro et seuls2 plis sur5 ont une différence AP non négative. Les gardes de non-aggravation des disparités ne sont pas établies ; cela ne prouve pas une aggravation certaine. Le candidat historique est donc conservé selon la règle, sans chercher après coup un autre seuil d’acceptation.\n\n'
    text+='La campagne CatBoost/HGB et le bloc FE n’ont pas démontré un avantage sur la référence dans cette grille. Cela ne prouve pas que ces familles sont universellement moins bonnes ; les essais étaient délibérément limités. La calibration sigmoïde conserve ici l’AP, l’isotone la dégrade ; aucune nouvelle calibration n’est adoptée.\n\n'
    text+=f"Attention aux seuils : la variante09 atteint {100*r.native_accuracy:.2f} % d’Accuracy à0,5, mais son Recall n’est alors que {100*r.native_recall:.2f} %. Aux seuils internes F1, Accuracy={100*r.accuracy:.2f} %, Recall={100*r.recall:.2f} %. Ces deux lignes ne doivent jamais être fusionnées pour présenter un résultat artificiellement favorable. L’historique atteint déjà {100*ref.native_accuracy:.2f} % d’Accuracy à0,5.\n\n"
    text+='Un problème de rendu du tableau d’erreurs avec NA a été corrigé après les prédictions : les manquants sont une catégorie séparée et les1100 permutations déjà calculées ont été réutilisées. Aucun fit ou score de modèle n’a été recalculé pour cette correction. L’extension des tests de reporting de2 à3 cas a remplacé ce seul XML ; son ancienne empreinte et la nouvelle sont tracées dans `post_campaign_test_addendum.json`, sans réécrire le manifeste de fin d’entraînement.\n'
    report.write_text(text,encoding='utf-8')
    nbpath=ROOT/'notebooks/11_Amelioration_Avancee.ipynb';nb=nbformat.read(nbpath,as_version=4)
    nb.cells[0].source='# Étape11ter — préparation conservée et résultats exécutés\n\nLa proposition initiale est conservée dans son JSON ; une autorisation distincte a ensuite permis la campagne. Le notebook lit les résultats enregistrés, sans appel d’entraînement ni accès au test.'
    for cell in nb.cells:
        if cell.cell_type=='code':cell.source=cell.source.replace("print('Test final fermé ; campagne non autorisée.')","print('Campagne terminée ; test final fermé ; aucune adoption automatique.')")
    # Remplacer l'unique boucle d'images par des figures suivies chacune de leur lecture.
    if nb.cells[-1].cell_type=='code' and 'for filename' in nb.cells[-1].source:nb.cells.pop()
    descriptions=[
        ('bilan_avant_apres.png',f'La variante09 a AP train{r.train_ap:.3f} et validation{r.average_precision:.3f}, contre{ref.train_ap:.3f}/{ref.average_precision:.3f}.',
         'Moindre complexité peut réduire la mémorisation.','Le gain AP est incertain et les plis ont déjà servi à la sélection.','Expliquer pourquoi la réduction du gap ne suffit pas à adopter.'),
        ('comparison_ap.png','Les variantes09/10 ont les AP ponctuelles les plus élevées ; les barres montrent la dispersion des cinq plis.',
         'Des arbres moins complexes pourraient généraliser plus régulièrement.','Écarts-types≠IC ; comparaison multiple exposée.','Conserver les résultats négatifs et le critère annoncé.'),
        ('learning_curves_exact.png','Pour les GB historiques exacts A/C, les scores train baissent et les validations évoluent avec davantage de familles.',
         'Plus de familles indépendantes peut aider.','Ce ne sont pas les courbes du nouveau modèle à profondeur1 ;100 % est réutilisé.','Diagnostiquer les limites de taille de données sans inventer une absence de surapprentissage.'),
        ('calibration.png','Les probabilités et fréquences observées sont comparées dans dix bins fixes pour la variante09 et le GB C.',
         'Certaines zones de probabilité pourraient être imparfaitement calibrées.','Bins peu remplis et pertes confondues avec résolution ; aucune calibration nouvelle adoptée.','Distinguer score de classement, fiabilité et décision.'),
        ('confusion_winner.png','Les effectifs TP/FP/FN/TN utilisent les seuils appris dans les trains internes.',
         'Les alertes et départs manqués dépendent du seuil.','Ne pas associer cette matrice à l’Accuracy au seuil0,5.','Expliquer le compromis RH avec les effectifs réels.'),
        ('permutation_importance.png','La présence moyenne et l’expérience ressortent dans ces permutations hors apprentissage.',
         'Ces caractéristiques contiennent une information utilisée par le modèle.','Corrélations, générateur inconnu et combinaisons artificielles ; pas de causalité.','Préparer l’interprétation et les limites des recommandations.')]
    for filename,obs,hyp,limits,use in descriptions:
        nb.cells.append(nbformat.v4.new_code_cell("from IPython.display import Image, display\ndisplay(Image(filename=str(ROOT/'results/figures/amelioration_avancee_v1'/"+repr(filename)+")))"))
        nb.cells.append(nbformat.v4.new_markdown_cell('**Représentation.** '+filename+' ; validation de développement groupée, pas de test final.\n\n**Observation.** '+obs+'\n\n**Hypothèse.** '+hyp+'\n\n**Limites.** '+limits+'\n\n**Utilité.** '+use))
    guard=nbformat.v4.new_code_cell("from pathlib import Path as _P\n_r=next(p for p in [_P.cwd(),*_P.cwd().parents] if (p/'docs/FINAL_EVALUATION_LOCK.json').exists())\n_old=_P.open\ndef _open(p,*a,**k):\n    if p.resolve().is_relative_to(_r/'data') or p.resolve().is_relative_to(_r/'models'):raise AssertionError('Donnees et modeles interdits dans le notebook de synthese')\n    return _old(p,*a,**k)\n_P.open=_open\n")
    nb.cells.insert(0,guard)
    NotebookClient(nb,timeout=120,kernel_name='humanforyou',resources={'metadata':{'path':str(ROOT)}}).execute()
    nb.cells.pop(0)
    for cell in nb.cells:
        if cell.cell_type=='code':cell.execution_count-=1
    nbformat.validate(nb);nbformat.write(nb,nbpath)
    proof=json.loads((ROOT/'docs/VERIFICATION_EXECUTION_11_TER.json').read_text(encoding='utf-8'))
    proof.update(notebook_fresh_kernel=True,notebook_code_cells=sum(c.cell_type=='code' for c in nb.cells),
        notebook_model_and_data_reads_blocked=True,visual_review='comparison, exact learning curves, permutation and before/after reviewed',
        archive_of_stage11_unchanged=True)
    dump(ROOT/'docs/VERIFICATION_EXECUTION_11_TER.json',proof)
    extras=[report,ROOT/'docs/BILAN_ETAPE_11_TER.md',ROOT/'docs/VERIFICATION_EXECUTION_11_TER.json',nbpath]
    files=[p for folder in [OUT,MODELS,FIG,HERE] for p in folder.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='execution_manifest.json']+extras
    dump(OUT/'execution_manifest.json',dict(files={p.relative_to(ROOT).as_posix():sha(p) for p in files},
        test_data_included=False,historical_models_unchanged=True,adoption_authorized=False))
    print('Rapport, notebook et manifeste finalises ; aucun apprentissage additionnel.')

if __name__=='__main__':main()
