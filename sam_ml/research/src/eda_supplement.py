"""Compléments ciblés ; aucune lecture hors développement, aucun modèle."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from merge_datasets import ROOT,load_development
from audit_data import md_table

def grouped_bootstrap_difference(values,y,groups, *, repetitions=2000,seed=42):
    """Différence partants−restants ; bootstrap stratifié de groupes entiers.

    Sommes et nombres renseignés de chaque groupe gardent le poids de chaque
    observation disponible. Ni sélection d'une copie, ni imputation d'un NA.
    """
    frame=pd.DataFrame({'value':values,'y':y,'group':groups})
    if not frame.groupby('group').y.nunique().eq(1).all():raise ValueError('Cibles de groupe divergentes')
    grouped=frame.groupby(['group','y']).value.agg(['sum','count']).reset_index()
    rng=np.random.default_rng(seed);means=[]
    for label in (0,1):
        selected=grouped[grouped.y.eq(label)]
        if selected.empty or selected['count'].sum()==0:raise ValueError('Aucune valeur connue pour une classe')
        sums=selected['sum'].to_numpy(dtype=float);counts=selected['count'].to_numpy(dtype=float)
        draws=rng.integers(0,len(selected),size=(repetitions,len(selected)))
        numerator=sums[draws].sum(axis=1);denominator=counts[draws].sum(axis=1)
        means.append(np.divide(numerator,denominator,out=np.full(repetitions,np.nan),where=denominator>0))
    differences=means[1]-means[0]
    estimate=float(frame.loc[y.eq(1),'value'].mean()-frame.loc[y.eq(0),'value'].mean())
    return {'difference':estimate,'lower_95':float(np.nanquantile(differences,.025)),
            'upper_95':float(np.nanquantile(differences,.975)),'repetitions':repetitions,
            'finite_repetitions':int(np.isfinite(differences).sum()),'seed':seed,
            'method':'percentile 95%; whole groups; resampling separately within each target class'}

def run_supplement(root=ROOT):
    root=Path(root);a,b,y,c=load_development(root)
    metrics=root/'results/metrics/corrections';figures=root/'results/figures/corrections'
    metrics.mkdir(parents=True,exist_ok=True);figures.mkdir(parents=True,exist_ok=True)
    frame=b.assign(attrition=y,group=c.group_id)
    sns.set_theme(style='whitegrid',font_scale=1.)
    catalog=[]
    def record(name,title,fig,comments):
        path=figures/(name+'.png');fig.savefig(path,dpi=150,bbox_inches='tight');plt.close(fig)
        catalog.append({'id':name,'title':title,'image':path.relative_to(root).as_posix(),
                        **dict(zip(['represente','observation','hypothese','limites','utilite'],comments))})
    summary=[]
    for name in ['AverageDailyHours','LongDaysRatio','monthly_income','years_at_company','StdDailyHours']:
        result={'variable':name,**grouped_bootstrap_difference(b[name].astype(float),y,c.group_id)}
        summary.append(result)
    bootstrap=pd.DataFrame(summary);bootstrap.to_csv(metrics/'cluster_bootstrap.csv',index=False)
    # Taux par bandes fixées avant comparaison, sans chercher un seuil optimal.
    bands=pd.cut(b.LongDaysRatio.astype(float),[-.001,0,.25,.5,.75,1.001],labels=['0','>0–25 %','>25–50 %','>50–75 %','>75–100 %'])
    rates=frame.assign(band=bands).groupby('band',observed=True).agg(n=('attrition','size'),departures=('attrition','sum'),groups=('group','nunique')).reset_index()
    rates['departure_pct']=100.0*rates.departures.astype(float)/rates.n
    rates.to_csv(metrics/'long_days_ratio_rates.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    sns.boxplot(x=y.astype(int),y=100*b.LongDaysRatio.astype(float),ax=axes[0],color='#7ba7bc')
    axes[0].set(xlabel='Attrition : 0 reste / 1 départ',ylabel='Journées >9 h / jours valides (%)',title='Distribution du ratio selon Attrition')
    axes[1].bar(rates.band.astype(str),rates.departure_pct,color='#356d9a')
    for i,r in rates.iterrows():axes[1].text(i,r.departure_pct+1,f'n={r.n}\ng={r.groups}',ha='center',fontsize=9)
    axes[1].set(ylim=(0,max(40,rates.departure_pct.max()+10)),ylabel='Départs / salariés de la bande (%)',xlabel='Part de longues journées',title='Taux et effectifs — bandes descriptives')
    axes[1].tick_params(axis='x',rotation=20)
    means=frame.groupby('attrition').LongDaysRatio.mean()
    record('long_days_attrition','Longues journées et départs',fig,[
        'Ratio annuel de journées >9 h par salarié, puis taux de départ au sein de bandes fixes ; développement seul.',
        f'Ratio moyen : {100*means.loc[0]:.2f} % chez les restants contre {100*means.loc[1]:.2f} % chez les partants. Les taux par bandes ne progressent pas régulièrement : le premier ratio positif peut dépasser les bandes plus élevées. Chaque bande affiche n et g ; ce sont des proportions de journées, pas des heures supplémentaires.',
        'Des conditions de poste ou une structure artificielle des horaires peuvent contribuer au contraste ; l’apport au-delà de la durée moyenne reste à tester par D contre C.',
        'Répétitions RH, seuil descriptif de 9 h, dénominateur limité aux jours valides ; aucun seuil optimisé ni effet causal établi.',
        'Préparer une comparaison contrôlée du ratio et de la durée moyenne, sans conclure que réduire le ratio réduit les départs.'])
    # Croisement métier / satisfaction, pas de lecture de matrices réservées.
    conditional=frame.dropna(subset=['job_satisfaction']).groupby(['job_role','job_satisfaction'],observed=True).agg(
        n=('attrition','size'),groups=('group','nunique'),mean_hours=('AverageDailyHours','mean'),
        mean_ratio=('LongDaysRatio','mean'),departures=('attrition','sum')).reset_index()
    conditional['departure_pct']=100.0*conditional.departures.astype(float)/conditional.n
    conditional.to_csv(metrics/'attendance_role_satisfaction.csv',index=False)
    piv=conditional.pivot(index='job_role',columns='job_satisfaction',values='mean_hours').astype(float)
    annotations=piv.astype(object)
    for r in conditional.itertuples():annotations.loc[r.job_role,r.job_satisfaction]=f'{r.mean_hours:.2f} h\nn={r.n}, g={r.groups}'
    fig,ax=plt.subplots(figsize=(12,8))
    sns.heatmap(piv,annot=annotations,fmt='',cmap='YlGnBu',ax=ax,cbar_kws={'label':'Présence moyenne quotidienne (h)'})
    ax.set(xlabel='Satisfaction au travail (score ordinal)',ylabel='Métier',title='Présence, métier et satisfaction — développement')
    record('hours_role_satisfaction','Horaires, métiers et satisfaction',fig,[
        'Durée moyenne de présence croisée par métier et satisfaction ; chaque cellule indique salariés n et groupes g.',
        f'{len(conditional)} cellules observées, {int(conditional.n.sum())} salariés renseignés ; moyennes de {conditional.mean_hours.min():.2f} à {conditional.mean_hours.max():.2f} h. Certaines cellules Human Resources ont seulement 5 à 7 groupes, ce qui rend leurs contrastes particulièrement fragiles. Le tableau conserve aussi ratios et taux de départ.',
        'Les métiers peuvent structurer les horaires et modifier une association globale satisfaction/présence. Cette décomposition permet de poser la question avant toute modélisation.',
        'Les n ne sont pas tous indépendants ; les NA de satisfaction sont exclus de ce seul croisement. Un score ordinal ne mesure pas une distance égale de satisfaction.',
        'Distinguer contexte de poste et préférence individuelle ; éviter une recommandation unique d’horaire pour tous les métiers.'])
    # Traces descriptives compatibles avec une génération simple, sans preuve.
    arrival_minutes=(b.AverageArrivalTime.astype(float)-10)*60
    variability_minutes=b.StdDailyHours.astype(float)*60
    artificial={'employees':len(b),'groups':c.group_id.nunique(),
                'arrival_mean_decimal_hour':float(b.AverageArrivalTime.mean()),
                'arrival_between_employees_sd_minutes':float(arrival_minutes.std(ddof=1)),
                'duration_daily_sd_mean_minutes':float(variability_minutes.mean()),
                'duration_daily_sd_between_employees_sd_minutes':float(variability_minutes.std(ddof=1)),
                'arrival_duration_corr':float(b[['AverageArrivalTime','AverageDailyHours']].corr().iloc[0,1]),
                'generation_from_attrition_proven':False,'generation_algorithm_found':False}
    (metrics/'generation_diagnostics.json').write_text(json.dumps(artificial,indent=2)+'\n',encoding='utf-8')
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    sns.histplot(arrival_minutes,bins=30,ax=axes[0],color='#356d9a')
    axes[0].set(xlabel='Écart de l’arrivée moyenne à 10 h (minutes)',ylabel='Salariés',title='Faible dispersion des arrivées moyennes')
    sns.histplot(variability_minutes,bins=30,ax=axes[1],color='#d98235')
    axes[1].set(xlabel='Écart-type quotidien de présence (minutes)',ylabel='Salariés',title='Dispersion des écarts-types individuels')
    record('generation_diagnostics','Régularités des badgeages générés',fig,[
        'Distribution entre salariés des arrivées annuelles moyennes et des écarts-types quotidiens de présence, en minutes.',
        f'Écart-type entre arrivées moyennes : {arrival_minutes.std():.3f} min ; dispersion quotidienne moyenne des durées : {variability_minutes.mean():.3f} min, avec écart-type entre salariés de {variability_minutes.std():.3f} min.',
        'Ces régularités sont compatibles avec un générateur simple ; la moyenne annuelle réduit aussi naturellement la dispersion des heures journalières.',
        'Ni une distribution étroite ni une corrélation ne révèlent le code générateur. Aucun lien de génération depuis Attrition n’est démontré ; les observations réelles quotidiennes ne sont pas toutes représentées par leur moyenne.',
        'Documenter la validité externe limitée et examiner séparément AverageArrivalTime et ValidDaysCount, avant d’attribuer une valeur métier à une performance future.'])
    # Comparaison d'estimands : mêmes groupes de taille trois, NA sans imputation.
    comparisons=[]
    for column in ['monthly_income','years_at_company','AverageDailyHours','StdDailyHours','LongDaysRatio','AverageArrivalTime','ValidDaysCount']:
        grouped=frame.groupby('group').agg(value=(column,'mean'),target=('attrition','first'),known=(column,'count'))
        for label in (0,1):
            observations=frame.loc[frame.attrition.eq(label),column]
            profiles=grouped[grouped.target.eq(label)]
            comparisons.append({'variable':column,'attrition':label,'known_employees':int(observations.count()),
                'known_groups':int(profiles.value.count()),'employee_weighted_mean':float(observations.mean()),
                'equal_group_weighted_mean':float(profiles.value.mean()),
                'employee_median':float(observations.median()),'group_mean_median':float(profiles.value.median()),
                'group_mean_sd':float(profiles.value.std()),'employee_sd':float(observations.std())})
    comparison=pd.DataFrame(comparisons);comparison.to_csv(metrics/'observations_vs_groups.csv',index=False)
    variation=frame.groupby('group')[['AverageDailyHours','StdDailyHours','AverageArrivalTime','ValidDaysCount']].agg(['std','nunique'])
    within=pd.DataFrame([{'variable':col,'mean_within_group_sd':float(variation[(col,'std')].mean()),
                         'groups_with_different_values':int(variation[(col,'nunique')].gt(1).sum())} for col in ['AverageDailyHours','StdDailyHours','AverageArrivalTime','ValidDaysCount']])
    within.to_csv(metrics/'within_group_badge_variation.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(13,4.5))
    for ax,col,multiplier,label in zip(axes,['AverageDailyHours','LongDaysRatio','monthly_income'],[1,100,1],['Différence de présence (h)','Différence de ratio (points %)','Différence salaire (INR/mois)']):
        r=bootstrap.set_index('variable').loc[col];x=r.difference*multiplier
        ax.errorbar([x],[0],xerr=[[x-r.lower_95*multiplier],[r.upper_95*multiplier-x]],fmt='o',capsize=6,color='#356d9a')
        ax.axvline(0,color='grey',linestyle='--');ax.set(yticks=[],xlabel=label,title='Partants − restants')
    fig.suptitle('Bootstrap de groupes entiers : intervalles percentile 95 % — développement')
    observed=' ; '.join(f"{r.variable} : {r.difference:.4g} [{r.lower_95:.4g} ; {r.upper_95:.4g}]" for r in bootstrap.itertuples() if r.variable in ['AverageDailyHours','LongDaysRatio','monthly_income'])
    record('cluster_uncertainty','Incertitude respectant les groupes',fig,[
        'Différences moyennes partants−restants et intervalles bootstrap percentile 95 %, 2 000 répétitions stratifiées par cible, graine 42 ; chaque groupe est rééchantillonné entier.',
        observed+'. Le ratio du graphique est converti en points de pourcentage.',
        'L’intervalle décrit la variabilité du contraste si ces groupes générés représentaient des unités indépendantes d’un même processus ; cela n’identifie pas un effet RH.',
        'Indépendance résiduelle entre groupes supposée ; bootstrap conditionnel aux classes, non corrigé pour multiplicité et sans garantie de représentativité réelle. Comparer groupes et salariés modifie notamment la dispersion, pas le dataset.',
        'Éviter des intervalles naïfs traitant les copies comme indépendantes, et présenter l’ampleur avec son incertitude descriptive au jury.'])
    (metrics/'supplement_catalogue.json').write_text(json.dumps(catalog,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    lines=['# Complément ciblé de l’EDA — audit externe','',
        'Développement seul : 3 528 salariés, 1 176 groupes. Quatre figures ajoutées ; les 57 précédentes restent inchangées. Aucun modèle ni test final analysé.','',
        '## Bootstrap et sensibilité au niveau de description','',md_table(bootstrap),'',md_table(comparison.round(6)),'',
        'La moyenne des trois copies d’un groupe n’est pas une déduplication du dataset. On compare explicitement la moyenne pondérée par salarié connu et la moyenne à poids égal des groupes ; avec trois observations et sans NA, elles coïncident. Pour les badgeages, l’agrégation réduit mécaniquement la variabilité entre unités ; les dispersions ne sont pas les mêmes estimands. Aucun NA n’est recopié entre salariés.','',md_table(within),'',
        'ValidDaysCount mesure une couverture et non une absence injustifiée ; AverageArrivalTime est une moyenne annuelle très concentrée. Les variantes D_coverage, D_arrival et D_coverage_arrival permettent d’évaluer leurs contributions séparément plus tard, sous les mêmes plis et un examen éthique.','']
    for item in catalog:
        lines+=['## '+item['title'],'',f"![{item['title']}](../{item['image']})",'']
        for i,key in enumerate(['represente','observation','hypothese','limites','utilite'],1):lines += [f'{i}. {item[key]}','']
    lines+=['## Limite de provenance','',
        'Le contexte CESI indique des données générées issues de Kaggle. Ni les fichiers locaux ni les pages primaires accessibles n’ont fourni le code ou la spécification générant les badgeages. L’utilisation de la cible par un générateur reste une hypothèse non établie ; absence de preuve ne signifie pas indépendance démontrée. Voir docs/PROVENANCE_ET_LICENCES.md.','',
        'Le workshop officiel reste non fourni : aucune comparaison à son contenu n’est revendiquée. L’utilisateur pourra le transmettre pour une comparaison exacte.']
    (root/'docs/EDA_COMPLEMENTS_AUDIT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return bootstrap,catalog

if __name__=='__main__':
    bootstrap,catalog=run_supplement();print(bootstrap.to_string(index=False));print(len(catalog),'figures supplémentaires')
