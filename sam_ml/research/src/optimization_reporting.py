"""Diagnostics agreges de la campagne imbriquee, sans nouvel entrainement."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from nested_validation import NestedOptimization,METRICS,dump
from grouped_evaluation import group_draws,bootstrap_values,intervals
from fairness_analysis import fairness_table,fairness_contrasts
from calibration_analysis import reliability_bins,fold_prior,probability_metrics
from model_evaluation import binary_metrics
from threshold_analysis import decision_metrics
from evaluation_reporting import markdown_table,LABELS

class OptimizationReport:
    def __init__(self,e):
        self.e=e;self.root=e.root;self.metrics=e.metrics;self.figures=self.root/'results/figures/optimisation'
        self.figures.mkdir(exist_ok=True,parents=True);self.catalog=[]
        self.outer=pd.read_csv(self.metrics/'external_fold_results.csv')
        self.pooled=pd.read_csv(self.metrics/'external_oof_metrics.csv')
        self.final=pd.read_csv(self.metrics/'final_selection_results.csv')
        self.initial=pd.read_csv(self.root/'results/metrics/modelisation_initiale/comparison.csv')
        old_cal=pd.read_csv(self.root/'results/metrics/evaluation/fold_metrics_verified.csv')
        for metric in ['brier','log_loss']:
            self.initial['validation_'+metric+'_mean']=[old_cal.loc[old_cal.candidate.eq(r.variant+'_'+r.model),metric].mean() for r in self.initial.itertuples()]
        self.candidate=json.loads((e.models/'candidate_manifest.json').read_text(encoding='utf-8'))
        self.reference=json.loads((e.models/'professional_reference_manifest.json').read_text(encoding='utf-8'))
        self.oof={p.stem:pd.read_csv(p,dtype={'employee_id':'string','group_id':'string'}) for p in (e.private/'external_oof').glob('*.csv')}
        sns.set_theme(style='whitegrid');plt.rcParams.update({'figure.dpi':120,'savefig.dpi':150,'font.size':10})

    def save(self,fig,key,title,observation,limits):
        fig.suptitle(title,fontsize=13);fig.tight_layout(rect=(0,0,1,.94))
        path=self.figures/(key+'.png');fig.savefig(path,bbox_inches='tight');plt.close(fig)
        self.catalog.append({'id':key,'image':path.relative_to(self.root).as_posix(),'title':title,
                             'description':'Developpement uniquement ; procedure imbriquee ou scores internes explicitement identifies.',
                             'observation':observation,'limits':limits,'utility':'Defendre le choix et ses limites avant autorisation du test final.'})

    def tables(self):
        rows=[]
        for procedure,f in self.outer.groupby('procedure',sort=False):
            row={'procedure':procedure}
            for metric in METRICS:
                for stage in ['train','validation','native']:
                    row[stage+'_'+metric+'_mean']=f[stage+'_'+metric].mean();row[stage+'_'+metric+'_std']=f[stage+'_'+metric].std(ddof=1)
            row['gap_f1']=row['train_f1_mean']-row['validation_f1_mean'];row['fit_seconds_sum']=f.fit_seconds.sum()
            rows.append(row)
        self.means=pd.DataFrame(rows);self.means.to_csv(self.metrics/'external_summary.csv',index=False)
        # Metriques OOF et moyennes restent dans deux tableaux distincts.
        compare=[]
        for v in ['A','C']:
            for model in ['logistic','decision_tree','random_forest','gradient_boosting']:
                before=self.initial.loc[self.initial.variant.eq(v)&self.initial.model.eq(model)].iloc[0]
                after=self.means.set_index('procedure').loc[f'family_{model}_{v}']
                for metric in METRICS:
                    value=before.get('validation_'+metric+'_mean',np.nan)
                    compare.append({'variant':v,'model':model,'metric':metric,'before_initial_mean':value,
                                    'after_nested_native_mean':after['native_'+metric+'_mean'],
                                    'after_nested_threshold_mean':after['validation_'+metric+'_mean'],
                                    'difference_threshold_vs_initial':after['validation_'+metric+'_mean']-value})
                compare.append({'variant':v,'model':model,'metric':'fit_seconds_sum','before_initial_mean':before.fit_seconds_sum,
                                'after_nested_native_mean':after.fit_seconds_sum,'after_nested_threshold_mean':after.fit_seconds_sum,
                                'difference_threshold_vs_initial':after.fit_seconds_sum-before.fit_seconds_sum})
        pd.DataFrame(compare).to_csv(self.metrics/'before_after.csv',index=False)
        self.calibration=pd.DataFrame([{'procedure':key,**probability_metrics(f.y_true,f.p_yes)} for key,f in self.oof.items()])
        prior=fold_prior(self.e.y,self.e.folds.validation_fold)
        self.calibration=pd.concat([self.calibration,pd.DataFrame([{'procedure':'fold_train_prior',**probability_metrics(self.e.y,prior)}])],ignore_index=True)
        self.calibration.to_csv(self.metrics/'probability_quality.csv',index=False)
        bins=pd.concat([reliability_bins(f.y_true,f.p_yes).assign(procedure=key) for key,f in self.oof.items()],ignore_index=True)
        bins.to_csv(self.metrics/'calibration_bins.csv',index=False)
        dump(self.root/'docs/CANDIDAT_FINAL_MANIFEST.json',self.candidate)
        dump(self.root/'docs/REFERENCE_PROFESSIONNELLE_MANIFEST.json',self.reference)

    def robustness(self):
        draws=group_draws(self.e.controls.group_id,400,42);values={};observed={}
        for key in ['selected_all','selected_A','selected_C']:
            f=self.oof[key];values[key]=bootstrap_values(f,draws)
            observed[key]={**decision_metrics(f.y_true,f.y_pred),**binary_metrics(f.y_true,f.y_pred,f.p_yes),**probability_metrics(f.y_true,f.p_yes)}
        for v in ['A','C']:
            path=self.root/f'results/metrics/modelisation_initiale_private/oof/initial_v1_{v}_gradient_boosting.csv'
            f=pd.read_csv(path,dtype={'employee_id':'string','group_id':'string'})
            if not f[['employee_id','group_id']].equals(self.e.controls):raise ValueError('Reference historique non alignee')
            values['initial_GB_'+v]=bootstrap_values(f,draws)
            observed['initial_GB_'+v]={**decision_metrics(f.y_true,f.y_pred),**binary_metrics(f.y_true,f.y_pred,f.p_yes),**probability_metrics(f.y_true,f.p_yes)}
        pairs=[('selected_all','initial_GB_C'),('selected_A','initial_GB_A'),('selected_C','initial_GB_C'),('selected_C','selected_A')]
        contrasts=[]
        for left,right in pairs:
            tab=intervals(values[left]-values[right]);tab['left']=left;tab['right']=right
            tab['observed_difference']=[observed[left][k]-observed[right][k] for k in tab.metric];contrasts.append(tab)
        pd.concat(contrasts).to_csv(self.metrics/'paired_bootstrap.csv',index=False)
        pd.concat([intervals(v).assign(procedure=k) for k,v in values.items()]).to_csv(self.metrics/'bootstrap_intervals.csv',index=False)

    def fairness(self):
        draws=group_draws(self.e.controls.group_id,300,42);tables=[];contrasts=[]
        for key in ['selected_all','selected_A','selected_C']:
            f=self.oof[key]
            if not f[['employee_id','group_id']].equals(self.e.controls):raise ValueError('OOF/personnel non aligne')
            tables.append(fairness_table(f,self.e.personal,repeats=300).assign(procedure=key))
            contrasts.append(fairness_contrasts(f,self.e.personal,draws).assign(procedure=key))
        self.fairness_results=pd.concat(tables,ignore_index=True);self.fairness_results.to_csv(self.metrics/'fairness_aggregated.csv',index=False)
        pd.concat(contrasts,ignore_index=True).to_csv(self.metrics/'fairness_contrasts.csv',index=False)
        before=pd.read_csv(self.root/'results/metrics/evaluation/fairness_aggregated.csv')
        changes=[]
        for procedure,baseline in [('selected_A','A_gradient_boosting'),('selected_C','C_gradient_boosting'),('selected_all','C_gradient_boosting')]:
            a=self.fairness_results.loc[self.fairness_results.procedure.eq(procedure)];b=before.loc[before.candidate.eq(baseline)]
            merged=a.merge(b,on=['attribute','category'],suffixes=('_after','_before'),validate='one_to_one')
            for _,r in merged.iterrows():
                row={'procedure':procedure,'baseline':baseline,'attribute':r.attribute,'category':r.category,'groups':r.groups_after}
                for metric in ['recall','precision','fpr','fnr','alert_rate']:
                    row[metric+'_before']=r[metric+'_before'];row[metric+'_after']=r[metric+'_after'];row[metric+'_change']=r[metric+'_after']-r[metric+'_before']
                changes.append(row)
        pd.DataFrame(changes).to_csv(self.metrics/'fairness_before_after.csv',index=False)

    def figures_all(self):
        fig,ax=plt.subplots(figsize=(13,3.4));ax.axis('off')
        texts=['Train externe\n3 plis internes\n24 configurations','Choix interne\nAP + departages\nseuil F1 interne','8 refits externes\nA/C ×4 familles\nvalidation externe figee','Selection finale\n24 ×5 folds dev\npuis 1 ou 2 fits prives']
        for i,t in enumerate(texts):
            ax.text(.12+i*.25,.5,t,ha='center',va='center',transform=ax.transAxes,bbox=dict(boxstyle='round,pad=.8',fc='#eaf1f8',ec='#44718f'))
            if i<3:ax.annotate('',xy=(.27+i*.25,.5),xytext=(.22+i*.25,.5),xycoords='axes fraction',arrowprops={'arrowstyle':'->'})
        self.save(fig,'nested_protocol','Protocole preregistre — 5 externes / 3 internes, groupes disjoints',
                  'Les regles sont figees avant les scores externes ; la selection finale utilise le developpement uniquement.',
                  'La procedure imbriquee peut choisir des configurations differentes selon le fold ; elle ne supprime pas les expositions historiques.')
        fig,axes=plt.subplots(1,3,figsize=(14,7))
        f=self.final.copy();f['setting']=f.config_id.str.replace(r'^opt_v1_[AC]_','',regex=True)
        for ax,metric in zip(axes,['ap_mean','brier','f1_at_selected_threshold']):
            tab=f.pivot(index='setting',columns='variant',values=metric)
            sns.heatmap(tab,annot=True,fmt='.3f',cmap='Blues',ax=ax);ax.set(title=metric,ylabel='')
        self.save(fig,'internal_grid','24 configurations — scores de selection finale, pas evaluation independante',
                  'Tous les essais, favorables ou non, sont conserves ; A/C ont exactement la meme grille.',
                  'AP moyenne de cinq plis de selection ; seuil F1 appris sur leurs OOF. Ne pas presenter ces maxima comme des scores de test.')
        for v in ['A','C']:
            fig,axes=plt.subplots(1,3,figsize=(14,4.5));models=['logistic','decision_tree','random_forest','gradient_boosting']
            for ax,metric in zip(axes,['recall','f1','average_precision']):
                x=np.arange(4)
                before=[self.initial.loc[self.initial.variant.eq(v)&self.initial.model.eq(m),'validation_'+metric+'_mean'].iloc[0] for m in models]
                native=[self.means.set_index('procedure').loc[f'family_{m}_{v}','native_'+metric+'_mean'] for m in models]
                after=[self.means.set_index('procedure').loc[f'family_{m}_{v}','validation_'+metric+'_mean'] for m in models]
                for offset,vals,title in [(-.25,before,'Initial'),(0,native,'Optimise seuil 0,5'),(.25,after,'Optimise seuil interne')]:ax.bar(x+offset,vals,width=.24,label=title)
                ax.set_xticks(x,[LABELS[m] for m in models],rotation=25,ha='right');ax.set(ylabel=metric,ylim=(0,1))
            axes[-1].legend(fontsize=8)
            self.save(fig,'before_after_'+v,'Avant/apres — '+v+' — moyennes des memes cinq validations externes',
                      'Le graphique separe le classement (AP) et les effets de seuil sur Recall/F1.',
                      'Avant : configurations fixes historiquement explorees ; apres : selection interne par famille. Differences exploratoires, pas preuve causale ou externe reelle.')
        fig,axes=plt.subplots(1,2,figsize=(12,4.5))
        for key in ['selected_all','selected_A','selected_C']:
            f=self.outer.loc[self.outer.procedure.eq(key)].sort_values('outer_fold')
            for ax,metric in zip(axes,['average_precision','f1']):ax.plot(f.outer_fold,f['validation_'+metric],'o-',label=key);ax.set(xlabel='Fold externe',ylabel=metric,ylim=(0,1))
        axes[-1].legend(fontsize=8)
        self.save(fig,'outer_variability','Dispersion externe — procedures globale, A et C',
                  'Les resultats de chaque fold sont conserves avec leur configuration et leur seuil propres.',
                  'Les cinq trains se recouvrent ; ces points ne sont pas cinq experiences independantes.')
        fig,ax=plt.subplots(figsize=(9,4.5))
        for key in ['selected_all','selected_A','selected_C']:
            f=self.outer.loc[self.outer.procedure.eq(key)].sort_values('outer_fold');ax.plot(f.outer_fold,f.threshold,'o-',label=key)
        ax.set(xlabel='Fold externe',ylabel='Seuil appris depuis OOF internes',ylim=(0,1));ax.legend(fontsize=8)
        self.save(fig,'thresholds','Seuils academiques internes — appliques sans modification en externe',
                  f"Seuil du candidat final issu de selection developpement : {self.candidate['threshold']:.6f}.",
                  'Ce seuil maximise un F1 academique interne ; aucune capacite ou matrice de couts RH reelle fournie.')
        fig,axes=plt.subplots(1,2,figsize=(12,5))
        for key in ['selected_all','selected_A','selected_C']:
            f=self.oof[key];b=reliability_bins(f.y_true,f.p_yes);b=b[b['count']>0]
            axes[0].plot(b.mean_probability,b.observed_rate,'o-',label=key);axes[1].hist(f.p_yes,bins=np.linspace(0,1,11),histtype='step',label=key)
        axes[0].plot([0,1],[0,1],'k--');axes[0].set(xlabel='Probabilite moyenne predite',ylabel='Taux reel dans intervalle',xlim=(0,1),ylim=(0,1))
        axes[1].set(xlabel='Probabilite predite',ylabel='Effectif');axes[0].legend(fontsize=8);axes[1].legend(fontsize=8)
        self.save(fig,'calibration','Qualite probabiliste apres optimisation — OOF externes',
                  'Brier, Log Loss, moyenne predite et prevalence sont exportes ; aucun calibrateur appris.',
                  'Melange de modeles par fold, petites cellules aux probabilites elevees ; pertes probabilistes et calibration seule sont distinctes.')
        fig,axes=plt.subplots(1,2,figsize=(12,5));diff=pd.read_csv(self.metrics/'paired_bootstrap.csv')
        for ax,metric in zip(axes,['f1','average_precision']):
            part=diff[diff.metric.eq(metric)].reset_index(drop=True)
            for i,r in part.iterrows():ax.plot([r.lower,r.upper],[i,i],lw=2);ax.plot(r.observed_difference,i,'o')
            ax.axvline(0,ls='--',color='gray');ax.set_yticks(range(len(part)),[r.left+' - '+r.right for r in part.itertuples()]);ax.set(xlabel='Difference '+metric)
        self.save(fig,'paired_bootstrap','Bootstrap apparie — 400 tirages communs des groupes entiers',
                  'Traits : quantiles 2,5-97,5 % ; point : difference observee sur les OOF.',
                  'Conditionnel aux OOF deja produites ; ne capture pas toute la variabilite de reentrainement ou selection, pas correction de multiplicite.')
        fig,axes=plt.subplots(1,2,figsize=(12,4.5));models=['logistic','decision_tree','random_forest','gradient_boosting'];x=np.arange(4)
        for ax,v in zip(axes,['A','C']):
            before=[];after=[]
            for m in models:
                b=self.initial.loc[self.initial.variant.eq(v)&self.initial.model.eq(m)].iloc[0]
                a=self.means.set_index('procedure').loc[f'family_{m}_{v}']
                before.append(b.train_f1_mean-b.validation_f1_mean);after.append(a.gap_f1)
            ax.bar(x-.15,before,.3,label='Initial');ax.bar(x+.15,after,.3,label='Optimise, seuil interne')
            ax.set_xticks(x,[LABELS[m] for m in models],rotation=25,ha='right');ax.set(title=v,ylabel='F1 train - validation');ax.legend(fontsize=8)
        self.save(fig,'overfitting','Ecarts train/validation — diagnostic de generalisation',
                  'Regles de complexite et ponderation sont enregistrees ; profondeurs/feuilles reelles dans fit_log.csv.',
                  'Le seuil modifie aussi cet ecart ; le comparer ne permet pas d’attribuer tout changement a la regularisation seule.')
        for attr in ['gender','marital_status','age_band']:
            f=self.fairness_results.loc[self.fairness_results.attribute.eq(attr)&self.fairness_results.procedure.eq('selected_all')].sort_values('category')
            fig,axes=plt.subplots(1,3,figsize=(13,4.5))
            for ax,metric in zip(axes,['recall','fpr','alert_rate']):
                y=np.arange(len(f));ax.hlines(y,f[metric+'_lower'],f[metric+'_upper']);ax.plot(f[metric],y,'o')
                ax.set_yticks(y,f.category);ax.set(xlabel=metric,xlim=(0,1))
            self.save(fig,'fairness_'+attr,'Procedure globale — disparites exploratoires : '+attr,
                      'Effectifs, profils, groupes de chaque classe et 300 bootstraps publies sous forme agregee seulement.',
                      'Disparite observee ne prouve pas discrimination ; categories minimales conservees, pas d’usage individuel defavorable.')

    def report(self):
        main=self.means.loc[self.means.procedure.isin(['selected_all','selected_A','selected_C'])]
        columns=['procedure']+[f'validation_{m}_mean' for m in METRICS]
        text='# Rapport d’optimisation — etape 11\n\nCampagne pre-enregistree du 6 decembre 2026. Developpement uniquement ; test final non analyse.\n\n'
        text+='## Budget et candidat\n\n'+json.dumps(self.e.summary,ensure_ascii=False,indent=2)+'\n\n'
        text+='Candidat : `'+self.candidate['config']['config_id']+'`, seuil academique '+str(self.candidate['threshold'])+'. Reference professionnelle : `'+self.reference['config']['config_id']+'`. Selection AP avec bande de decision 0,005 et departages predeclares ; pas maximisation a posteriori du score externe.\n\n'
        text+='## Evaluations externes de procedures\n\n'+markdown_table(main[columns])
        text+='\nEcarts-types et scores natifs 0,5 : external_summary.csv. Metriques OOF regroupees distinctes :\n\n'+markdown_table(self.pooled.loc[self.pooled.procedure.isin(['selected_all','selected_A','selected_C']),['procedure',*METRICS]])
        text+='\n## Selections par fold externe\n\n'+markdown_table(self.outer.loc[self.outer.procedure.eq('selected_all'),['outer_fold','config_id','threshold','internal_ap_mean','validation_recall','validation_f1','validation_average_precision','gap_f1']])
        text+='\nCes configurations differentes evaluent une procedure ; elles ne sont pas un modele unique deja fige. Le candidat final est choisi ensuite par la meme regle sur les cinq folds du developpement entier ; ses scores de selection ne constituent pas une nouvelle evaluation independante.\n'
        text+='\n## Selection finale, tous les essais conserves\n\n'+markdown_table(self.final[['config_id','ap_mean','ap_std','threshold','f1_at_selected_threshold','brier','fair_recall_gap','fair_fpr_gap']])
        text+='\n## Probabilites\n\n'+markdown_table(self.calibration[['procedure','brier','log_loss','mean_probability','observed_rate']])
        text+='\nPas de recalibration apprise : aucun benefice de sigmoide/isotone n’est revendique sans essai. Elles demanderaient une nouvelle procedure interne groupee et un budget distinct ; ajouter un calibrateur selon les scores externes invaliderait la comparaison telle que preregistree.\n'
        ci=pd.read_csv(self.metrics/'paired_bootstrap.csv')
        text+='\n## Incertitude appariee\n\n'+markdown_table(ci.loc[ci.metric.isin(['f1','average_precision','brier'])])
        text+='\n## Equite, procedure globale\n\n'+markdown_table(self.fairness_results.loc[self.fairness_results.procedure.eq('selected_all'),['attribute','category','groups','positive_groups','eligible','observed_rate','precision','recall','fpr','fnr','alert_rate']])
        text+='\nComparer les differences et intervalles avec les references historiques dans fairness_before_after.csv et fairness_contrasts.csv. Le seuil choisi pour F1 peut amplifier certains taux de fausses alertes ou disparites. Les mesures internes d’equite ne sont pas une garantie de legitimite, ni une preuve causale.\n'
        text+='\n## Limites et arret\n\n21 configurations historiques deja explorees, analyses globales avant split, donnees generees, generateur de badgeages et droits inconnus. Les plis externes reutilises ne creent pas une population externe ; le bootstrap sur OOF fixes n’inclut pas tous les reentrainements. AP, F1, pertes, temps, stabilite et complexite ne suffisent pas a autoriser un usage individuel. Pas de nouvelles donnees synthetiques, test final, push, recommandations RH definitives ou soutenance. Les tests, erreurs et revue visuelle figurent dans BILAN_ETAPE_11.md et verification_etape_11.json.\n'
        (self.root/'docs/RAPPORT_OPTIMISATION.md').write_text(text,encoding='utf-8')
        dump(self.metrics/'catalogue_figures.json',self.catalog)
        return self.catalog

    def all(self):
        self.tables();self.robustness();self.fairness();self.figures_all();return self.report()
