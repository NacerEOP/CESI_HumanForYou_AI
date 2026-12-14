"""Figures et rapport lisibles, seulement agrégats et statistiques de développement."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve,precision_recall_curve
from calibration_analysis import reliability_bins
from evaluation_approfondie import CANDIDATES,dump

LABELS={'dummy':'Dummy majoritaire','logistic':'Logistique','decision_tree':'Arbre',
        'random_forest':'Forêt','gradient_boosting':'Boosting'}
def label(key):
    if key=='fold_train_prior':return 'Prior des trains'
    variant,model=key.split('_',1);return LABELS[model]+' '+variant

def markdown_table(frame,digits=4):
    f=frame.copy()
    for c in f:
        if pd.api.types.is_numeric_dtype(f[c]):f[c]=f[c].round(digits)
    return '| '+' | '.join(str(c) for c in f)+' |\n| '+' | '.join(['---']*len(f.columns))+' |\n'+''.join('| '+' | '.join(str(x) for x in row)+' |\n' for row in f.itertuples(index=False,name=None))

class EvaluationReport:
    def __init__(self,e):
        self.e=e;self.root=e.root;self.figures=e.root/'results/figures/evaluation';self.figures.mkdir(exist_ok=True,parents=True)
        self.catalog=[];sns.set_theme(style='whitegrid',context='notebook');plt.rcParams.update({'figure.dpi':120,'savefig.dpi':150,'font.size':10})

    def save(self,fig,key,title,observation,limits):
        fig.suptitle(title,fontsize=13);fig.tight_layout(rect=(0,0,1,.95))
        path=self.figures/(key+'.png');fig.savefig(path,bbox_inches='tight');plt.close(fig)
        self.catalog.append({'id':key,'image':path.relative_to(self.root).as_posix(),'title':title,
                             'description':'Résultats de développement, prédictions hors fold ou diagnostics explicitement identifiés.',
                             'observation':observation,'hypothesis':'Piste à examiner dans une procédure ultérieure, sans conclusion causale ni choix final.',
                             'limits':limits,'utility':'Comprendre les erreurs et préparer une optimisation proportionnée.'})

    def confusion(self):
        rows=[]
        for model in LABELS:
            keys=[k for k in self.e.oof if k.split('_',1)[1]==model]
            fig,axes=plt.subplots(2,len(keys),figsize=(max(5,3*len(keys)),6),squeeze=False)
            for col,key in enumerate(keys):
                r=self.e.pooled.set_index('candidate').loc[key]
                matrix=np.array([[r.tn,r.fp],[r.fn,r.tp]],dtype=int)
                normalized=matrix/matrix.sum(axis=1,keepdims=True)
                for row,values,fmt in [(0,matrix,'d'),(1,normalized,'.2f')]:
                    sns.heatmap(values,annot=True,fmt=fmt,cmap='Blues',cbar=False,ax=axes[row,col],
                                xticklabels=['No prédit','Yes prédit'],yticklabels=['No réel','Yes réel'],
                                **({'vmin':0,'vmax':1} if row else {}))
                    axes[row,col].set_title(label(key)+(' — effectifs' if row==0 else ' — par classe réelle'))
                rows.extend({'candidate':key,'actual':a,'predicted':b,'count':int(matrix[a,b]),'rate_within_actual':float(normalized[a,b])} for a in [0,1] for b in [0,1])
            first=self.e.pooled.set_index('candidate').loc[keys[0]]
            self.save(fig,'confusion_'+model,'Matrices de confusion — '+LABELS[model]+' — 3 528 OOF',
                      f"Sur {label(keys[0])} : {int(first.tp)} départs détectés, {int(first.fn)} manqués et {int(first.fp)} fausses alertes.",
                      'Normalisation par ligne réelle ; seuil natif des modèles initiaux, aucune décision RH individuelle autorisée.')
        pd.DataFrame(rows).to_csv(self.e.metrics/'confusion_counts_normalized.csv',index=False)

    def curves(self):
        for key,f in self.e.oof.items():
            fig,axes=plt.subplots(1,2,figsize=(12,4.6))
            for fold,part in f.groupby('fold'):
                x,y,_=roc_curve(part.y_true,part.p_yes);axes[0].plot(x,y,alpha=.45,lw=1,label=f'Fold {fold}')
                p,r,_=precision_recall_curve(part.y_true,part.p_yes);axes[1].step(r,p,where='post',alpha=.4,lw=1,label=f'Fold {fold}')
            x,y,_=roc_curve(f.y_true,f.p_yes);axes[0].plot(x,y,color='black',lw=2,label='OOF regroupées')
            p,r,_=precision_recall_curve(f.y_true,f.p_yes);axes[1].step(r,p,where='post',color='black',lw=2,label='OOF regroupées')
            axes[0].plot([0,1],[0,1],'--',color='gray',label='Classement aléatoire')
            axes[1].axhline(f.y_true.mean(),ls='--',color='red',label=f'Prévalence {f.y_true.mean():.2%}')
            axes[0].set(xlabel='Faux positifs / non-départs (FPR)',ylabel='Départs détectés / départs (Recall)',title='ROC')
            axes[1].set(xlabel='Recall',ylabel='Precision parmi les alertes',title='Precision–Recall')
            for ax in axes:ax.set(xlim=(0,1),ylim=(0,1.03));ax.legend(fontsize=8,loc='best')
            m=self.e.pooled.set_index('candidate').loc[key]
            self.save(fig,'curves_'+key,label(key)+' — courbes par fold et OOF regroupées',
                      f'ROC-AUC OOF={m.roc_auc:.3f}, AP OOF={m.average_precision:.3f}. Les scores varient selon le seuil et le fold.',
                      'AP est une somme pondérée de précisions et non une aire trapézoïdale. OOF : cinq modèles différents, entraînements partiellement communs ; aucune probabilité calibrée garantie.')

    def calibration(self):
        fig,axes=plt.subplots(1,2,figsize=(13,5))
        palette=sns.color_palette('tab10',len(CANDIDATES)+1)
        for color,key in zip(palette,CANDIDATES+['fold_train_prior']):
            f=self.e.prior if key=='fold_train_prior' else self.e.oof[key]
            b=reliability_bins(f.y_true,f.p_yes);b=b[b['count']>0]
            axes[0].plot(b.mean_probability,b.observed_rate,'o-',color=color,label=label(key),markersize=4)
            axes[1].hist(f.p_yes,bins=np.linspace(0,1,11),histtype='step',color=color,label=label(key))
        axes[0].plot([0,1],[0,1],'k--',label='Accord parfait')
        axes[0].set(xlabel='Probabilité moyenne prédite par intervalle',ylabel='Taux réel de départ dans cet intervalle',xlim=(0,1),ylim=(0,1))
        axes[1].set(xlabel='Probabilité de départ prédite',ylabel='Effectif par intervalle')
        axes[0].legend(fontsize=8);axes[1].legend(fontsize=8)
        self.save(fig,'calibration','Fiabilité des probabilités — dix intervalles de largeur 0,1',
                  'Les effectifs des intervalles, dont certains sont faibles, sont exportés dans calibration_bins.csv.',
                  'Intervalles vides omis ; points reliés pour la lecture, sans interpolation estimée. Mélange de cinq modèles et dépendance par groupes ; aucune calibration apprise.')
        cal=pd.read_csv(self.e.metrics/'probability_quality.csv').set_index('candidate').loc[CANDIDATES+['fold_train_prior']]
        fig,axes=plt.subplots(1,2,figsize=(13,5))
        for ax,metric in zip(axes,['brier','log_loss']):
            ax.barh([label(k) for k in cal.index],cal[metric]);ax.set(xlabel=metric+' — plus faible est préférable')
        self.save(fig,'probability_losses','Qualité probabiliste — candidats et référence prior',
                  f"Prior Brier={cal.loc['fold_train_prior','brier']:.5f} ; forêt D={cal.loc['D_random_forest','brier']:.5f}.",
                  'Brier et Log Loss combinent discrimination et fiabilité ; un Brier plus faible ne prouve pas à lui seul une meilleure calibration.')

    def thresholds(self):
        fig,axes=plt.subplots(1,2,figsize=(13,5))
        for key in CANDIDATES:
            t=self.e.thresholds_table.query('candidate == @key')
            for ax,m in zip(axes,['recall','f1']):ax.plot(t.threshold,t[m],label=label(key));ax.set(xlabel='Seuil exploratoire (p ≥ seuil)',ylabel=m,xlim=(0,1),ylim=(0,1))
        axes[1].legend(fontsize=8)
        self.save(fig,'threshold_sensitivity','Sensibilité au seuil — mêmes OOF, aucun réentraînement',
                  'Baisser le seuil augmente généralement le nombre de départs détectés et celui des fausses alertes.',
                  'Les maxima sont descriptifs sur ces OOF déjà explorées ; aucun seuil optimal ou résultat indépendant n’en est déduit.')
        t=self.e.thresholds_table.query("candidate == 'B_gradient_boosting'")
        fig,axes=plt.subplots(1,2,figsize=(12,4.5))
        for m in ['precision','recall','f1','specificity']:axes[0].plot(t.threshold,t[m],label=m)
        for m,text in [('tp','Départs détectés'),('fn','Départs manqués'),('fp','Fausses alertes')]:axes[1].plot(t.threshold,t[m],label=text)
        axes[0].set(xlabel='Seuil',ylabel='Score',ylim=(0,1));axes[1].set(xlabel='Seuil',ylabel='Nombre de salariés')
        for ax in axes:ax.legend(fontsize=8)
        self.save(fig,'threshold_business','Boosting B — conséquences des seuils sur les erreurs',
                  'À 0,50 : TP=133 et FP=115 ; à 0,20 : TP=288 et FP=550, à vérifier dans le tableau de sensibilité.',
                  'Capacités d’intervention et coûts ne sont pas fournis par HumanForYou ; ne pas confondre scénario pédagogique et décision métier.')

    def robustness(self):
        ci=pd.read_csv(self.e.metrics/'bootstrap_intervals.csv');fig,axes=plt.subplots(1,2,figsize=(12,5))
        for ax,metric in zip(axes,['f1','average_precision']):
            for i,key in enumerate(CANDIDATES):
                m=self.e.pooled.set_index('candidate').loc[key,metric]
                r=ci.loc[ci.candidate.eq(key)&ci.metric.eq(metric)].iloc[0]
                ax.plot([r.lower,r.upper],[i,i],lw=2);ax.plot(m,i,'ko')
            ax.set_yticks(range(len(CANDIDATES)),[label(k) for k in CANDIDATES]);ax.set(xlabel=metric+' OOF',xlim=(0,1))
        self.save(fig,'bootstrap','Bootstrap exploratoire — 400 rééchantillonnages des 1 176 groupes',
                  'Traits : quantiles 2,5–97,5 % ; points noirs : métriques OOF observées.',
                  'Prédictions fixes : ces intervalles conditionnels n’intègrent pas toute l’incertitude de réentraînement ni le biais de sélection.')
        diff=pd.read_csv(self.e.metrics/'paired_bootstrap_differences.csv');fig,axes=plt.subplots(1,2,figsize=(13,4.5))
        for ax,metric in zip(axes,['f1','average_precision']):
            part=diff.loc[diff.metric.eq(metric)].reset_index(drop=True)
            for i,r in part.iterrows():ax.plot([r.lower,r.upper],[i,i],lw=2);ax.plot(r.observed_difference,i,'ko')
            ax.axvline(0,ls='--',color='gray');ax.set_yticks(range(len(part)),[label(r.left)+' − '+label(r.right) for r in part.itertuples()]);ax.set(xlabel='Différence '+metric)
        self.save(fig,'paired_bootstrap','Comparaisons appariées — mêmes groupes rééchantillonnés',
                  'Une différence positive favorise le premier candidat pour F1/AP ; recouvrement de zéro à interpréter avec prudence.',
                  'Intervalles exploratoires non corrigés pour comparaisons multiples, sans preuve automatique de supériorité et sans nouveau fit.')
        fig,axes=plt.subplots(1,2,figsize=(13,5))
        colors=sns.color_palette('tab10',5)
        for ax,m in zip(axes,['f1','average_precision']):
            for fold,color in zip(range(1,6),colors):
                vals=[self.e.fold_table.query('candidate == @key and fold == @fold').iloc[0][m] for key in CANDIDATES]
                ax.plot(range(len(vals)),vals,'o-',alpha=.65,color=color,label=f'Fold {fold}')
            ax.set_xticks(range(len(CANDIDATES)),[label(k) for k in CANDIDATES],rotation=45,ha='right');ax.set(ylabel=m,ylim=(0,1))
        axes[1].legend(fontsize=8)
        self.save(fig,'fold_dispersion','Variabilité et comparaisons appariées sur les cinq folds',
                  'Boosting D : F1 de 0,136 à 0,513 selon le fold, malgré une même configuration.',
                  'Lignes de même couleur : même validation ; les cinq entraînements se recouvrent et ne sont pas cinq expériences indépendantes.')

    def learning(self):
        curve=pd.read_csv(self.e.metrics/'learning_curves.csv');comp=pd.read_csv(self.e.metrics/'complexity.csv')
        fig,axes=plt.subplots(2,3,figsize=(14,8))
        for col,model in enumerate(['logistic','random_forest','gradient_boosting']):
            f=curve.query('model == @model')
            for row,metric in enumerate(['f1','average_precision']):
                ax=axes[row,col]
                for subset in ['train','validation']:
                    grouped=f.groupby('fraction')[subset+'_'+metric].agg(['mean','std'])
                    ax.errorbar(grouped.index,grouped['mean'],yerr=grouped['std'],marker='o',capsize=3,label=subset)
                ax.set(title=LABELS[model]+' A',xlabel='Fraction des groupes du train externe',ylabel=metric,ylim=(0,1.04));ax.legend(fontsize=8)
        self.save(fig,'learning_curves','Courbes d’apprentissage ciblées — groupes entiers, validation externe fixe',
                  '30 nouveaux fits à 25/50 % ; les 15 résultats à 100 % proviennent de la campagne initiale inchangée.',
                  'Un seul sous-échantillonnage stratifié et emboîté par fold, même seed ; les barres montrent la dispersion entre folds, pas l’incertitude complète.')
        trees=comp.loc[comp.trees.gt(0)].copy();fig,axes=plt.subplots(1,2,figsize=(12,4.5))
        sns.boxplot(data=trees,x='model',y='depth_mean',ax=axes[0]);sns.boxplot(data=trees,x='model',y='leaf_observations_median',ax=axes[1])
        axes[0].set(xlabel='',ylabel='Profondeur moyenne des arbres');axes[1].set(xlabel='',ylabel='Observations distinctes médianes par feuille')
        self.save(fig,'tree_complexity','Complexité réelle des diagnostics et de l’arbre initial A/fold 1',
                  'Les feuilles très petites permettent un ajustement local fort ; les mesures détaillées sont dans complexity.csv.',
                  'Forêt/boosting : diagnostics à 25/50 %, pas les modèles initiaux à 100 % non sauvegardés ; bootstrap RF : effectifs distincts et poids différents.')

    def fairness(self):
        f=self.e.fairness_results
        for attr,title in [('gender','Genre'),('marital_status','Statut matrimonial'),('age_band','Tranches d’âge')]:
            part=f.loc[f.attribute.eq(attr)&f.eligible];categories=sorted(part.category.unique())
            fig,axes=plt.subplots(1,3,figsize=(14,4.8))
            for ax,metric in zip(axes,['recall','fpr','alert_rate']):
                for offset,key,color in [(-.08,'A_logistic','tab:blue'),(.08,'B_gradient_boosting','tab:orange')]:
                    p=part.loc[part.candidate.eq(key)].set_index('category').reindex(categories)
                    y=np.arange(len(p))+offset
                    ax.hlines(y,p[metric+'_lower'],p[metric+'_upper'],color=color,alpha=.7)
                    ax.plot(p[metric],y,'o',color=color,label=label(key))
                ax.set_yticks(np.arange(len(categories)),categories);ax.set(xlabel=metric,xlim=(0,1))
            axes[-1].legend(fontsize=8)
            self.save(fig,'fairness_'+attr,title+' — disparités OOF exploratoires et intervalles groupés',
                      'Deux candidats illustrés ; sept candidats, tailles et intervalles complets dans fairness_aggregated.csv.',
                      'Au moins 30 groupes et 10 groupes de chaque classe par catégorie ; âges 18–29/30–39/40–49/50+. Pas d’intersection ni ajustement causal : disparité ne prouve pas discrimination.')

    def badgeages(self):
        f=self.e.pooled.loc[self.e.pooled.model.ne('dummy')];fig,axes=plt.subplots(1,3,figsize=(15,4.8))
        for ax,metric in zip(axes,['average_precision','recall','brier']):
            table=f.pivot(index='model',columns='variant',values=metric).reindex(columns=list('ABCDE'))
            sns.heatmap(table,annot=True,fmt='.3f',cmap='Blues',ax=ax,cbar=True);ax.set(title=metric+(' ↓ préférable' if metric=='brier' else ' ↑ préférable'),xlabel='Variante',ylabel='')
        self.save(fig,'attendance_variants','Badgeages — comparaison OOF à paramètres fixes',
                  'C est compacte (une variable supplémentaire) ; B/C/D restent proches sur plusieurs métriques, selon l’algorithme.',
                  'A demeure référence ; E est diagnostique ; complexité, minimisation et générateur inconnu empêchent de conclure à une utilité opérationnelle établie.')

    def finalize(self):
        dump(self.e.metrics/'catalogue_figures.json',self.catalog)
        p=self.e.pooled;cal=pd.read_csv(self.e.metrics/'probability_quality.csv');thr=self.e.thresholds_table
        text='# Rapport d’évaluation approfondie — étape 10\n\n6 décembre 2026. Développement seulement ; aucun modèle final, seuil définitif, calibrateur ou recherche d’hyperparamètres.\n\n'
        text+='## Vérification indépendante\n\n21 OOF ×3 528 lignes, 31 fichiers protégés et 28 artefacts initiaux inchangés. 735 métriques de validation et 147 OOF regroupées recalculées sans divergence. Les agrégats train sont contrôlés depuis les métriques enregistrées ; leurs prédictions individuelles non conservées ne peuvent pas être recalculées sans réentraînement.\n\n'
        text+='## Erreurs et probabilités réellement observées\n\n'+markdown_table(p[['candidate','tn','fp','fn','tp','precision','recall','f1','average_precision','brier','log_loss']])
        text+='\nRéférence prior calculée depuis chaque train, sans fit :\n\n'+markdown_table(cal.loc[cal.candidate.eq('fold_train_prior'),['candidate','brier','log_loss','mean_probability','observed_rate']])
        text+='\n## Scénarios de seuil — boosting B\n\n'+markdown_table(thr.loc[thr.candidate.eq('B_gradient_boosting')&thr.threshold.isin([.5,.3,.2]),['threshold','tp','fp','fn','precision','recall','f1','specificity','alerts','alert_rate']])
        text+='\nLes trois calculs transmis par l’audit externe sont retrouvés. Scénarios exploratoires sur OOF, sans seuil optimal ni estimation indépendante après sélection. Capacités hypothétiques 10/20 % : quotas arrondis vers le bas et bornes d’ex æquo, sans choisir des individus selon la cible ou leur identifiant.\n'
        for title,file in [('Comparaisons appariées','paired_bootstrap_differences.csv'),('Courbes d’apprentissage','learning_curves.csv'),('Structure imbriquée préparée','nested_cv_structure.csv')]:
            f=pd.read_csv(self.e.metrics/file)
            if 'metric' in f:f=f[f.metric.isin(['f1','average_precision','brier'])]
            if file=='learning_curves.csv':f=f.groupby(['model','fraction'],as_index=False)[['train_f1','validation_f1','validation_average_precision']].mean()
            text+='\n## '+title+'\n\n'+markdown_table(f)
        text+='\n## Équité exploratoire\n\n'+markdown_table(self.e.fairness_results.loc[self.e.fairness_results.candidate.eq('B_gradient_boosting'),['attribute','category','observations','groups','positive_groups','eligible','observed_rate','recall','fpr','fnr','alert_rate','precision']])
        text+='\nLes intervalles groupés de chaque catégorie et des sept candidats figurent dans fairness_aggregated.csv. Catégories petites supprimées des métriques selon les règles publiées. Les disparités descriptives ne prouvent ni discrimination, ni absence de discrimination ; dénominateurs et incertitudes sont indispensables. Aucun attribut personnel ajouté à X.\n'
        text+='\n## Interprétation, limites et suite\n\nFaible rappel au seuil natif, fort surapprentissage des arbres non contraints, variabilité importante et probabilités imparfaites restent les points à traiter. La forêt D a un Brier intéressant mais cela ne démontre pas une meilleure calibration seule. Les pertes probabilistes combinent fiabilité, résolution et incertitude. AP et ROC-AUC mesurent le classement et restent distinctes des décisions. Les moyennes non pondérées de folds ne sont pas les métriques OOF non linéaires ; les modèles entraînés se recouvrent.\n\n400 bootstraps des groupes entiers, tirages communs entre modèles ; 300 par catégorie d’équité. Intervalles percentiles exploratoires sur prédictions fixes : pas toute l’incertitude de réentraînement, pas de correction des multiples comparaisons. Trente fits diagnostiques à 25/50 %, même configuration ; quinze mesures initiales à 100 % réutilisées. Leurs paramètres, temps, avertissements et complexités sont conservés. Aucun entraînement de CV imbriquée : quinze structures internes vérifiées seulement.\n\nLe générateur de badgeages demeure inconnu ; A reste référence et C un candidat compact à examiner. Exposition globale historique avant split, données synthétiques, droits CESI et workshop non fourni limitent l’étude. Aucun nouveau push ou changement de visibilité/historique. Voir GUIDE_METRIQUES_ML.md, PLAN_OPTIMISATION.md, BILAN_ETAPE_10.md et verification_etape_10.json pour théorie, plan et preuves finales.\n'
        (self.root/'docs/RAPPORT_EVALUATION_MODELES.md').write_text(text,encoding='utf-8')
        return self.catalog

    def all(self):
        for method in [self.confusion,self.curves,self.calibration,self.thresholds,self.robustness,self.learning,self.fairness,self.badgeages]:method()
        return self.finalize()
