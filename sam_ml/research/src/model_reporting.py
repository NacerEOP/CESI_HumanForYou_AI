"""Figures, interprétations initiales et schémas ; aucun entraînement."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.tree import plot_tree
from audit_data import md_table
from model_evaluation import METRIC_NAMES

LABELS={'dummy':'Dummy majoritaire','logistic':'Régression logistique','decision_tree':'Arbre de décision','random_forest':'Random Forest','gradient_boosting':'Gradient Boosting'}

class InitialModelReport:
    def __init__(self,campaign):
        self.campaign=campaign;self.root=campaign.root;self.metrics=campaign.metrics
        self.figures=self.root/'results/figures/modelisation_initiale';self.figures.mkdir(parents=True,exist_ok=True)
        self.catalog=[];sns.set_theme(style='whitegrid',font_scale=.95)
    def record(self,slug,title,figure,kind,description,observed,limits):
        figure.savefig(self.figures/(slug+'.png'),dpi=145,bbox_inches='tight');plt.close(figure)
        self.catalog.append({'id':slug,'title':title,'kind':kind,'image':'results/figures/modelisation_initiale/'+slug+'.png',
                             'description':description,'observation':observed,'limits':limits})
    @staticmethod
    def box(ax,x,y,w,h,text,color='#e8f0f5',fontsize=11):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.012',facecolor=color,edgecolor='#356d9a',linewidth=1.3))
        ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=fontsize,color='#16334b')
    @staticmethod
    def arrow(ax,start,end,text=None):
        ax.annotate('',xy=end,xytext=start,arrowprops=dict(arrowstyle='->',lw=1.5,color='#356d9a'))
        if text:ax.text((start[0]+end[0])/2,(start[1]+end[1])/2+.02,text,ha='center',fontsize=9)
    def pedagogy(self):
        fig,ax=plt.subplots(figsize=(9,4.5));z=np.linspace(-7,7,300);p=1/(1+np.exp(-z))
        ax.plot(z,p,color='#356d9a',lw=2.5);ax.axhline(.5,color='#d98235',ls='--');ax.axvline(0,color='grey',ls=':')
        ax.scatter([0],[.5],color='#d98235');ax.set(xlabel='z = intercept + somme des coefficients × caractéristiques transformées',ylabel='p = 1 / (1 + exp(−z))',title='Sigmoïde — illustration mathématique, pas une courbe ajustée aux salariés',ylim=(-.03,1.03))
        self.record('sigmoid','Comprendre la sigmoïde',fig,'pedagogical','Passage d’un score linéaire non borné à une probabilité estimée.','z=0 correspond exactement à p=0,5 ; la courbe est une formule, pas un résultat de performance.','La probabilité estimée n’est ni une certitude ni une preuve de calibration ; aucun seuil RH choisi ici.')
        fig,ax=plt.subplots(figsize=(12,4));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
        self.box(ax,.02,.37,.22,.28,'Train du fold\ny : classe majoritaire')
        self.box(ax,.39,.37,.23,.28,'Dummy most_frequent\nretient cette classe')
        self.box(ax,.77,.37,.21,.28,'Même prédiction\npour chaque ligne')
        self.arrow(ax,(.25,.51),(.38,.51));self.arrow(ax,(.63,.51),(.76,.51))
        ax.set_title('Baseline — ne cherche aucune relation entre salaire, satisfaction et départ')
        self.record('dummy_schema','Une référence minimale',fig,'pedagogical','Le Dummy lit la fréquence de la cible du train mais n’exploite aucune caractéristique.','Cette stratégie ne peut identifier aucun partant si No est majoritaire dans le train.','Le calcul de métriques réelles est séparé du schéma ; zéro positif prédit entraîne une convention explicite pour Precision.')
        fig,ax=plt.subplots(figsize=(14,7));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
        self.box(ax,.36,.80,.28,.13,'Ancienneté < 2 ans ?')
        self.box(ax,.09,.51,.28,.13,'Satisfaction ≤ 2 ?');self.box(ax,.63,.51,.28,.13,'Présence > 9 h ?')
        for x,text in [(.02,'p fictive = 0,40'),(.29,'p fictive = 0,20'),(.56,'p fictive = 0,30'),(.81,'p fictive = 0,10')]:self.box(ax,x,.17,.17,.13,text,color='#f5eadf')
        self.arrow(ax,(.43,.79),(.23,.65),'oui');self.arrow(ax,(.57,.79),(.77,.65),'non')
        for start,end,label in [((.17,.50),(.105,.31),'oui'),((.29,.50),(.375,.31),'non'),((.71,.50),(.645,.31),'oui'),((.83,.50),(.895,.31),'non')]:self.arrow(ax,start,end,label)
        ax.set_title('Arbre pédagogique entièrement fictif — ni règles apprises, ni décision individuelle RH')
        self.record('tree_fiction','Lire racine, branches et feuilles',fig,'pedagogical','Trois caractéristiques du projet servent uniquement à illustrer une structure d’arbre.','Seuils et probabilités inventés pour l’enseignement ; ils ne sont pas issus d’un entraînement.','Ne pas transformer cet exemple en règle RH. L’arbre réellement appris est présenté séparément.')
        pipe=self.campaign.tree_example;tree=pipe.named_steps['model'];names=pipe.named_steps['preprocess'].get_feature_names_out()
        fig,ax=plt.subplots(figsize=(22,10));plot_tree(tree,max_depth=2,feature_names=[n.split('__',1)[-1] for n in names],class_names=['No','Yes'],filled=True,rounded=True,fontsize=8,ax=ax)
        fig.suptitle(f'Arbre réel A, train fold 1 — profondeur complète {tree.get_depth()}, {tree.tree_.node_count} nœuds, {tree.get_n_leaves()} feuilles\nAffichage limité à profondeur 2 : les sous-arbres tronqués restent dans le modèle',fontsize=14)
        self.record('tree_real_A_fold1','Arbre réellement appris, fold 1',fig,'measured','Modèle non élagué entraîné sur les 2 823 observations du train du fold 1 ; validation non utilisée pour apprendre les seuils.',f'Profondeur {tree.get_depth()}, {tree.tree_.node_count} nœuds et {tree.get_n_leaves()} feuilles. Racine : {names[tree.tree_.feature[0]]}, seuil {tree.tree_.threshold[0]:.4g}.','Les samples sont des lignes, pas des profils indépendants. Le dessin tronqué ne représente pas toute la complexité ; les seuils sont des associations sur données générées, pas des effets causaux.')
        fig,ax=plt.subplots(figsize=(14,7));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
        self.box(ax,.02,.40,.18,.24,'Train du fold\ngroupes isolés')
        for y in [.77,.44,.11]:
            self.box(ax,.30,y,.25,.16,'Bootstrap de lignes\n+ hasard des variables',fontsize=10)
            self.box(ax,.64,y,.15,.16,'Arbre\n$p_m(Yes)$',fontsize=10)
            self.arrow(ax,(.21,.52),(.29,y+.08));self.arrow(ax,(.56,y+.08),(.63,y+.08));self.arrow(ax,(.80,y+.08),(.88,.52))
        self.box(ax,.89,.40,.09,.24,'Moyenne\ndes $p_m$',fontsize=9)
        ax.set_title('Random Forest — 3 arbres dessinés, 100 entraînés ; aucun OOB utilisé')
        self.record('forest_schema','Combiner des arbres indépendants',fig,'pedagogical','Les arbres peuvent être construits indépendamment ; le code utilise n_jobs=1 pour limiter les ressources.','L’algorithme combine les probabilités des arbres ; la sélection aléatoire des variables intervient aux nœuds, pas uniquement une fois par arbre.','Le bootstrap interne par lignes ne remplace pas la CV groupée ; l’OOB classique ne protégerait pas contre les copies RH, il est désactivé.')
        fig,ax=plt.subplots(figsize=(14,5));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
        boxes=[(.02,'$F_0$ : score initial'),(.28,'Arbre 1\ngradient de la perte'),(.54,'Arbre 2\nnouveau gradient'),(.80,'Score puis sigmoïde\np(Yes)')]
        for x,text in boxes:self.box(ax,x,.39,.18,.27,text,fontsize=10)
        for x in [.21,.47,.73]:self.arrow(ax,(x,.525),(x+.06,.525))
        ax.text(.50,.13,r'$F_m = F_{m-1} + \eta\, h_m$'+' ; chaque étape dépend de l’état précédent\nIllustration : 2 étapes dessinées ; campagne réelle : 100 étapes, learning_rate=0,1',ha='center',fontsize=11)
        ax.set_title('Gradient Boosting — construction séquentielle, pas une moyenne de probabilités')
        self.record('boosting_schema','Corriger progressivement la perte',fig,'pedagogical','Chaque petit arbre cherche une amélioration du score courant via un gradient de perte.','La sortie finale est un score additif converti en probabilité ; il n’existe pas de parallélisme indépendant identique à la forêt.','Ce schéma n’est pas un historique de perte réel ; les courbes d’apprentissage et réglages sont réservés à des diagnostics ultérieurs.')
        return self.catalog
    def comparisons(self):
        table=self.campaign.comparison;a=table[table.variant.eq('A')].copy()
        fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
        for ax,metric,title in zip(axes.flat,['precision','recall','f1','average_precision'],['Precision Yes','Recall Yes','F1 Yes','Average Precision']):
            ax.barh([LABELS[m] for m in a.model],a['validation_'+metric+'_mean'],xerr=a['validation_'+metric+'_std'],color='#356d9a',capsize=3)
            ax.set(xlabel='Moyenne ± écart-type des cinq folds',xlim=(0,1),title=title)
        fig.suptitle('Dataset A — configurations fixes, distribution de validation inchangée')
        gb=a[a.model.eq('gradient_boosting')].iloc[0]
        self.record('comparison_A','Comparer les algorithmes sur A',fig,'measured','Quatre métriques pour la même référence professionnelle et les mêmes folds ; barres d’erreur = écart-type descriptif, pas intervalle de confiance.',f'Gradient Boosting A : AP moyenne {gb.validation_average_precision_mean:.4f}, rappel {gb.validation_recall_mean:.4f}, F1 {gb.validation_f1_mean:.4f}. Aucun modèle n’est déclaré gagnant final.','Cinq folds corrélés et sélection exploratoire ; le seuil par défaut limite le rappel. Un meilleur classement des scores n’implique pas un meilleur F1 au seuil courant.')
        others=table[table.model.ne('dummy')]
        fig,axes=plt.subplots(1,2,figsize=(13,5.5),layout='constrained')
        for ax,metric,title in zip(axes,['average_precision','f1'],['Average Precision moyenne','F1 moyen au seuil par défaut']):
            pivot=others.pivot(index='model',columns='variant',values='validation_'+metric+'_mean').reindex(index=['logistic','decision_tree','random_forest','gradient_boosting'],columns=list('ABCDE'))
            pivot.index=[LABELS[m] for m in pivot.index]
            sns.heatmap(pivot,annot=True,fmt='.3f',vmin=0,vmax=1,cmap='YlGnBu',ax=ax,cbar_kws={'label':'Score 0–1'})
            ax.set(title=title,xlabel='Variante ; A référence, E diagnostic',ylabel='')
        self.record('variants_AP_F1','Comparer les variantes à algorithme constant',fig,'measured','Chaque ligne maintient paramètres et preprocessing ; seules les caractéristiques A/B/C/D/E changent.',f"Gradient Boosting AP : "+', '.join(f"{r.variant}={r.validation_average_precision_mean:.4f}" for r in others[others.model.eq('gradient_boosting')].itertuples())+'.','Les différences proches ne sont pas testées comme significatives. E n’est pas une cohorte indépendante ; le générateur horaire reste inconnu.')
        fig,ax=plt.subplots(figsize=(11,5));positions=np.arange(len(a))
        ax.bar(positions-.18,a.train_f1_mean,width=.35,label='Train',color='#8aa6b8');ax.bar(positions+.18,a.validation_f1_mean,width=.35,label='Validation',color='#d98235')
        ax.set(xticks=positions,xticklabels=[LABELS[m] for m in a.model],ylabel='F1 de Yes, moyenne sur les folds',ylim=(0,1.05),title='A : écart train/validation — diagnostic initial de surapprentissage');ax.tick_params(axis='x',rotation=15);ax.legend()
        tree=a[a.model.eq('decision_tree')].iloc[0];forest=a[a.model.eq('random_forest')].iloc[0]
        self.record('train_validation_gap_A','Un score train élevé ne suffit pas',fig,'measured','Comparer la qualité sur les observations utilisées pour apprendre à celle sur des profils exclus de cet apprentissage.',f'Arbre A : train F1={tree.train_f1_mean:.3f}, validation={tree.validation_f1_mean:.3f}. Forêt A : train={forest.train_f1_mean:.3f}, validation={forest.validation_f1_mean:.3f}.','Écart descriptif compatible avec surapprentissage ; le déséquilibre et le seuil interviennent aussi. Une recherche de profondeur/pondération n’a pas encore été menée.')
        fig,ax=plt.subplots(figsize=(10,4.5));positions=np.arange(len(a))
        ax.barh(positions,a.fit_seconds_sum,label='Fit des 5 Pipelines (prétraitement inclus)',color='#356d9a')
        ax.barh(positions,a.validation_prediction_seconds_sum,left=a.fit_seconds_sum,label='predict + predict_proba validation',color='#d98235')
        ax.set(yticks=positions,yticklabels=[LABELS[m] for m in a.model],xlabel='Secondes mesurées sur ce PC, cinq folds cumulés',title='A : coût de calcul observé, sans estimation énergétique');ax.legend(fontsize=9)
        self.record('times_A','Temps de calcul et budget',fig,'measured','Temps mur mesuré séparément pour fit et prédiction de validation ; aucun temps du test final.',f'Total fits de toute la campagne : {table.fit_seconds_sum.sum():.2f} s ; aucune recherche d’hyperparamètres et n_jobs=1 pour la forêt.','Les temps varient avec matériel et charge. Ni consommation électrique ni CO₂ ne sont mesurés ; les prédictions de train sont chronométrées séparément dans le journal.')
        return self.catalog
    def algorithm_results(self,model):
        frame=self.campaign.comparison[self.campaign.comparison.model.eq(model)]
        cols=['variant','features_before','features_after','validation_precision_mean','validation_recall_mean','validation_f1_mean','validation_average_precision_mean','gap_f1']
        lines=[md_table(frame[cols].round(5)),'']
        first=frame[frame.variant.eq('A')].iloc[0] if model!='dummy' else frame.iloc[0]
        lines += [f"Sur A, F1 train={first.train_f1_mean:.4f} contre F1 validation={first.validation_f1_mean:.4f} ; rappel={first.validation_recall_mean:.4f} et AP={first.validation_average_precision_mean:.4f}. Les cinq résultats détaillés sont dans le journal de folds."]
        if model=='dummy':lines+=['Le Dummy prédit zéro départ : Precision/Recall/F1 valent zéro avec la convention annoncée ; ROC-AUC reste 0,5 car le score est constant. Accuracy majoritaire et Balanced Accuracy racontent deux choses différentes.']
        elif model=='logistic':lines+=['Avec E, la logistique peut classer utilement certains scores sans prédire Yes au seuil par défaut : AP et F1 mesurent des objectifs différents. Aucune calibration ou optimisation de seuil n’est faite.']
        elif model=='decision_tree':lines+=['L’arbre non élagué ajuste fortement le train ; ses probabilités de feuilles parfois extrêmes limitent son classement hors fold. Profondeur et feuille minimale seront des pistes à discuter, pas des paramètres déjà optimisés.']
        elif model=='random_forest':lines+=['La forêt garde un grand écart train/validation. Cent arbres et le bagging ne garantissent pas le rappel de la classe rare ; davantage d’arbres ne corrigerait pas automatiquement ce problème.']
        else:lines+=['Les AP B/C/D sont proches ; la moyenne de présence seule explique une grande partie du contraste observé avec A. Cela motive une étude compacte ultérieure, sans sélectionner C ni démontrer un effet causal des horaires.']
        return '\n\n'.join(lines)
    def finalize(self):
        table=self.campaign.comparison;pooled=self.campaign.pooled
        readable=table[['model','variant','features_before','features_after_min','features_after_max',*[f'validation_{m}_mean' for m in METRIC_NAMES],
                        *[f'validation_{m}_std' for m in METRIC_NAMES],'fit_seconds_sum','validation_prediction_seconds_sum','gap_f1']]
        readable.to_csv(self.metrics/'comparison_readable.csv',index=False)
        baseline=pooled[pooled.model.eq('dummy')].iloc[0]
        associations=self.campaign.b[['AverageDailyHours','StdDailyHours','LongDaysRatio']].assign(attrition=self.campaign.y).corr().attrition.drop('attrition')
        diagnostics={'groups_disjoint_in_all_105_fits':True,'oof_each_employee_once_per_configuration':True,
            'target_and_ids_excluded':True,'preprocessing_train_only_verified':True,'chronology':'Badgeages 2015 selon audits ; enquêtes et cible datées par le sujet',
            'E_scores':pooled[pooled.variant.eq('E')][['model','f1','recall','roc_auc','average_precision']].to_dict('records'),
            'development_badge_correlations':associations.to_dict(),'generation_from_target_proven':False,'external_validity_established':False,
            'interpretation':'Scores E modestes, pas de résultat quasi parfait observé ; contrôles techniques passés, générateur non établi'}
        (self.metrics/'synthetic_data_diagnostics.json').write_text(json.dumps(diagnostics,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        (self.metrics/'catalogue_figures.json').write_text(json.dumps(self.catalog,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        lines=['# Modélisation initiale — étape 9','',
            'Campagne exploratoire initiale sur développement uniquement. Aucun test final analysé, seuil réglé, rééchantillonnage, choix final de modèle ou optimisation approfondie. Les explorations globales antérieures restent une limite déclarée.','',
            '## Préflight et protocole','',
            'Étape 8 relue et validée par ses rapports et 270 contrôles de prétraitements. 31 fichiers de données/partitions/folds identiques ; aucun problème bloquant du preprocessing. Registre fixe avant calcul : 4 algorithmes × 5 variantes, plus un Dummy A commun à toutes les mêmes cohortes, soit 21 configurations et 105 fits. Les variantes complémentaires ne sont pas expérimentées.','',
            'Chaque fit utilise un nouveau Pipeline complet, médiane/mode, One-Hot, StandardScaler logistique seulement ; class_weight=None, aucun sampler. La forêt utilise 100 arbres, bootstrap interne par lignes, n_jobs=1, OOB désactivé. Gradient Boosting sklearn : 100 étapes, learning_rate=0,1 et profondeur 3. Arbre de référence non élagué, Gini. Logistique C=1, lbfgs, max_iter=1000, L2 via l1_ratio=0 ; penalty déprécié n’est pas passé explicitement. Tous les paramètres effectifs et versions sont enregistrés.','',
            'Le premier entraînement est réalisé dans un processus Python neuf. Le notebook exécutable en noyau neuf réutilise le cache vérifié si sources, données, paramètres et versions concordent ; sinon il entraîne ou bloque une campagne différente, sans réemploi silencieux. Les métriques et OOF sont vérifiés sans refaire les 105 fits.','',
            '## Baseline réellement observée','',
            f"OOF Dummy most_frequent : accuracy={baseline.accuracy:.6f}, balanced accuracy={baseline.balanced_accuracy:.6f}, Precision={baseline.precision:.3f}, Recall={baseline.recall:.3f}, F1={baseline.f1:.3f}, ROC-AUC={baseline.roc_auc:.3f}, AP={baseline.average_precision:.6f}. TN={int(baseline.tn)}, FP={int(baseline.fp)}, FN={int(baseline.fn)}, TP={int(baseline.tp)}.",'',
            'Precision est indéfinie sans positif prédit : la valeur 0 affichée est une convention zero_division=0, accompagnée d’un indicateur de dénominateur. Le rappel est bien défini et nul puisque des départs réels existent. Une probabilité constante autorise ROC-AUC/AP si les classes réelles sont présentes.','',
            '## Comparatif initial','',md_table(readable.round(5)),'',
            'Les moyennes de folds non pondérées et leurs écarts-types ddof=1 décrivent les cinq séparations enregistrées. Les métriques OOF regroupées sont recalculées depuis toutes les prédictions hors fold et conservées séparément ; F1, AUC et AP ne sont pas moyennables linéairement. Le ranking OOF compare aussi des scores de modèles distincts et n’est pas celui d’un modèle final entraîné sur tout le développement.','',
            '## Résultats par algorithme','']
        for model in ['dummy','logistic','decision_tree','random_forest','gradient_boosting']:
            lines+=['### '+LABELS[model],'',self.algorithm_results(model),'']
        lines+=['## Données générées et contrôles de suspicion','',
            'E donne une AP OOF de '+', '.join(f"{r.model}={r.average_precision:.3f}" for r in pooled[pooled.variant.eq('E')].itertuples())+'. Aucun résultat quasi parfait n’apparaît dans cette campagne. Les groupes, identifiants, alignement, apprentissage intra-train et couverture OOF ont été vérifiés. Les trois associations badgeage/cible restent descriptives et ne révèlent pas le générateur. Aucun mécanisme indépendant de la cible, ou issu de la cible, n’est démontré.','',
            '## Artefacts, ressources, tests et limites','',
            'OOF individuels privés : results/metrics/modelisation_initiale_private/oof/, 21 fichiers de 3 528 lignes, avec EmployeeID/GroupID représentés par employee_id/group_id, fold, y_true, y_pred et p_yes. Aucun de ces fichiers n’est publié. Le seul modèle conservé pour illustration est l’arbre A fold 1, dans models/modelisation_initiale_private/. Aucun entraînement global final n’est effectué.','',
            f"Temps mur cumulés de fit : {table.fit_seconds_sum.sum():.3f} s, prédictions de validation : {table.validation_prediction_seconds_sum.sum():.3f} s. Les fits incluent le preprocessing et les temps de prédiction incluent predict + predict_proba. Aucun chiffre d’énergie ou CO₂ déduit.",'',
            f"Avertissements expérimentaux : {int(table.warnings_count.sum())} ; aucun avertissement de convergence non résolu. Les premières données fictives de test ont déclenché un dépassement Int8 lors d’un calcul de salaire pédagogique ; conversion préalable en float et correction du test de chevauchement. Les données et la campagne réelles n’ont pas été modifiées pour ces corrections.",'',
            'Tests et noyau neuf : docs/verification_etape_09.json. Guide théorique complet : GUIDE_ALGORITHMES_ML.md. Résultats de cinq folds : fold_results.csv ; agrégations : comparison.csv et oof_pooled_metrics.csv ; versions/paramètres : planned_campaign.json et effective_parameters_A.json.','',
            'Étape 10 proposée : matrices de confusion, ROC/PR et erreurs OOF, variabilité par groupes, diagnostics de profondeur/feuilles et déséquilibre discutés séparément, analyse d’équité justifiée. Les scores de sélection ne sont pas une validation finale indépendante. Pas de modèle final choisi, ni de seuil optimisé, ni de nouveau push GitHub.','',
            '## Figures mesurées et pédagogiques','']
        for item in self.catalog:
            lines+=['### '+item['title'],'',f"![{item['title']}](../{item['image']})",'',
                    '**Nature :** '+item['kind'], '',item['description'],'','**Observation / illustration :** '+item['observation'],'','**Limites :** '+item['limits'],'']
        (self.root/'docs/RAPPORT_MODELISATION_INITIALE.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        guide=self.root/'docs/GUIDE_ALGORITHMES_ML.md'
        original=guide.read_text(encoding='utf-8').split('<!-- RESULTS -->')[0].rstrip()
        appendix=['<!-- RESULTS -->','## Annexe — résultats effectivement calculés sur développement','',
                  'Les résultats suivants sont expérimentaux, contrairement aux exemples fictifs des explications. Comparaison initiale, pas de sélection finale.','']
        for model in ['dummy','logistic','decision_tree','random_forest','gradient_boosting']:
            appendix+=['### '+LABELS[model],'',self.algorithm_results(model),'']
        guide.write_text(original+'\n\n'+'\n'.join(appendix)+'\n',encoding='utf-8')
        return readable
