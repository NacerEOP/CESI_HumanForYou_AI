"""EDA sur développement seulement, commentaires calculés et inférence par groupes."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency

from merge_datasets import load_development
from audit_data import md_table

ROOT=Path(__file__).resolve().parents[1]
ORDINALS=["education","job_level","stock_option_level","job_involvement","performance_rating",
          "environment_satisfaction","job_satisfaction","work_life_balance"]
QUANT_BIV=["age","total_working_years","monthly_income","years_at_company","years_with_current_manager","AverageDailyHours","StdDailyHours"]
CAT_BIV=["job_role","job_satisfaction","environment_satisfaction","work_life_balance","business_travel",
         "training_times_last_year","job_involvement"]
LABELS={"age":"Âge","monthly_income":"Salaire mensuel","years_at_company":"Ancienneté",
        "total_working_years":"Expérience professionnelle","years_with_current_manager":"Années avec le manager",
        "job_role":"Métier","job_level":"Niveau hiérarchique","job_satisfaction":"Satisfaction au travail",
        "environment_satisfaction":"Satisfaction de l'environnement","work_life_balance":"Équilibre vie pro/privée",
        "business_travel":"Déplacements professionnels","training_times_last_year":"Formation en 2015",
        "job_involvement":"Implication évaluée","performance_rating":"Performance évaluée",
        "AverageDailyHours":"Présence quotidienne moyenne","StdDailyHours":"Dispersion des durées",
        "MedianDailyHours":"Présence quotidienne médiane","MinDailyHours":"Présence minimale","MaxDailyHours":"Présence maximale",
        "LongDaysCount":"Nombre de journées >9 h","LongDaysRatio":"Proportion de journées >9 h",
        "ValidDaysCount":"Nombre de journées valides","AverageArrivalTime":"Heure moyenne d'arrivée",
        "AverageDepartureTime":"Heure moyenne de départ","years_since_last_promotion":"Années depuis évolution (sens à confirmer)",
        "distance_from_home":"Distance domicile/entreprise","num_companies_worked":"Entreprises précédentes",
        "percent_salary_hike":"Augmentation salariale","department":"Département","education_field":"Domaine d'étude",
        "gender":"Sexe/genre déclaré","marital_status":"Statut matrimonial","education":"Niveau d'études",
        "stock_option_level":"Niveau d'actions","attrition":"Départ en 2016"}
UNITS={"monthly_income":"INR/mois selon CESI","age":"années","distance_from_home":"km selon CESI",
       "percent_salary_hike":"%","num_companies_worked":"entreprises","training_times_last_year":"jours selon CESI (unité à confirmer)",
       "LongDaysRatio":"proportion 0–1","AverageArrivalTime":"heures depuis minuit","AverageDepartureTime":"heures depuis minuit"}
COLORS={"Reste (0)":"#356d9a","Départ (1)":"#d98235"}


def unit(column):
    if column in UNITS:return UNITS[column]
    if "Hours" in column or column=="standard_hours":return "heures de présence" if column!="standard_hours" else "heures contractuelles/jour"
    if column.endswith("Count"):return "journées"
    if "years" in column:return "années"
    return "valeur / code (voir dictionnaire)"


def quantitative_stats(series):
    values=pd.to_numeric(series,errors="raise").dropna().astype(float)
    if values.empty:return {"n":0,"manquants":len(series)}
    q1,q2,q3=values.quantile([.25,.5,.75])
    modes=values.mode()
    frequency=values.value_counts().max()
    return {"n":len(values),"manquants":int(series.isna().sum()),"moyenne":values.mean(),"mediane":values.median(),
            "mode_apercu":json.dumps(modes.head(8).tolist()),"nombre_modes":len(modes),"frequence_modale":int(frequency),
            "variance_ddof1":values.var(ddof=1),"ecart_type_ddof1":values.std(ddof=1),"minimum":values.min(),"maximum":values.max(),
            "Q1":q1,"Q2":q2,"Q3":q3,"IQR":q3-q1,"asymetrie_Fisher_ajustee":values.skew(),
            "atypiques_IQR":int(((values<q1-1.5*(q3-q1))|(values>q3+1.5*(q3-q1))).sum()),
            "nombre_au_maximum":int(values.eq(values.max()).sum()),"proportion_au_maximum":float(values.eq(values.max()).mean())}


def categories(series):
    return series.astype("string").fillna("<Manquant>")


def departure_rates(values,y,groups):
    frame=pd.DataFrame({"categorie":categories(values),"depart":y.to_numpy(),"groupe":groups.to_numpy()})
    table=frame.groupby("categorie",sort=True).agg(effectif=("depart","size"),departs=("depart","sum"),groupes_distincts=("groupe","nunique")).reset_index()
    table["restants"]=table.effectif-table.departs
    table["taux_depart_pct"]=100.0*table.departs.astype(float)/table.effectif
    table["petit_effectif_descriptif"]=table.effectif.lt(30)|table.groupes_distincts.lt(10)
    return table


def holm_adjust(pvalues):
    p=np.asarray(pvalues,dtype=float)
    if len(p)==0:return p
    order=np.argsort(p)
    adjusted=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]))
    result=np.empty_like(adjusted)
    result[order]=adjusted
    return result


def rate_heatmap_arrays(table,index="satisfaction",columns="evolution"):
    """Matrices de tracé : flotteurs ordinaires, cellules absentes toujours NA."""
    rates=table.pivot(index=index,columns=columns,values="taux_depart_pct").astype(float)
    annotations=rates.copy().astype(object)
    for row in table.to_dict("records"):
        annotations.loc[row[index],row[columns]]=f"{row['taux_depart_pct']:.1f}%\nn={row['effectif']}, g={row['groupes_distincts']}"+(" *" if row["petit_effectif_descriptif"] else "")
    return rates,annotations


def grouped_categorical_test(values,y,groups):
    """Un groupe complet/cohérent = une observation ; aucune copie n'impute une autre."""
    frame=pd.DataFrame({"value":values.to_numpy(),"y":y.to_numpy(),"group":groups.to_numpy()})
    target_counts=frame.groupby("group").y.nunique(dropna=False)
    if not target_counts.eq(1).all():raise ValueError("Cibles contradictoires dans les groupes")
    checks=frame.groupby("group").value.agg(size="size",count="count",distinct=lambda s:s.nunique(dropna=False))
    eligible=checks.index[(checks["size"]==checks["count"])&checks.distinct.eq(1)]
    reduced=frame.loc[frame.group.isin(eligible)].groupby("group",sort=True).agg(value=("value","first"),y=("y","first"))
    result={"groupes_utilises":len(reduced),"groupes_exclus_manquants_ou_divergents":len(checks)-len(reduced),
            "chi2":np.nan,"ddl":np.nan,"attendu_min":np.nan,"p_brut":np.nan,"V_Cramer":np.nan,"test_realise":False}
    table=pd.crosstab(reduced.value.astype("string"),reduced.y).reindex(columns=[0,1],fill_value=0)
    if len(table)<2 or table.sum().eq(0).any():
        result["raison"]="Constante ou classe absente : test non défini"
        return result,table
    observed=table.to_numpy(dtype=float)
    expected=np.outer(observed.sum(axis=1),observed.sum(axis=0))/observed.sum()
    result["attendu_min"]=float(expected.min())
    if expected.min()<5:
        result["raison"]="Effectif attendu <5 : chi-deux asymptotique et V non rapportés"
        return result,table
    statistic,pvalue,df,_=chi2_contingency(observed,correction=False)
    result.update({"chi2":float(statistic),"ddl":int(df),"p_brut":float(pvalue),
                   "V_Cramer":float(np.sqrt(statistic/(observed.sum()*min(observed.shape[0]-1,observed.shape[1]-1)))),
                   "test_realise":True,"raison":"Attendus >=5 ; indépendance entre groupes supposée, non démontrée ; exploratoire"})
    return result,table


class DevelopmentEDA:
    def __init__(self,root=ROOT):
        self.root=root
        self.metrics=root/"results/metrics/eda"
        self.figures=root/"results/figures/eda"
        self.metrics.mkdir(parents=True,exist_ok=True)
        self.figures.mkdir(parents=True,exist_ok=True)
        self.a,self.x,self.y,self.controls=load_development(root)
        self.data=self.x.assign(attrition=self.y,attrition_label=self.y.map({0:"Reste (0)",1:"Départ (1)"}))
        self.group=self.controls.group_id
        self.constants=[c for c in self.x if self.x[c].nunique(dropna=False)==1]
        self.categorical=[c for c in self.x if str(self.x[c].dtype)=="string" or c in ORDINALS or c=="employee_count"]
        self.quantitative=[c for c in self.x if c not in self.categorical]
        self.catalog=[]
        self.outputs={}
        self.summary={"created_at_utc":datetime.now(timezone.utc).isoformat(),"scope":"development_only",
                      "employees":len(self.x),"groups":self.group.nunique(),"features":len(self.x.columns),
                      "test_data_read_for_analysis":False,"statistical_imputation":False,"model_trained":False,
                      "workshop_reference":"Support WS_Exploratory_Data_Analysis_Etudiant.ipynb non fourni ; notions demandées reprises dans le notebook créé"}
        sns.set_theme(style="whitegrid",font_scale=.95)

    def save(self,name,frame):
        frame.to_csv(self.metrics/(name+".csv"),index=False,encoding="utf-8-sig",na_rep="NA")
        self.outputs[name]=frame
        return frame

    def record(self,slug,phase,title,figure,represents,observed,hypothesis,limits,utility):
        figure.savefig(self.figures/(slug+".png"),dpi=135,bbox_inches="tight",facecolor="white")
        plt.close(figure)
        self.catalog.append({"id":slug,"phase":phase,"titre":title,"image":"results/figures/eda/"+slug+".png",
                             "represente":represents,"observation":observed,"hypothese":hypothesis,"limites":limits,"utilite":utility})

    def subtitle(self,n):
        return f"Développement uniquement ; n={n} salariés / {self.group.nunique()} groupes disponibles"

    def descriptives_and_univariate(self):
        stats,modes,frequencies=[],[],[]
        for c in self.quantitative:
            row={"variable":c,"unite":unit(c),**quantitative_stats(self.x[c])}
            stats.append(row)
            values=self.x[c].dropna().astype(float)
            for value in values.mode():modes.append({"variable":c,"mode":value,"frequence":int(values.eq(value).sum())})
        self.stats=self.save("statistiques_quantitatives",pd.DataFrame(stats))
        self.save("modes_quantitatifs_complets",pd.DataFrame(modes))
        for c in self.categorical+ ["training_times_last_year"]:
            for value,count in categories(self.x[c]).value_counts(dropna=False).items():
                frequencies.append({"variable":c,"modalite":value,"effectif":int(count),"proportion":count/len(self.x),
                                    "pourcentage":100*count/len(self.x)})
        self.freq=self.save("frequences_categories",pd.DataFrame(frequencies))
        self.save("couverture_variables",pd.DataFrame([{"variable":c,"type":str(self.x[c].dtype),"renseignes":self.x[c].count(),
                                                       "manquants":int(self.x[c].isna().sum()),"uniques":self.x[c].nunique(),
                                                       "type_statistique_eda":"catégorielle/ordinale" if c in self.categorical else "quantitative",
                                                       "constante":c in self.constants} for c in self.x]))
        self.save("constantes_developpement",pd.DataFrame([{"variable":c,"valeur":str(self.x[c].iloc[0]),"effectif":len(self.x)} for c in self.constants]))
        for c in self.x:
            if c in self.constants:continue  # Tableau exhaustif ; pas un graphique vide/redondant.
            title=LABELS.get(c,c)
            if c in self.quantitative:
                row=self.stats.set_index("variable").loc[c]
                values=self.x[c].dropna().astype(float)
                fig,axes=plt.subplots(1,2,figsize=(11,3.7))
                bins=min(30,max(5,int(values.nunique())))
                sns.histplot(x=values,bins=bins,ax=axes[0],color="#356d9a")
                sns.boxplot(x=values,ax=axes[1],color="#91b7cf")
                for ax in axes:ax.set_xlabel(unit(c))
                axes[0].set_ylabel("Salariés")
                axes[1].set_title("Boxplot, moustaches 1,5 × IQR")
                fig.suptitle(title+"\n"+self.subtitle(len(values)),fontsize=12)
                fig.tight_layout()
                shape="queue à droite" if row.asymetrie_Fisher_ajustee>.5 else "queue à gauche" if row.asymetrie_Fisher_ajustee<-.5 else "asymétrie modérée selon le coefficient"
                observation=(f"Moyenne {row.moyenne:.4g}, médiane {row.mediane:.4g}, Q1–Q3 {row.Q1:.4g}–{row.Q3:.4g} {unit(c)} ; "
                             f"{int(row.atypiques_IQR)} signaux IQR. Coefficient d'asymétrie {row.asymetrie_Fisher_ajustee:.3f} ({shape}). "
                             f"Maximum {row.maximum:.4g}, observé {int(row.nombre_au_maximum)} fois ({100*row.proportion_au_maximum:.2f} %).")
                self.record("uni_"+c,"univariee",title,fig,"Histogramme et boxplot de la même variable quantitative, hors NA.",observation,
                            "Des sous-populations de postes ou de carrière peuvent contribuer à la forme ; une accumulation au maximum peut être une borne naturelle ou une collecte plafonnée, à vérifier.",
                            "Atypiques ≠ erreurs ; aucune suppression. Un maximum observé ne prouve pas un plafonnement. Les seuils ±0,5 de skewness sont une aide de lecture, pas un test. Profils répétés et données générées.",
                            "Décrire les échelles et envisager des méthodes robustes ou transformations à valider dans les plis, sans en ajuster ici.")
            else:
                display_values=categories(self.x[c])
                order=display_values.value_counts().index.tolist()
                if c in ORDINALS or c=="business_travel":
                    if c=="business_travel":order=[v for v in ["Non-Travel","Travel_Rarely","Travel_Frequently","<Manquant>"] if v in order]
                    else:order=sorted([v for v in order if v!="<Manquant>"],key=float)+(["<Manquant>"] if "<Manquant>" in order else [])
                fig,ax=plt.subplots(figsize=(10,max(3.4,len(order)*.47)))
                sns.countplot(y=display_values,order=order,ax=ax,color="#668fac")
                ax.set_xlabel("Effectif de salariés")
                ax.set_ylabel(title)
                for bar,value in zip(ax.patches,order):
                    count=int(display_values.eq(value).sum())
                    ax.text(bar.get_width()+len(self.x)*.008,bar.get_y()+bar.get_height()/2,f"{count} ({100*count/len(self.x):.1f} %)",va="center",fontsize=9)
                ax.set_xlim(0,display_values.value_counts().max()*1.23)
                ax.set_title(title+"\n"+self.subtitle(len(self.x)),fontsize=12)
                dominant=display_values.value_counts()
                observed=f"Modalité la plus fréquente : {dominant.index[0]} ({int(dominant.iloc[0])} salariés, {100*dominant.iloc[0]/len(self.x):.2f} %). {int(self.x[c].isna().sum())} NA, affichés séparément ; {self.x[c].nunique()} modalités renseignées."
                if c=="performance_rating":observed+=" Seules les notes 3 et 4 sont observées, malgré le domaine annoncé 1–4."
                self.record("uni_"+c,"univariee",title,fig,"Countplot et fréquence relative sur tous les salariés de développement, NA inclus comme étiquette d'affichage.",observed,
                            "Une concentration peut refléter l'organisation ou le mécanisme de génération/évaluation ; elle ne démontre pas une cause de départ ni un effet plafond.",
                            "Codes ordinaux sans distances métriques certifiées. L'étiquette <Manquant> ne remplit pas les données. Petites modalités et profils répétés limitent les inférences.",
                            "Repérer modalités rares, codages et besoins d'explication ; le futur encodage sera appris dans les plis de développement.")
        return self.stats

    def target_analysis(self):
        rows=[]
        for label in (0,1):
            mask=self.y.eq(label)
            rows.append({"attrition":label,"libelle":"Restants" if label==0 else "Partants","salaries":int(mask.sum()),
                         "groupes":self.group[mask].nunique(),"proportion":float(mask.mean()),"pourcentage":float(100*mask.mean())})
        table=self.save("cible_developpement",pd.DataFrame(rows))
        fig,ax=plt.subplots(figsize=(7,4))
        ax.bar(table.libelle,table.salaries,color=list(COLORS.values()))
        for i,row in table.iterrows():ax.text(i,row.salaries+len(self.x)*.015,f"{row.salaries} ({row.pourcentage:.2f} %)",ha="center")
        ax.set_ylim(0,table.salaries.max()*1.15)
        ax.set(title="Attrition — développement seulement",ylabel="Salariés",xlabel="Cible 2016 selon CESI")
        rate=float(self.y.mean()*100)
        self.record("cible_developpement","cible","Déséquilibre de la cible",fig,"Répartition de la cible binaire dans le seul développement.",
                    f"{int(table.salaries.iloc[0])} restants et {int(table.salaries.iloc[1])} partants : {rate:.4f} % de départs, soit {rate-15:.4f} point(s) au-dessus des ~15 % du contexte.",
                    "Le contexte est une estimation d'entreprise et le développement un sous-ensemble de données générées ; l'écart peut venir de ce cadre et du tirage par groupes.",
                    "Ce n'est ni le taux du test ni un taux réel certifié de l'entreprise. Ne pas tester une égalité à 15 % comme si le contexte était une population de référence exacte.",
                    "Préparer des métriques précision/rappel/PR adaptées ; la classe majoritaire seule ne résout pas l'identification des départs.")
        self.summary["target_development"]=rows
        return table

    def bivariate(self):
        numeric_rows=[]
        categorical_rows=[]
        for c in QUANT_BIV:
            data=self.data[[c,"attrition","attrition_label"]].dropna().copy()
            data[c]=data[c].astype(float)
            group_stats=data.groupby("attrition")[c].agg(["size","mean","median","std","min","max"])
            for label,row in group_stats.iterrows():numeric_rows.append({"variable":c,"attrition":int(label),**row.to_dict()})
            fig,axes=plt.subplots(1,2,figsize=(12,4))
            sns.boxplot(data=data,x="attrition_label",y=c,hue="attrition_label",legend=False,order=list(COLORS),palette=COLORS,ax=axes[0])
            sns.histplot(data=data,x=c,hue="attrition_label",hue_order=list(COLORS),palette=COLORS,stat="density",common_norm=False,element="step",fill=False,bins=25,ax=axes[1])
            axes[0].set(xlabel="Cible",ylabel=unit(c))
            axes[1].set(xlabel=unit(c),ylabel="Densité normalisée dans chaque classe")
            fig.suptitle(LABELS[c]+" et Attrition\n"+self.subtitle(len(data)),fontsize=12)
            fig.tight_layout()
            delta=group_stats.loc[1,"mean"]-group_stats.loc[0,"mean"]
            self.record("biv_"+c,"bivariee",LABELS[c]+" / Attrition",fig,"Boxplots et distributions normalisées séparément par classe ; les tailles de classe diffèrent.",
                        f"Moyennes restants/partants : {group_stats.loc[0,'mean']:.5g} / {group_stats.loc[1,'mean']:.5g} {unit(c)} ; écart partants−restants {delta:.5g}. Médianes {group_stats.loc[0,'median']:.5g} / {group_stats.loc[1,'median']:.5g}. n={int(group_stats.loc[0,'size'])}/{int(group_stats.loc[1,'size'])} renseignés.",
                        "Une différence peut dépendre du poste, de l'ancienneté, de l'âge ou d'autres conditions ; un chevauchement important reste compatible avec une association utile ou non linéaire.",
                        "Comparaison descriptive, sans test t naïf sur les copies. Pas d'effet causal ni d'importance pratique fixée sans contexte métier. NA exclus uniquement de ce graphique.",
                        "Formuler des hypothèses à vérifier par analyses conditionnelles et validation croisée groupée, sans supprimer une variable sur un seul graphique.")
        for c in CAT_BIV:
            rates=departure_rates(self.x[c],self.y,self.group)
            categorical_rows.extend({"variable":c,**r} for r in rates.to_dict("records"))
            fig,ax=plt.subplots(figsize=(11,max(3.5,len(rates)*.50)))
            y=np.arange(len(rates))
            ax.barh(y,rates.taux_depart_pct,color=["#9a9a9a" if v=="<Manquant>" else "#628eae" for v in rates.categorie])
            ax.set_yticks(y,rates.categorie)
            for i,row in rates.iterrows():ax.text(row.taux_depart_pct+.5,i,f"{row.taux_depart_pct:.1f}% ; n={row.effectif}, départs={row.departs}, g={row.groupes_distincts}"+(" *" if row.petit_effectif_descriptif else ""),va="center",fontsize=8.5)
            ax.set_xlim(0,min(150,max(65,rates.taux_depart_pct.max()+47)))
            ax.set(xlabel="Départs / effectif de la catégorie (%) ; * petit groupe descriptif",ylabel=LABELS.get(c,c),title=LABELS.get(c,c)+" / Attrition — développement")
            ax.invert_yaxis()
            eligible=rates[(rates.categorie!="<Manquant>")&~rates.petit_effectif_descriptif]
            if len(eligible):
                lo=eligible.loc[eligible.taux_depart_pct.idxmin()];hi=eligible.loc[eligible.taux_depart_pct.idxmax()]
                observed=f"Parmi les catégories renseignées n≥30 et g≥10 : {lo.categorie} = {lo.taux_depart_pct:.2f}% (n={lo.effectif}) ; {hi.categorie} = {hi.taux_depart_pct:.2f}% (n={hi.effectif}). Les comptes exacts figurent sur chaque barre et dans le tableau."
            else:observed="Effectifs insuffisants pour une comparaison stable selon la convention descriptive n≥30 et g≥10 ; consulter les comptes exacts."
            self.record("biv_"+c,"bivariee",LABELS.get(c,c)+" / Attrition",fig,"Taux de départ par catégorie : nombre de partants divisé par tous les salariés de cette catégorie, avec tailles et groupes distincts.",observed,
                        "Les écarts peuvent refléter conditions professionnelles, ancienneté ou évaluations ; ils motivent des analyses croisées, pas une action causale immédiate.",
                        "* = n<30 ou moins de 10 groupes, convention de prudence et non seuil de significativité. Pas d'intervalle naïf supposant les copies indépendantes ; NA affichés séparément. Les groupes peuvent apparaître dans plusieurs modalités si le manque diffère entre copies.",
                        "Prioriser des questions métier et examiner les associations au niveau des groupes ; les différences de taux ne sont pas des importances prédictives.")
        self.numeric_biv=self.save("comparaisons_quantitatives_attrition",pd.DataFrame(numeric_rows))
        self.rates=self.save("taux_depart_categories",pd.DataFrame(categorical_rows))
        return self.rates

    def associations(self):
        numeric=self.data[[c for c in self.quantitative if c not in self.constants]+["attrition"]].astype(float)
        pearson=numeric.corr(method="pearson",min_periods=30)
        self.save("pearson_complet",pearson.rename_axis("variable").reset_index())
        self.save("effectifs_paires_pearson",numeric.notna().astype(int).T.dot(numeric.notna().astype(int)).rename_axis("variable").reset_index())
        spearman_columns=[c for c in self.x if c not in self.constants and (c in self.quantitative or c in ORDINALS)]
        spearman_data=self.data[spearman_columns+["attrition"]].astype(float)
        spearman=spearman_data.corr(method="spearman",min_periods=30)
        self.save("spearman_complet",spearman.rename_axis("variable").reset_index())
        selected=["age","monthly_income","total_working_years","years_at_company","years_with_current_manager",
                  "AverageDailyHours","StdDailyHours","LongDaysRatio","ValidDaysCount","AverageArrivalTime","AverageDepartureTime","attrition"]
        selected_rank=["age","monthly_income","years_at_company","job_level","job_satisfaction","environment_satisfaction",
                       "work_life_balance","job_involvement","training_times_last_year","AverageDailyHours","StdDailyHours","attrition"]
        for name,matrix,selection in [("pearson",pearson,selected),("spearman",spearman,selected_rank)]:
            view=matrix.loc[selection,selection]
            fig,ax=plt.subplots(figsize=(13,11))
            sns.heatmap(view,vmin=-1,vmax=1,center=0,cmap="coolwarm",annot=True,fmt=".2f",annot_kws={"fontsize":7.5},ax=ax)
            ax.set_title(name.title()+" — développement ; coefficients descriptifs, NA par paires")
            fig.tight_layout()
            pairs=[(float(view.loc[a,b]),a,b) for i,a in enumerate(selection) for b in selection[i+1:] if pd.notna(view.loc[a,b])]
            strongest=sorted(pairs,key=lambda item:abs(item[0]),reverse=True)[:3]
            observed="Plus grandes valeurs absolues du panneau : "+" ; ".join(f"{a}/{b} = {value:.4f}" for value,a,b in strongest)+". Matrice complète et effectifs exportés."
            self.record("correlation_"+name,"associations",name.title(),fig,
                        "Matrice ciblée ; Pearson mesure une relation linéaire, Spearman une relation monotone par rangs. La cible 0/1 n'est pas une caractéristique prédictive.",observed,
                        "Certains résumés de présence ou d'ancienneté peuvent exprimer la même information ; une relation non linéaire ou conditionnelle peut échapper à un petit coefficient.",
                        "Pas de p-values naïves sur les clones ; NA exclus paire par paire. Deux décimales affichées, précision complète dans CSV. Corrélation ni causalité ni importance prédictive. Pas de variables nominales arbitrairement numérotées dans Pearson.",
                        "Préparer l'étude de redondance et les comparaisons de modèles, sans supprimer définitivement selon un seuil de corrélation.")
        pairs=[]
        predictors=pearson.drop(index="attrition",columns="attrition")
        for i,a in enumerate(predictors):
            for b in predictors.columns[i+1:]:
                coefficient=predictors.loc[a,b]
                if abs(coefficient)>=.8:pairs.append({"variable_a":a,"variable_b":b,"pearson":coefficient,"seuil_descriptif_abs":.8})
        self.save("redondances_pearson",pd.DataFrame(pairs,columns=["variable_a","variable_b","pearson","seuil_descriptif_abs"]))
        self.save("identites_badgeages",pd.DataFrame([
            {"identite":"AverageDailyHours = AverageDepartureTime - AverageArrivalTime","erreur_max_absolue":float((self.x.AverageDailyHours-(self.x.AverageDepartureTime-self.x.AverageArrivalTime)).abs().max())},
            {"identite":"LongDaysCount = LongDaysRatio * ValidDaysCount","erreur_max_absolue":float((self.x.LongDaysCount-self.x.LongDaysRatio*self.x.ValidDaysCount).abs().max())}]))
        # Tests d'association des catégories : un seul point par groupe,
        # uniquement si toutes ses copies ont la même valeur renseignée.
        tests=[]
        candidates=[c for c in self.categorical+["training_times_last_year"] if c not in self.constants]
        for c in candidates:
            result,contingency=grouped_categorical_test(self.x[c],self.y,self.group)
            tests.append({"variable":c,**result})
            self.save("contingence_groupes_"+c,contingency.rename_axis("categorie").reset_index())
        tests=pd.DataFrame(tests)
        tests["p_Holm"]=np.nan
        used=tests.test_realise
        tests.loc[used,"p_Holm"]=holm_adjust(tests.loc[used,"p_brut"])
        tests["seuil_exploratoire_alpha"]=.05
        tests["sous_alpha_apres_Holm"]=tests.p_Holm.lt(.05)&tests.test_realise
        self.tests=self.save("chi2_cramer_groupes",tests)
        self.summary["categorical_tests"]={"candidates":len(tests),"executed":int(used.sum()),
                                            "not_executed":int((~used).sum()),"under_005_after_Holm":int(tests.sous_alpha_apres_Holm.sum()),
                                            "unit":"groupe complet et cohérent, pas ligne salariée répétée"}
        # Nuage ciblé séparé + pairplot de trois variables, pas de grille de 38².
        data=self.data[["monthly_income","years_at_company","AverageDailyHours","attrition_label"]].dropna().copy()
        for c in ["monthly_income","years_at_company","AverageDailyHours"]:data[c]=data[c].astype(float)
        fig,ax=plt.subplots(figsize=(9,5))
        sns.scatterplot(data=data,x="years_at_company",y="monthly_income",hue="attrition_label",hue_order=list(COLORS),palette=COLORS,alpha=.30,s=18,ax=ax)
        ax.set(xlabel="Ancienneté (années)",ylabel="Salaire (INR/mois selon CESI)",title=self.subtitle(len(data)))
        r=float(pearson.loc["years_at_company","monthly_income"])
        self.record("scatter_salaire_anciennete","associations","Salaire et ancienneté",fig,"Chaque point est une observation de développement ; couleur selon Attrition.",
                    f"n={len(data)} points ; corrélation linéaire salaire/ancienneté r={r:.4f}. Des points peuvent se superposer lorsque les profils sont répétés.",
                    "Le poste, le niveau et d'autres composantes de rémunération peuvent modifier une relation globale.",
                    "La transparence des points ne supprime pas la dépendance des copies ; aucun lien salarial causal n'est établi.",
                    "Vérifier la forme et motiver une analyse stratifiée par niveau ou métier.")
        grid=sns.pairplot(data=data,vars=["monthly_income","years_at_company","AverageDailyHours"],hue="attrition_label",hue_order=list(COLORS),palette=COLORS,
                          diag_kind="hist",corner=True,height=2.6,plot_kws={"alpha":.22,"s":12},diag_kws={"bins":25,"common_norm":False})
        grid.fig.suptitle("Pairplot ciblé — "+self.subtitle(len(data)),y=1.02)
        for ax in grid.axes.flat:
            if ax is not None:
                xlabel=ax.get_xlabel();ylabel=ax.get_ylabel()
                if xlabel:ax.set_xlabel(LABELS.get(xlabel,xlabel)+"\n("+unit(xlabel)+")")
                if ylabel and ylabel not in {"Count","Density"}:ax.set_ylabel(LABELS.get(ylabel,ylabel)+"\n("+unit(ylabel)+")")
        self.record("pairplot_cible","associations","Pairplot ciblé",grid.fig,
                    "Trois quantités et la couleur de cible ; histogrammes diagonaux et nuages hors diagonale, ensemble de cas complets commun.",
                    f"n={len(data)} salariés, trois variables seulement. Corrélations : salaire/présence {pearson.loc['monthly_income','AverageDailyHours']:.4f}, ancienneté/présence {pearson.loc['years_at_company','AverageDailyHours']:.4f}.",
                    "Plusieurs distributions ou interactions peuvent expliquer des nuages qui ne suivent pas une droite unique.",
                    "Aucune séparation visuelle n'est une performance validée. Copies superposées ; ni causalité ni sélection définitive.",
                    "Cibler les prochaines questions multivariées sans produire une grille illisible de toutes les paires.")
        return tests

    def multivariate(self):
        specs=[("monthly_income","job_level","Salaire et départ selon le niveau hiérarchique"),
               ("years_at_company","job_role","Ancienneté et départ selon le métier"),
               ("AverageDailyHours","job_satisfaction","Présence et départ selon la satisfaction")]
        for numeric,category,title in specs:
            data=self.data[[numeric,category,"attrition","attrition_label"]].dropna().copy()
            data[numeric]=data[numeric].astype(float)
            data[category]=data[category].astype("string")
            order=sorted(data[category].unique(),key=float) if category!="job_role" else sorted(data[category].unique())
            table=data.groupby([category,"attrition"],observed=True)[numeric].agg(effectif="size",moyenne="mean",mediane="median",ecart_type="std").reset_index()
            self.save("multi_"+numeric+"_"+category,table)
            fig,ax=plt.subplots(figsize=(12,6 if category=="job_role" else 4.7))
            if category=="job_role":
                sns.boxplot(data=data,y=category,x=numeric,hue="attrition_label",order=order,hue_order=list(COLORS),palette=COLORS,ax=ax)
                ax.set(xlabel=unit(numeric),ylabel=LABELS[category])
            else:
                sns.boxplot(data=data,x=category,y=numeric,hue="attrition_label",order=order,hue_order=list(COLORS),palette=COLORS,ax=ax)
                ax.set(ylabel=unit(numeric),xlabel=LABELS[category])
            ax.set_title(title+"\n"+self.subtitle(len(data))+" ; effectifs par strate dans le tableau associé",fontsize=11)
            pivot=table.pivot(index=category,columns="attrition",values="mediane")
            differences=(pivot[1]-pivot[0]).dropna()
            observed=(f"{len(data)} salariés renseignés ; {len(differences)} strates comparables. "
                      f"Écart de médiane partants−restants selon les strates : minimum {differences.min():.5g}, maximum {differences.max():.5g} {unit(numeric)}. Les effectifs sont exportés pour chaque strate/classe.")
            self.record("multi_"+numeric+"_"+category,"multivariee",title,fig,
                        f"Distribution de {numeric} par {category}, avec la cible en couleur ; cas complets sur ces seuls champs.",observed,
                        "La variation des écarts entre strates peut traduire confusion ou interaction ; elle motive une vérification plus structurée sur développement.",
                        "Stratifier sur une variable ne contrôle pas tous les facteurs. Petites strates, copies, NA et données générées. Aucune décomposition causale ni effet salarial démontré.",
                        "Distinguer tendance globale et profils de postes/carrière, sans convertir ces observations en politique RH automatique.")
        # Tableau conditionnel présence/satisfaction, sans seuil appris sur y.
        bands=pd.cut(self.x.AverageDailyHours.astype(float),[-np.inf,8,9,np.inf],labels=["≤8 h",">8 à 9 h",">9 h"])
        conditional=pd.DataFrame({"satisfaction":categories(self.x.job_satisfaction),"presence":bands,"y":self.y,"groupe":self.group})
        table=conditional.groupby(["satisfaction","presence"],observed=True).agg(effectif=("y","size"),departs=("y","sum"),groupes_distincts=("groupe","nunique")).reset_index()
        table["taux_depart_pct"]=100.0*table.departs.astype(float)/table.effectif
        self.save("multi_taux_presence_satisfaction",table)
        # Évolution professionnelle : conserver l'ambiguïté promotion/augmentation.
        evolution=pd.cut(self.x.years_since_last_promotion.astype(float),[-.5,.5,3.5,5.5,np.inf],labels=["0","1–3","4–5","6+"])
        working=pd.DataFrame({"satisfaction":self.x.job_satisfaction,"evolution":evolution,"y":self.y,"groupe":self.group}).dropna()
        working["satisfaction"]=working.satisfaction.astype("string")
        table=working.groupby(["satisfaction","evolution"],observed=True).agg(effectif=("y","size"),departs=("y","sum"),groupes_distincts=("groupe","nunique")).reset_index()
        table["taux_depart_pct"]=100.0*table.departs.astype(float)/table.effectif
        table["petit_effectif_descriptif"]=table.effectif.lt(30)|table.groupes_distincts.lt(10)
        self.save("multi_satisfaction_evolution",table)
        rates,annotations=rate_heatmap_arrays(table)
        fig,ax=plt.subplots(figsize=(10,6))
        sns.heatmap(rates,vmin=0,vmax=100,cmap="YlOrRd",annot=annotations,fmt="",mask=rates.isna(),ax=ax,cbar_kws={"label":"Taux de départ (%) ; échelle 0–100"})
        ax.set(xlabel="Années depuis l'évolution (promotion/augmentation à confirmer)",ylabel="Satisfaction au travail (score)",title="Satisfaction, évolution et départ — développement ; * petits groupes")
        valid=table[~table.petit_effectif_descriptif]
        observed=(f"{len(working)} salariés renseignés ; {len(table)} cellules observées, dont {int(table.petit_effectif_descriptif.sum())} petites. "
                  f"Taux parmi cellules n≥30/g≥10 : {valid.taux_depart_pct.min():.2f} à {valid.taux_depart_pct.max():.2f} %. Aucun taux inventé pour une cellule vide.")
        self.record("multi_satisfaction_evolution","multivariee","Satisfaction et évolution professionnelle",fig,
                    "Taux de départ croisant satisfaction et classes d'années depuis l'évolution ; chaque cellule affiche salariés et groupes.",observed,
                    "Une relation entre satisfaction et départ peut varier selon l'évolution de carrière ; il faut aussi tenir compte de l'ancienneté et du métier.",
                    "L'intitulé YearsSinceLastPromotion reste ambigu. Classes d'années descriptives, pas une nouvelle variable finale. * signifie n<30 ou g<10, pas une significativité. Couleurs 0–100 %, annotations donnant les taux exacts.",
                    "Faire émerger des questions sur les parcours et évaluations, sans affirmer qu'une promotion ou augmentation causerait une réduction des départs.")
        return table

    def finalize(self):
        synth=[]
        for c in QUANT_BIV:
            table=self.numeric_biv[self.numeric_biv.variable.eq(c)].set_index("attrition")
            synth.append({"variable":c,"observation_confirmee_dans_developpement":f"Moyenne partants−restants : {table.loc[1,'mean']-table.loc[0,'mean']:.6g} {unit(c)}",
                          "hypothese":"Association professionnelle ou confusion à examiner","insuffisant":"Pas de causalité, de performance ou de seuil d'utilité établi","decision":"Conserver comme candidat à comparer dans les plis groupés ; aucune sélection définitive"})
        for c in CAT_BIV:
            rates=self.rates[(self.rates.variable.eq(c))&self.rates.categorie.ne("<Manquant>")&~self.rates.petit_effectif_descriptif]
            synth.append({"variable":c,"observation_confirmee_dans_developpement":f"Taux de départ des catégories renseignées n≥30/g≥10 : {rates.taux_depart_pct.min():.3f}–{rates.taux_depart_pct.max():.3f} %",
                          "hypothese":"Différences de conditions, de carrière ou de sélection des réponses","insuffisant":"Comparaison conditionnelle et validation prédictive nécessaires","decision":"Ne pas confondre association, causalité et importance prédictive"})
        synthesis=self.save("synthese_associations",pd.DataFrame(synth))
        self.summary.update({"constants":self.constants,"quantitative_variables":self.quantitative,"categorical_variables":self.categorical,
                             "figures":len(self.catalog),"descriptive_unit":"salarié, avec dépendance des copies déclarée",
                             "inferential_unit":"un groupe complet/cohérent par variable catégorielle ; indépendance résiduelle supposée",
                             "all_figures_have_five_comments":all(all(row.get(c) for c in ["represente","observation","hypothese","limites","utilite"]) for row in self.catalog)})
        (self.metrics/"catalogue_figures.json").write_text(json.dumps(self.catalog,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        (self.root/"docs/eda_summary.json").write_text(json.dumps(self.summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        tests_display=self.tests.round(6).astype(object)
        for column in ["p_brut","p_Holm"]:
            tests_display[column]=self.tests[column].map(lambda value:"Non calculé" if pd.isna(value) else f"{value:.4g}")
        lines=["# EDA HumanForYou — développement exclusivement","",f"Exécution UTC : {self.summary['created_at_utc']}. {len(self.x)} salariés, {self.group.nunique()} groupes ; aucune lecture analytique du test.","",
               "## Périmètre et source pédagogique","","Le fichier WS_Exploratory_Data_Analysis_Etudiant.ipynb n'a pas été fourni ni retrouvé. L'utilisateur a précisé attendre la création du notebook HumanForYou : les notions demandées sont expliquées dans 05_EDA_HumanForYou.ipynb, sans prétendre avoir consulté le workshop officiel. Aucun document supplémentaire n'a été nécessaire.","",
               "## Cible et contexte","",md_table(self.outputs["cible_developpement"]),"",
               "Les ~15 % et ~4 000 salariés du contexte sont des estimations de l'énoncé ; les chiffres ci-dessus décrivent le sous-ensemble de développement généré. Ils ne sont pas un recensement réel de l'entreprise ni des résultats du test final.","",
               "## Description et variables constantes","",md_table(self.outputs["constantes_developpement"]),"",
               "Les 38 caractéristiques sont couvertes par les tableaux. Les constantes sont documentées sans générer des histogrammes vides d'information. Moyenne, médiane, modes complets, variance/écart-type ddof=1, extrêmes, quartiles, IQR, asymétrie, fréquences et proportions sont exportés. Les codes ordinaux reçoivent des fréquences et ne sont pas traités comme des quantités métriques par principe.","",
               "## Associations descriptives et hypothèses","",md_table(synthesis),"",
               "Ces lignes ne constituent pas un classement prédictif. Les petits coefficients ne prouvent pas une inutilité ; les fortes associations ne démontrent ni causalité ni robustesse hors validation. Les salaires hauts plausibles et les NA restent inchangés. Aucune sélection finale, imputation, transformation apprise ou modélisation n'est effectuée.","",
               "## Chi-deux et V de Cramér","",md_table(tests_display),"",
               "Les 3 528 lignes ne sont pas prises comme autant de preuves indépendantes. Chaque test catégoriel utilise une observation par groupe seulement si toutes ses copies ont la même valeur renseignée ; un groupe avec NA ou divergence est exclu pour cette variable, sans imputation entre copies. La cible doit être cohérente dans le groupe. Une indépendance résiduelle entre groupes est supposée, pas démontrée par les données générées.","",
               "Le chi-deux asymptotique sans correction de continuité n'est effectué que si chaque attendu est ≥5 et les deux classes présentes. Sinon, p-value et V restent non rapportés avec la raison. Holm corrige uniquement la famille des tests effectivement admissibles ; alpha 0,05 est exploratoire. Une p-value n'est ni la probabilité que l'hypothèse nulle soit vraie, ni une mesure d'importance pratique, ni un filtre automatique de variables. Le V décrit une taille d'association nominale, sans signe ni preuve causale.","",
               "## Redondance, multivarié et biais","",
               "Les corrélations Pearson/Spearman et leurs limites sont détaillées dans les commentaires des figures. Les matrices complètes, effectifs de paires et identités de badgeage sont conservés. Les analyses conditionnelles salaire/niveau, ancienneté/métier, présence/satisfaction et satisfaction/évolution cherchent une variation entre strates sans prétendre isoler tous les facteurs de confusion. Les cellules n<30 ou g<10 sont signalées comme descriptivement fragiles, pas testées par un seuil de significativité universel.","",
               "Aucun plafonnement réel de salaire n'est déduit d'un maximum ; un ratio borné à 0/1 n'est pas une troncature artificielle. L'absence des scores de performance 1/2 et la concentration de codes demandent une vérification du processus d'évaluation/génération. YearsSinceLastPromotion garde son ambiguïté promotion/augmentation ; formations en jours selon CESI, avec réserve sur le nom en occurrences.","",
               "## Registre des graphiques et commentaires","",
               "Chaque figure ci-dessous est suivie directement des cinq éléments demandés, calculés ou contextualisés à partir du développement. Les mêmes commentaires sont sous les images dans le notebook.",""]
        for item in self.catalog:
            lines += ["### "+item["titre"],"",f"![{item['titre']}](../{item['image']})",""]
            for i,key in enumerate(["represente","observation","hypothese","limites","utilite"],1):lines += [f"{i}. {item[key]}",""]
        lines += ["## Suite","",
                  "Les constats confirmés concernent seulement les distributions et associations calculées dans le développement. Les explications RH et facteurs de confusion restent des hypothèses ; causalité, utilité prédictive hors validation et raisons des NA ne sont pas établies. La prochaine étape devra évaluer des procédures et ensembles de variables par validation croisée groupée. Le test final reste réservé, les affectations immuables et les limites des explorations globales antérieures restent déclarées."]
        (self.root/"docs/RAPPORT_EDA.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
        return synthesis


def run_eda(root=ROOT):
    eda=DevelopmentEDA(root)
    for method in ["descriptives_and_univariate","target_analysis","bivariate","associations","multivariate","finalize"]:
        print("EDA",method,flush=True)
        getattr(eda,method)()
    return eda


if __name__=="__main__":
    result=run_eda()
    print("Figures",len(result.catalog))
