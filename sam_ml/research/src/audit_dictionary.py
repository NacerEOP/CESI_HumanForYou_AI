"""Dictionnaire sémantique : énoncé CESI et ambiguïtés explicitement conservées."""

import pandas as pd

# Nom : sens, unité, type statistique, domaine, intérêt, risque, réserve.
FIELDS = {
    "EmployeeID": ("Identifiant pseudonyme du salarié, commun aux fichiers", "sans unité", "identifiant", "Renseigné, unique par fichier ; entier positif observé", "Jointure et contrôle seulement ; exclure des prédicteurs", "Réidentification et croisement de données", "Un identifiant pseudonyme ne garantit pas un anonymat irréversible"),
    "Age": ("Âge en 2015", "années révolues", "quantitative discrète", "Entier positif ; borne de plausibilité d'audit <=120, pas un seuil légal", "Cycle de carrière ; usage prédictif à justifier", "Discrimination liée à l'âge", "La borne 18 ne représente pas une validation du droit du travail"),
    "Attrition": ("Départ de l'entreprise pendant 2016 selon l'énoncé", "sans unité", "binaire", "No ou Yes", "Cible supervisée ; jamais une entrée du modèle", "Étiquetage individuel et décisions défavorables", "Ne distingue pas démission, licenciement, retraite ou autre cause"),
    "BusinessTravel": ("Fréquence des déplacements professionnels en 2015", "fréquence qualitative", "catégorielle ordinale", "Non-Travel, Travel_Rarely, Travel_Frequently", "Exposition aux déplacements", "Contraintes familiales et de mobilité", "L'ordre est interprétable ; les écarts entre niveaux ne sont pas connus"),
    "Department": ("Département organisationnel, interprétation du nom de colonne", "sans unité", "catégorielle nominale", "Référentiel absent de l'énoncé ; modalités observées à documenter", "Contexte d'organisation", "Stigmatisation d'un service et petits groupes", "Colonne présente mais non décrite dans la liste RH transmise"),
    "DistanceFromHome": ("Distance entre logement et entreprise", "km selon CESI", "quantitative continue (enregistrée en km entiers)", "Nombre >=0 ; précision réelle inconnue", "Contrainte de trajet", "Proxy de lieu de résidence et de situation sociale", "Distance de trajet ou à vol d'oiseau non précisée"),
    "Education": ("Niveau d'étude", "niveau ordonné", "catégorielle ordinale", "1 avant College, 2 College, 3 Bachelor, 4 Master, 5 PhD", "Parcours de formation", "Discrimination par diplôme et origine sociale", "Équivalences françaises indicatives de l'énoncé"),
    "EducationField": ("Domaine principal d'étude", "sans unité", "catégorielle nominale", "Référentiel absent ; modalités observées à documenter", "Contexte de formation", "Proxy de parcours social", "Ne pas imposer un domaine externe non validé"),
    "EmployeeCount": ("Présence dans les effectifs de 2015", "indicateur", "binaire", "0 ou 1 par interprétation booléenne ; 1 annoncé dans l'énoncé", "Contrôle de cohorte ; inutile comme prédicteur si constant", "Faible isolément ; appartenance à une cohorte RH", "Aucun comptage agrégé : une valeur par salarié"),
    "Gender": ("Sexe du salarié selon l'énoncé ; libellé anglais Gender", "sans unité", "catégorielle nominale (deux modalités observées)", "Référentiel non précisé ; Female et Male observés, pas une liste universelle", "Audit d'équité ; usage prédictif à décider", "Discrimination liée au sexe/genre", "Le codage observé ne décrit pas toutes les identités possibles"),
    "JobLevel": ("Niveau hiérarchique", "niveau ordonné", "catégorielle ordinale", "Entier de 1 à 5", "Position dans l'organisation", "Proxy de carrière et de statut social", "Niveaux non assimilés à une échelle à intervalles égaux"),
    "JobRole": ("Métier exercé", "sans unité", "catégorielle nominale", "Référentiel absent ; modalités observées à documenter", "Contexte du poste", "Stigmatisation d'une profession et petits effectifs", "Le référentiel métier n'est pas détaillé dans l'énoncé"),
    "MaritalStatus": ("Statut matrimonial", "sans unité", "catégorielle nominale", "Single, Married, Divorced selon traduction des catégories de l'énoncé", "Audit de biais ; nécessité prédictive à justifier", "Vie privée et discrimination familiale", "Variable personnelle ; ne pas la traduire en disponibilité professionnelle"),
    "MonthlyIncome": ("Salaire brut mensuel selon l'énoncé", "roupies indiennes (INR)/mois selon CESI", "quantitative continue (montant monétaire discrétisé)", "Nombre strictement positif", "Rémunération", "Confidentialité salariale et inégalités", "Devise et périodicité annoncées non certifiées par une fiche de paie ; aucune conversion ou division par dix"),
    "NumCompaniesWorked": ("Nombre d'entreprises avant l'entrée chez HumanForYou selon CESI", "entreprises", "quantitative discrète", "Entier >=0 ou manquant", "Historique professionnel", "Stigmatisation de parcours mobiles", "Le nom seul ne permet pas de confirmer si l'employeur actuel est inclus ; retenir l'énoncé avec réserve"),
    "Over18": ("Avoir plus de 18 ans selon la formulation de l'énoncé", "indicateur", "binaire", "Référentiel booléen à confirmer ; Y observé", "Contrôle ; inutile si constant", "Âge et interprétation de l'éligibilité au travail", "Ambiguïté >18 contre >=18 ; confronter Age=18 sans corriger"),
    "PercentSalaryHike": ("Augmentation salariale en 2015", "% (11 signifie 11 %)", "quantitative continue (pourcentage enregistré entier)", "Nombre >=0 attendu dans ce jeu ; maximum métier non fourni", "Évolution de rémunération", "Confidentialité salariale et biais managériaux", "Pas une proportion 0-1 ; une valeur >100 n'est pas automatiquement impossible"),
    "StandardHours": ("Durée contractuelle quotidienne", "heures/jour", "quantitative continue (valeur entière observée)", "Nombre >0 et <=24 pour une durée quotidienne", "Référence contractuelle ; inutile comme prédicteur si constant", "Confusion contrat, présence et travail effectif", "La présence mesurée n'est pas directement une heure supplémentaire payée"),
    "StockOptionLevel": ("Niveau d'investissement en actions selon CESI", "niveau ordonné", "catégorielle ordinale", "Codes 0,1,2,3 observés ; référentiel autorisé non fourni", "Dispositif de rémunération ou participation", "Patrimoine et confidentialité financière", "Sens exact des niveaux non détaillé ; 0-3 est un domaine observé, pas une règle certifiée"),
    "TotalWorkingYears": ("Expérience en entreprise sur le même type de poste selon CESI", "années", "quantitative discrète", "Entier >=0 ou manquant ; ne devrait pas dépasser l'âge", "Expérience professionnelle", "Proxy d'âge et de carrière", "Périmètre plus étroit que le nom anglais ; expérience antérieure à 18 ans n'est pas une erreur prouvée"),
    "TrainingTimesLastYear": ("Nombre de jours de formation en 2015 selon CESI", "jours selon CESI", "quantitative discrète", "Entier >=0", "Accès à la formation", "Inégalité d'accès et biais d'allocation", "Le nom évoque un nombre d'occurrences, l'énoncé des jours : unité à confirmer"),
    "YearsAtCompany": ("Ancienneté dans l'entreprise", "années", "quantitative discrète", "Entier >=0 ; <= expérience totale si périmètres compatibles", "Étape de carrière", "Proxy d'âge et de stabilité", "Ancienneté nulle peut correspondre à moins d'une année"),
    "YearsSinceLastPromotion": ("Années depuis la dernière augmentation individuelle selon CESI ; le nom anglais évoque une promotion", "années", "quantitative discrète", "Entier >=0 ; <= ancienneté si événement interne", "Évolution de carrière, sous réserve du sens exact", "Biais de promotion ou de rémunération", "Ambiguïté explicite promotion/augmentation ; ne pas choisir silencieusement l'un des sens"),
    "YearsWithCurrManager": ("Années avec le manager actuel", "années", "quantitative discrète", "Entier >=0 ; <= ancienneté dans l'entreprise", "Continuité managériale", "Attribution abusive de responsabilité à un manager", "Le sujet emploie YearsWithCurrentManager ; le CSV emploie YearsWithCurrManager"),
    "JobInvolvement": ("Implication évaluée par le manager en février 2015", "score ordonné", "catégorielle ordinale", "1 faible, 2 moyenne, 3 importante, 4 très importante", "Appréciation managériale", "Subjectivité et biais du manager", "Pas une mesure objective ni une échelle métrique"),
    "PerformanceRating": ("Performance annuelle évaluée par le manager en février 2015", "score ordonné", "catégorielle ordinale", "1 faible, 2 bon, 3 excellent, 4 au-delà des attentes", "Appréciation de performance", "Biais d'évaluation et décision professionnelle", "Absence des niveaux 1 et 2 à documenter ; pas une erreur de plage"),
    "EnvironmentSatisfaction": ("Satisfaction de l'environnement de travail, enquête de juin 2015", "score ordonné", "catégorielle ordinale", "1 faible, 2 moyen, 3 élevé, 4 très élevé, ou NA", "Qualité de vie au travail", "Confidentialité des réponses et autocensure", "Enquête volontaire organisée avec les managers"),
    "JobSatisfaction": ("Satisfaction vis-à-vis du travail, enquête de juin 2015", "score ordonné", "catégorielle ordinale", "1 faible, 2 moyen, 3 élevé, 4 très élevé, ou NA", "Satisfaction professionnelle", "Réidentification et rétorsion", "Non-réponse ne signifie pas insatisfaction"),
    "WorkLifeBalance": ("Équilibre vie professionnelle et privée, juin 2015", "score ordonné", "catégorielle ordinale", "1 mauvais, 2 satisfaisant, 3 très satisfaisant, 4 excellent, ou NA", "Conditions de travail", "Vie privée et contraintes familiales", "Distances entre notes non connues ; enquête volontaire"),
}


def build_dictionary(tables: dict, columns: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par occurrence de colonne, y compris les 522 colonnes-dates."""
    records = []
    observed = columns.set_index(["fichier", "variable"])
    for filename, table in tables.items():
        badge = filename in {"in_time.csv", "out_time.csv"}
        for index, variable in enumerate(table.columns):
            if badge and index > 0:
                direction = "entrée" if filename == "in_time.csv" else "sortie"
                info = (
                    f"Horodatage d'{direction} du salarié pour le {variable}",
                    "date et heure locale supposée ; fuseau non fourni",
                    "temporelle",
                    f"YYYY-MM-DD HH:MM:SS, date attendue {variable}, ou NA observé dans la source",
                    "Audit temporel ; agrégation future éventuelle, pas des centaines de prédicteurs bruts",
                    "Surveillance individuelle et confusion présence/productivité",
                    "Absence de badgeage de cause inconnue ; aucune pause mesurée",
                )
            else:
                info = FIELDS["EmployeeID" if badge else variable]
            meaning, unit, kind, allowed, interest, ethics, reserve = info
            row = observed.loc[(filename, variable)]
            anomalies = []
            if row["manquants"]:
                anomalies.append(f"{int(row['manquants'])} valeurs manquantes")
            if row["uniques_renseignees"] <= 1:
                anomalies.append("colonne vide" if row["renseignes"] == 0 else "constante observée")
            if variable == "PerformanceRating":
                anomalies.append("modalités 1 et 2 non observées")
            if filename == "general_data.csv" and variable in {"Age", "Over18"}:
                g = tables[filename]
                n = int((g.Over18.eq("Y") & g.Age.le(18)).sum())
                if n:
                    anomalies.append(f"{n} salariés avec Over18=Y et Age<=18 : convention à clarifier")
            quantitative_iqr = {"Age", "DistanceFromHome", "MonthlyIncome", "NumCompaniesWorked", "PercentSalaryHike",
                                "TotalWorkingYears", "TrainingTimesLastYear", "YearsAtCompany", "YearsSinceLastPromotion", "YearsWithCurrManager"}
            if variable in quantitative_iqr:
                values = table[variable].dropna()
                q1, q3 = values.quantile([.25, .75])
                number = int(((values < q1 - 1.5 * (q3-q1)) | (values > q3 + 1.5 * (q3-q1))).sum())
                if number:
                    anomalies.append(f"{number} valeurs atypiques IQR, pas des erreurs démontrées")
            if badge and index == 0:
                reserve += " ; en-tête CSV vide, nommé Unnamed: 0 automatiquement par pandas"
            records.append({
                "variable": variable, "nom_brut_csv": "" if badge and index == 0 else variable,
                "fichier_origine": filename, "signification": meaning, "unite": unit,
                "type_statistique": kind, "type_informatique": str(table[variable].dtype),
                "valeurs_autorisees_ou_a_confirmer": allowed,
                "valeurs_observees_apercu": row["valeurs_uniques_apercu"],
                "interet_potentiel": interest, "risques_ethiques": ethics,
                "anomalies_observees": "; ".join(anomalies) or "Aucune anomalie structurelle sur cette colonne",
                "ambiguite_ou_limite": reserve,
            })
    return pd.DataFrame(records)
