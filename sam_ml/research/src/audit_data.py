"""Audit reproductible en lecture seule : sorties séparées des sources.

Exécution : .venv/Scripts/python.exe src/audit_data.py
Les conversions temporelles sont des vues d'audit, jamais des corrections.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import missingno as msno
import numpy as np
import pandas as pd
import seaborn as sns

from audit_dictionary import FIELDS, build_dictionary
from load_data import load_raw_tables

ROOT = Path(__file__).resolve().parents[1]
SMALL_FILES = ("general_data.csv", "manager_survey_data.csv", "employee_survey_data.csv")
TIME_FILES = ("in_time.csv", "out_time.csv")
NUMERIC = [key for key, meta in FIELDS.items() if meta[2].startswith("quantitative") or
           (meta[2] == "catégorielle ordinale" and key != "BusinessTravel")]
NUMERIC += ["EmployeeCount"]
IQR_COLUMNS = ["Age", "DistanceFromHome", "MonthlyIncome", "NumCompaniesWorked", "PercentSalaryHike",
               "TotalWorkingYears", "TrainingTimesLastYear", "YearsAtCompany", "YearsSinceLastPromotion", "YearsWithCurrManager"]


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (Path, pd.Timestamp)):
        return str(value)
    raise TypeError(type(value).__name__)


def md_table(frame: pd.DataFrame) -> str:
    def escape(value):
        return str(value).replace("|", "/").replace("\n", " ")
    lines = ["| " + " | ".join(map(escape, frame.columns)) + " |",
             "| " + " | ".join("---" for _ in frame.columns) + " |"]
    lines += ["| " + " | ".join(map(escape, row)) + " |" for row in frame.itertuples(index=False, name=None)]
    return "\n".join(lines)


def iqr_summary(series: pd.Series) -> dict:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        return {"n": 0, "q1": np.nan, "mediane": np.nan, "q3": np.nan, "iqr": np.nan,
                "borne_basse": np.nan, "borne_haute": np.nan, "atypiques": 0}
    q1, q3 = values.quantile([0.25, 0.75])
    spread = q3 - q1
    low, high = q1 - 1.5 * spread, q3 + 1.5 * spread
    return {"n": len(values), "q1": q1, "mediane": values.median(), "q3": q3, "iqr": spread,
            "borne_basse": low, "borne_haute": high,
            "atypiques": int(((values < low) | (values > high)).sum())}


def near_core_profiles(unique: pd.DataFrame, maximum_differences: int = 1) -> pd.DataFrame:
    """Recherche exhaustive par blocs, sans cible et sans métrique arbitraire.

    Distance de Hamming = nombre de champs différents ; pas une distance
    numérique. Le blocage borne la mémoire, pas la population examinée.
    """
    array = unique.astype(str).to_numpy()
    results = []
    for start in range(0, len(array), 32):
        distances = (array[start:start + 32, None, :] != array[None, :, :]).sum(axis=2)
        for local, other in np.argwhere(distances <= maximum_differences):
            first = start + int(local)
            if first < other:
                differences = unique.columns[array[first] != array[other]].tolist()
                results.append({"groupe_a": first, "groupe_b": int(other),
                                "champs_differents": int(distances[local, other]),
                                "variables_differentes": ";".join(differences)})
    return pd.DataFrame(results, columns=["groupe_a", "groupe_b", "champs_differents", "variables_differentes"])


@dataclass
class Audit:
    root: Path = ROOT
    tables: dict = field(init=False)
    metrics: Path = field(init=False)
    figures: Path = field(init=False)
    summary: dict = field(default_factory=dict)
    outputs: dict = field(default_factory=dict)
    findings: list = field(default_factory=list)
    rule_records: list = field(default_factory=list)
    violations: list = field(default_factory=list)

    def __post_init__(self):
        self.metrics = self.root / "results" / "metrics" / "audit"
        self.figures = self.root / "results" / "figures" / "audit"
        self.metrics.mkdir(parents=True, exist_ok=True)
        self.figures.mkdir(parents=True, exist_ok=True)
        self.before = self.raw_hashes()
        inventory = json.loads((self.root / "docs" / "inventaire_donnees.json").read_text(encoding="utf-8"))
        for record in inventory["files"]:
            assert self.before[Path(record["path"]).name] == record["sha256"], record["path"]
        self.tables = load_raw_tables(self.root)
        self.summary["started_at_utc"] = datetime.now(timezone.utc).isoformat()
        self.summary["source_sha256"] = self.before

    def raw_hashes(self):
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted((self.root / "data" / "raw").iterdir()) if p.is_file() and p.name != ".gitkeep"}

    def save(self, name, table, index=False):
        path = self.metrics / (name + ".csv")
        table.to_csv(path, index=index, encoding="utf-8-sig")
        self.outputs[name] = table
        return table

    def figure(self, name, figure=None):
        figure = figure or plt.gcf()
        figure.savefig(self.figures / (name + ".png"), dpi=135, bbox_inches="tight", facecolor="white")
        plt.close(figure)

    def finding(self, code, source, count, unit, severity, description, impact, options, recommendation, denominator=""):
        self.findings.append({"id": code, "fichier": source, "nombre": int(count), "unite_comptee": unit,
                              "denominateur": denominator, "gravite": severity, "description": description,
                              "impact": impact, "methodes_possibles": options, "recommandation": recommendation})

    def structure(self):
        """Structure exhaustive et fréquences intégrales exportées par colonne."""
        file_rows, column_rows, marker_rows = [], [], []
        for filename, table in self.tables.items():
            stem = Path(filename).stem
            buffer = io.StringIO()
            table.info(buf=buffer, verbose=True, show_counts=True, memory_usage="deep")
            (self.metrics / (stem + "_info.txt")).write_text(buffer.getvalue(), encoding="utf-8")
            self.save(stem + "_head", table.head())
            self.save(stem + "_describe", table.describe(include="all").T.rename_axis("variable").reset_index())
            lexical = pd.read_csv(self.root / "data" / "raw" / filename, sep=",", encoding="utf-8-sig",
                                  dtype="string", keep_default_na=False, na_filter=False)
            assert lexical.shape == table.shape
            file_rows.append({"fichier": filename, "lignes": table.shape[0], "colonnes": table.shape[1],
                              "memoire_octets_deep_index_inclus": int(table.memory_usage(deep=True).sum()),
                              "cellules_manquantes": int(table.isna().sum().sum()),
                              "lignes_avec_manquant": int(table.isna().any(axis=1).sum()),
                              "doublons_lignes_excedentaires": int(table.duplicated().sum()),
                              "lignes_participant_doublon_complet": int(table.duplicated(keep=False).sum())})
            # Tous les uniques sont disponibles, sans injecter deux millions de
            # lignes de fréquences dans le notebook. Compression = stockage.
            with gzip.open(self.metrics / (stem + "_value_counts.csv.gz"), "wt", encoding="utf-8", newline="", compresslevel=1) as stream:
                writer = csv.writer(stream)
                writer.writerow(["variable", "valeur", "est_manquant", "effectif", "pourcentage_lignes"])
                for variable in table:
                    series = table[variable]
                    counts = series.value_counts(dropna=False)
                    for value, count in counts.items():
                        missing = bool(pd.isna(value))
                        writer.writerow([variable, "" if missing else str(value), missing, int(count), 100 * count / len(table)])
                    raw = lexical[variable]
                    stripped = raw.str.strip()
                    candidate = stripped.str.lower().isin(["", "na", "nan", "n/a", "null", "none", "<na>", "#n/a", "?"])
                    representations = raw[candidate].value_counts(dropna=False)
                    for token, count in representations.items():
                        mask = raw.eq(token)
                        marker_rows.append({"fichier": filename, "variable": variable, "representation_brute_repr": repr(token),
                                            "nombre": int(count), "reconnus_manquants_par_pandas": int((mask & series.isna()).sum()),
                                            "non_reconnus_a_examiner": int((mask & series.notna()).sum())})
                    values = series.dropna().unique()
                    preview = json.dumps([str(x) for x in values[:20]], ensure_ascii=False)
                    column_rows.append({"fichier": filename, "variable": variable, "type_informatique": str(series.dtype),
                                        "renseignes": int(series.count()), "manquants": int(series.isna().sum()),
                                        "pourcentage_manquant": 100 * series.isna().mean(),
                                        "uniques_renseignees": int(series.nunique(dropna=True)),
                                        "valeurs_uniques_apercu": preview, "apercu_tronque": len(values) > 20,
                                        "memoire_octets_sans_index": int(series.memory_usage(index=False, deep=True)),
                                        "representations_manquantes_brutes": "; ".join(repr(x) for x in representations.index) or "aucune"})
        self.save("structure_fichiers", pd.DataFrame(file_rows))
        self.save("structure_colonnes", pd.DataFrame(column_rows))
        self.save("representations_manquantes", pd.DataFrame(marker_rows))
        dictionary = build_dictionary(self.tables, self.outputs["structure_colonnes"])
        self.save("dictionnaire_complet", dictionary)
        # Dictionnaire entièrement lisible dans un navigateur, sans dépendance.
        (self.root / "docs" / "DICTIONNAIRE_DONNEES.html").write_text(
            '<!doctype html><html lang="fr"><meta charset="utf-8"><title>Dictionnaire HumanForYou</title>'
            '<style>body{font:14px system-ui;margin:24px}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:8px;min-width:110px;vertical-align:top}th{position:sticky;top:0;background:#e8eef4}</style>'
            '<h1>Dictionnaire complet HumanForYou</h1><p>Une ligne par occurrence de colonne ; les domaines non fournis sont signalés. Les 522 colonnes-dates sont détaillées.</p>'
            + dictionary.to_html(index=False, escape=True) + '</html>', encoding="utf-8")
        self.summary["structure"] = file_rows
        self.summary["dictionary_rows"] = len(dictionary)
        return self.outputs["structure_fichiers"]

    def identifiers_and_profiles(self):
        id_rows, comparisons, profile_rows = [], [], []
        sets = {}
        for filename, table in self.tables.items():
            key = "Unnamed: 0" if filename in TIME_FILES else "EmployeeID"
            ids = table[key]
            sets[filename] = set(ids.dropna())
            id_rows.append({"fichier": filename, "cle_lue": key, "identifiants_manquants": int(ids.isna().sum()),
                            "identifiants_distincts": int(ids.nunique()),
                            "identifiants_repetes_excedentaires": int(ids.duplicated().sum()),
                            "lignes_id_repetes": int(ids.duplicated(keep=False).sum()),
                            "ids_non_entiers_positifs": int((~ids.fillna("").str.fullmatch(r"[1-9]\d*")).sum())})
            features = table.drop(columns=key)
            profile_rows.append({"fichier": filename, "definition": "Toutes colonnes sauf identifiant (inclut la cible si présente)",
                                 "profils_uniques": len(features.drop_duplicates()),
                                 "doublons_excedentaires": int(features.duplicated().sum()),
                                 "lignes_participant_repetition": int(features.duplicated(keep=False).sum())})
        for first, second in combinations(self.tables, 2):
            for absent_from, reference in [(first, second), (second, first)]:
                missing = sorted(sets[reference] - sets[absent_from])
                comparisons.append({"present_dans": reference, "absent_de": absent_from, "nombre": len(missing),
                                    "identifiants": json.dumps(missing)})
        self.save("identifiants", pd.DataFrame(id_rows))
        self.save("identifiants_inter_fichiers", pd.DataFrame(comparisons))
        self.save("profils_par_fichier", pd.DataFrame(profile_rows))
        # Jointure de diagnostic en mémoire, sans jeu de données nettoyé exporté.
        merged = self.tables[SMALL_FILES[0]].merge(self.tables[SMALL_FILES[1]], on="EmployeeID", validate="one_to_one").merge(
            self.tables[SMALL_FILES[2]], on="EmployeeID", validate="one_to_one")
        features = merged.drop(columns=["EmployeeID", "Attrition"])
        core_columns = features.columns[features.notna().all()].tolist()
        core = features[core_columns]
        # ngroup sans cible ni identifiant, NA exclus par définition du noyau.
        core_group = core.groupby(core_columns, sort=False, dropna=False).ngroup()
        group_size = core_group.map(core_group.value_counts())
        unique_core = core.loc[~core_group.duplicated()].reset_index(drop=True)
        self.save("profils_proches_noyaux_distincts", near_core_profiles(unique_core))
        mapping = pd.DataFrame({"EmployeeID": merged.EmployeeID, "groupe_audit": core_group, "taille_groupe": group_size})
        self.save("groupes_profils_audit", mapping)
        strict_sizes = features.groupby(list(features.columns), dropna=False, sort=False).size()
        group_checks = []
        for group, subset in merged.assign(groupe_audit=core_group).groupby("groupe_audit", sort=True):
            observed_conflicts = [c for c in features if subset[c].nunique(dropna=True) > 1]
            missing_variants = [c for c in features if subset[c].isna().nunique() > 1]
            group_checks.append({"groupe_audit": group, "taille": len(subset),
                                 "variables_valeurs_renseignees_divergentes": ";".join(observed_conflicts),
                                 "nombre_variables_divergentes": len(observed_conflicts),
                                 "variables_presence_na_differente": ";".join(missing_variants),
                                 "cibles_distinctes_controle_apres_groupage": subset.Attrition.nunique()})
        checks = self.save("coherence_groupes", pd.DataFrame(group_checks))
        # Une comparaison de valeurs manquantes n'impute aucune valeur.
        self.save("multiplicites_profils_stricts", strict_sizes.value_counts().sort_index().rename_axis("multiplicite").rename("nombre_profils").reset_index())
        self.summary["profiles"] = {
            "merged_rows": len(merged), "merged_columns": len(merged.columns),
            "features_for_core": core_columns, "excluded_incomplete_features": features.columns[features.isna().any()].tolist(),
            "core_groups": int(core_group.nunique()), "core_group_sizes": {str(k): int(v) for k, v in core_group.value_counts().value_counts().items()},
            "strict_feature_profiles": len(strict_sizes), "strict_feature_duplicate_excess": len(features) - len(strict_sizes),
            "strict_feature_rows_in_repeated_profiles": int(strict_sizes[strict_sizes > 1].sum()),
            "core_groups_with_observed_feature_conflicts": int(checks.nombre_variables_divergentes.gt(0).sum()),
            "core_groups_with_missingness_differences": int(checks.variables_presence_na_differente.ne("").sum()),
            "core_groups_with_target_conflicts": int(checks.cibles_distinctes_controle_apres_groupage.gt(1).sum()),
            "distinct_core_pairs_hamming_le_1": len(self.outputs["profils_proches_noyaux_distincts"]),
        }
        risks = []
        for test_fraction in (0.1, 0.2, 0.3):
            sizes = core_group.value_counts().to_numpy()
            risks.append({"fraction_test_illustrative": test_fraction,
                          "proportion_attendue_groupes_partages": float(np.mean(1 - test_fraction ** sizes - (1-test_fraction) ** sizes)),
                          "groupes_partages_attendus": float(np.sum(1 - test_fraction ** sizes - (1-test_fraction) ** sizes)),
                          "probabilite_voisin_apprentissage_pour_ligne_test": float(np.sum(sizes * (1-test_fraction ** (sizes-1))) / sizes.sum()),
                          "hypothese": "Affectation indépendante de chaque ligne ; approximation d'un split à taille fixée, aucun split créé"})
        self.save("risque_fuite_theorique", pd.DataFrame(risks))
        self.merged, self.core_group, self.group_mapping = merged, core_group, mapping
        self.finding("P01", "trois CSV RH/enquêtes", int(group_size.gt(1).sum()), "salariés appartenant à un noyau répété",
                     "Critique pour la validation", "Répétitions artificielles compatibles avec des profils clonés ; groupes construits sans Attrition",
                     "Mémorisation possible si des profils apparentés sont répartis entre apprentissage et test ; effectif indépendant surestimé",
                     "Groupes de validation ; conserver et pondérer ; étude de sensibilité après examen des badgeages",
                     "Conserver les salariés et réserver les futurs ensembles par groupes ; aucune suppression automatique", len(merged))
        return self.outputs["identifiants"]

    def missingness(self):
        """Relations descriptives des indicatrices de manque, sans test causal."""
        incomplete = self.merged.columns[self.merged.isna().any()].tolist()
        mask = self.merged[incomplete].isna()
        self.save("manquants_rh_correlation_phi", mask.astype(int).corr().rename_axis("variable").reset_index())
        overlap = mask.astype(int).T.dot(mask.astype(int))
        self.save("manquants_rh_cooccurrences", overlap.rename_axis("variable").reset_index())
        patterns = mask.astype(int).value_counts(dropna=False).rename("salaries").reset_index()
        self.save("manquants_rh_motifs", patterns)
        associations = []
        # Description, pas de p-values : profils répliqués et effectifs faibles.
        for variable in incomplete:
            for observed in ("Department", "Gender", "BusinessTravel"):
                for category, subset in self.merged.groupby(observed, dropna=False):
                    associations.append({"variable_manquante": variable, "variable_observee": observed,
                                         "categorie": category, "effectif": len(subset),
                                         "manquants": int(subset[variable].isna().sum()),
                                         "pourcentage_manquant": 100 * subset[variable].isna().mean()})
        self.save("manquants_selon_variables_observees", pd.DataFrame(associations))
        self.summary["missing_hr"] = {"cells": int(mask.sum().sum()), "employees": int(mask.any(axis=1).sum()),
                                      "employees_with_multiple_missing": int(mask.sum(axis=1).gt(1).sum()),
                                      "columns": {c: int(mask[c].sum()) for c in incomplete},
                                      "mechanism": "MCAR/MAR/MNAR non identifiables avec certitude à partir de ces seuls fichiers"}
        for filename, table in self.tables.items():
            stem = Path(filename).stem
            selected = table.drop(columns="Unnamed: 0") if filename in TIME_FILES else table
            ax = msno.matrix(selected, figsize=(14, 5), sparkline=False,
                             labels=filename not in TIME_FILES, fontsize=9)
            ax.set_title(f"{filename} — présence des valeurs, toutes les lignes", pad=18)
            ax.set_ylabel("Position de la ligne source ; aucune interprétation chronologique")
            if filename in TIME_FILES:
                positions = [i for i, c in enumerate(selected) if i == 0 or c[:7] != selected.columns[i-1][:7]]
                ax.set_xticks(positions, [selected.columns[i][:7] for i in positions], rotation=45, ha="left")
                ax.set_xlabel("Toutes les dates, repères mensuels ; blanc = manquant")
            self.figure(stem + "_missingno_matrix", ax.figure)
            if filename not in TIME_FILES:
                ax = msno.bar(selected, figsize=(12, 4), fontsize=8, color="#346a91")
                ax.set_title(filename + " — complétude par variable")
                self.figure(stem + "_missingno_bar", ax.figure)
        ax = msno.heatmap(self.merged[incomplete], figsize=(8, 6), fontsize=9)
        ax.set_title("Corrélation des indicatrices de manque RH — ni causalité ni test MCAR")
        self.figure("rh_missingno_heatmap", ax.figure)
        for filename in SMALL_FILES:
            table = self.tables[filename]
            for variable in table.columns[table.isna().any()]:
                n = int(table[variable].isna().sum())
                self.finding("M_" + variable, filename, n, "salariés / cellules dans cette colonne", "Modérée",
                             f"Valeurs manquantes de {variable}", "Information incomplète et risque de biais de non-réponse",
                             "Conserver NA ; indicateur de manque ; imputation ajustée sur apprentissage ; analyse de sensibilité",
                             "Conserver à ce stade ; définir plus tard le traitement dans les plis d'apprentissage, sans présumer MCAR", len(table))
        return self.outputs["manquants_rh_motifs"]

    def rule(self, code, filename, mask, description, severity="Élevée", recommendation="Vérifier à la source avant correction", kind="règle de plausibilité"):
        mask = pd.Series(mask, index=self.tables[filename].index).fillna(False).astype(bool)
        count = int(mask.sum())
        self.rule_records.append({"regle": code, "fichier": filename, "description": description,
                                  "nature": kind, "observations_affectees": count, "denominateur": len(mask),
                                  "gravite_si_presente": severity, "recommandation": recommendation})
        key = "Unnamed: 0" if filename in TIME_FILES else "EmployeeID"
        for employee in self.tables[filename].loc[mask, key]:
            self.violations.append({"regle": code, "fichier": filename, "EmployeeID": employee})
        if count:
            self.finding(code, filename, count, "salariés pour cette règle", severity, description,
                         "Interprétation ou calcul potentiellement erroné ; non assimilé automatiquement à une erreur de saisie",
                         "Vérification métier ; conservation avec indicateur ; correction seulement après preuve",
                         recommendation, len(mask))

    def business_rules(self):
        for filename in SMALL_FILES:
            table = self.tables[filename]
            for variable in (c for c in table if c in NUMERIC):
                numeric = pd.to_numeric(table[variable], errors="coerce")
                self.rule("NUM_" + variable, filename, table[variable].notna() & numeric.isna(),
                          f"{variable} : valeur renseignée non numérique", kind="format")
                self.rule("NEG_" + variable, filename, numeric.lt(0), f"{variable} : valeur négative")
                self.rule("INT_" + variable, filename, numeric.notna() & numeric.mod(1).ne(0),
                          f"{variable} : non entier malgré la granularité entière attendue/observée", "Modérée")
        g = self.tables["general_data.csv"]
        domain_rules = {"Attrition": ["No", "Yes"], "BusinessTravel": ["Non-Travel", "Travel_Rarely", "Travel_Frequently"],
                        "Education": range(1, 6), "JobLevel": range(1, 6), "EmployeeCount": [0, 1],
                        "MaritalStatus": ["Single", "Married", "Divorced"]}
        for variable, allowed in domain_rules.items():
            self.rule("DOM_" + variable, "general_data.csv", g[variable].notna() & ~g[variable].isin(allowed),
                      f"{variable} : valeur hors domaine annoncé ou traduit du sujet", kind="domaine")
        for filename in SMALL_FILES[1:]:
            for variable in self.tables[filename].columns.drop("EmployeeID"):
                s = self.tables[filename][variable]
                self.rule("SCORE_" + variable, filename, s.notna() & ~s.isin([1, 2, 3, 4]),
                          f"{variable} : score hors des entiers 1 à 4", kind="domaine")
        self.rule("AGE_PLAUSIBILITE", SMALL_FILES[0], g.Age.le(0) | g.Age.gt(120), "Âge <=0 ou >120 : borne d'audit, pas une règle légale")
        self.rule("AGE_MOINS18", SMALL_FILES[0], g.Age.lt(18), "Âge inférieur à 18 ans : vérification de cohorte, pas conclusion juridique", "Modérée")
        self.rule("REVENU_POSITIF", SMALL_FILES[0], g.MonthlyIncome.le(0), "Salaire nul ou négatif")
        self.rule("CONTRAT_QUOTIDIEN", SMALL_FILES[0], g.StandardHours.le(0) | g.StandardHours.gt(24), "Heures contractuelles hors ]0,24]")
        self.rule("ANCIENNETE_EXPERIENCE", SMALL_FILES[0], g.YearsAtCompany.gt(g.TotalWorkingYears), "Ancienneté supérieure à l'expérience déclarée : périmètres à vérifier")
        self.rule("MANAGER_ANCIENNETE", SMALL_FILES[0], g.YearsWithCurrManager.gt(g.YearsAtCompany), "Durée avec manager supérieure à l'ancienneté")
        self.rule("PROMOTION_ANCIENNETE", SMALL_FILES[0], g.YearsSinceLastPromotion.gt(g.YearsAtCompany), "Temps depuis événement de carrière supérieur à l'ancienneté, sous hypothèse d'événement interne")
        self.rule("EXPERIENCE_AGE", SMALL_FILES[0], g.TotalWorkingYears.gt(g.Age), "Expérience supérieure à l'âge")
        self.rule("ANCIENNETE_AGE", SMALL_FILES[0], g.YearsAtCompany.gt(g.Age), "Ancienneté supérieure à l'âge")
        self.rule("EXPERIENCE_AVANT18", SMALL_FILES[0], g.TotalWorkingYears.gt(g.Age - 18),
                  "Expérience impliquant un début avant 18 ans selon années entières ; pas une erreur démontrée", "Faible",
                  "Conserver ; demander la définition de l'expérience et ne pas imposer arbitrairement un début à 18 ans", "signal exploratoire")
        self.rule("OVER18_STRICT", SMALL_FILES[0], g.Over18.eq("Y") & g.Age.le(18),
                  "Over18=Y avec Age<=18 : ambiguïté >18 ou >=18", "Modérée",
                  "Clarifier la convention ; ne pas changer Age ou Over18 sans preuve", "ambiguïté sémantique")
        self.save("controles_metier", pd.DataFrame(self.rule_records))
        self.save("observations_signalees_regles", pd.DataFrame(self.violations, columns=["regle", "fichier", "EmployeeID"]))
        constants = []
        for filename in SMALL_FILES:
            for c in self.tables[filename]:
                if self.tables[filename][c].nunique(dropna=False) == 1:
                    value = str(self.tables[filename][c].iloc[0])
                    constants.append({"fichier": filename, "variable": c, "valeur": value, "lignes": len(self.tables[filename])})
                    self.finding("C_" + c, filename, len(self.tables[filename]), "salariés portant la constante", "Faible",
                                 f"{c} constante à {value}", "Aucun pouvoir discriminant dans cet échantillon",
                                 "Conserver pour traçabilité ; écarter des prédicteurs plus tard",
                                 "Ne rien supprimer ici ; garder StandardHours comme référence contractuelle", len(self.tables[filename]))
        self.save("constantes", pd.DataFrame(constants))
        self.finding("S_PROMOTION", SMALL_FILES[0], len(g), "lignes dont la variable est sémantiquement ambiguë", "Élevée (interprétation)",
                     "YearsSinceLastPromotion : promotion selon le nom, augmentation individuelle selon CESI",
                     "Recommandation RH fondée sur un sens éventuellement faux", "Clarification CESI ; garder les deux interprétations en réserve",
                     "Conserver le nom et l'ambiguïté ; ne pas renommer en augmentation ou promotion résolue", len(g))
        self.finding("S_FORMATION", SMALL_FILES[0], len(g), "lignes dont l'unité reste à confirmer", "Modérée",
                     "TrainingTimesLastYear : nom en occurrences, unité annoncée en jours", "Confusion de quantité de formation",
                     "Documenter l'unité annoncée et demander confirmation", "Retenir jours selon CESI avec réserve explicite", len(g))
        self.finding("S_PERFORMANCE", "manager_survey_data.csv", len(self.tables[SMALL_FILES[1]]), "évaluations dans la distribution observée", "Modérée",
                     "PerformanceRating contient seulement 3 et 4 ; 1 et 2 autorisés mais non observés", "Variabilité limitée et possible biais d'évaluation",
                     "Vérifier le générateur et le processus d'évaluation", "Conserver ; ne pas inventer de scores 1 ou 2", len(g))
        self.finding("S_DEPARTMENT", SMALL_FILES[0], len(g), "lignes de la colonne non définie dans l'énoncé", "Faible",
                     "Department présent mais absent du dictionnaire RH transmis", "Définition fondée sur le nom et les modalités, pas une spécification complète",
                     "Demander un référentiel", "Documenter la définition inférée et les catégories observées", len(g))
        return self.outputs["controles_metier"]

    def outliers(self):
        rows = []
        g = self.tables[SMALL_FILES[0]]
        for variable in IQR_COLUMNS:
            record = {"fichier": SMALL_FILES[0], "variable": variable, **iqr_summary(g[variable])}
            rows.append(record)
            if record["atypiques"]:
                self.finding("IQR_" + variable, SMALL_FILES[0], record["atypiques"], "valeurs / salariés de cette colonne", "À examiner, pas erreur avérée",
                             f"{variable} : valeurs au-delà des bornes Q1−1,5×IQR et Q3+1,5×IQR",
                             "Sensibilité de certains modèles à l'échelle et aux queues de distribution",
                             "Conserver ; transformation future ; méthode robuste ; vérification source",
                             "Aucune suppression ou winsorisation automatique ; interpréter avec l'unité et le contexte", record["n"])
        self.save("atypiques_iqr", pd.DataFrame(rows))
        fig, axes = plt.subplots(5, 2, figsize=(13, 15))
        for ax, variable in zip(axes.flat, IQR_COLUMNS):
            sns.boxplot(x=g[variable], ax=ax, color="#83b0cc", whis=1.5)
            ax.set_title(variable)
            ax.set_xlabel("INR/mois selon CESI" if variable == "MonthlyIncome" else variable)
        fig.suptitle("Boxplots — valeurs atypiques ≠ erreurs ; échelles propres à chaque variable", y=1.01)
        fig.tight_layout()
        self.figure("boxplots_rh_iqr", fig)
        return self.outputs["atypiques_iqr"]

    def time_audit(self):
        g = self.tables[SMALL_FILES[0]]
        ids = g.EmployeeID
        tables = {name: self.tables[name].set_index("Unnamed: 0").reindex(ids) for name in TIME_FILES}
        first, last = tables[TIME_FILES[0]], tables[TIME_FILES[1]]
        assert first.columns.equals(last.columns), "Les dates entrée/sortie doivent être appariées explicitement"
        dates = pd.to_datetime(first.columns, format="%Y-%m-%d", errors="coerce")
        assert dates.notna().all(), "Date d'en-tête invalide : examiner les sources"
        parsed = {}
        temporal = []
        for filename, table in tables.items():
            ts = table.apply(lambda s: pd.to_datetime(s, format="%Y-%m-%d %H:%M:%S", errors="coerce", exact=True))
            bad_parse = table.notna() & ts.isna()
            bad_format = table.apply(lambda s: s.notna() & ~s.str.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", na=False))
            date_mismatch = pd.DataFrame({c: ts[c].notna() & ts[c].dt.normalize().ne(pd.Timestamp(c)) for c in ts}, index=ts.index)
            temporal.append({"fichier": filename, "dates": len(dates), "dates_entete_invalides": int(dates.isna().sum()),
                             "dates_entete_repetees": int(dates.duplicated().sum()), "dates_non_2015": int((dates.year != 2015).sum()),
                             "dates_weekend": int((dates.day_of_week >= 5).sum()),
                             "colonnes_hors_ordre_chronologique": not dates.is_monotonic_increasing,
                             "horodatages_invalides": int(bad_parse.sum().sum()),
                             "formats_horodatages_non_conformes": int(bad_format.sum().sum()),
                             "dates_horodatage_differentes_colonne": int(date_mismatch.sum().sum()),
                             "journees_entierement_vides": int(table.isna().all().sum()),
                             "salaries_sans_aucun_badgeage": int(table.isna().all(axis=1).sum())})
            parsed[filename] = ts
            # Statistiques temporelles par date : valeurs interprétables même
            # lorsque describe() ne voit qu'une colonne de chaînes.
            seconds = ts.apply(lambda s: s.dt.hour * 3600 + s.dt.minute * 60 + s.dt.second)
            stats = seconds.describe().T.rename_axis("date").reset_index()
            stats["unite"] = "secondes depuis minuit ; pas un fuseau horaire"
            self.save(Path(filename).stem + "_statistiques_heures", stats)
            for mask, label in [(bad_parse, "horodatage non convertible"), (bad_format, "format non conforme"), (date_mismatch, "date différente de la colonne")]:
                if mask.to_numpy().any():
                    self.finding("T_" + Path(filename).stem + "_" + label, filename, int(mask.sum().sum()), "cellules", "Élevée",
                                 label, "Appariement temporel invalide", "Vérifier la source ; isoler les cas",
                                 "Ne pas corriger automatiquement", table.size)
        entry, exit_ = parsed[TIME_FILES[0]], parsed[TIME_FILES[1]]
        entry_only = first.notna() & last.isna()
        exit_only = first.isna() & last.notna()
        both_missing = first.isna() & last.isna()
        seconds = (exit_ - entry).apply(lambda s: s.dt.total_seconds())
        durations = seconds / 3600
        negative = durations.lt(0)
        over24 = durations.gt(24)
        previous_exit = exit_.ffill(axis=1).shift(1, axis=1)
        overlap = entry.notna() & previous_exit.notna() & entry.lt(previous_exit)
        day_rows = []
        for c in first:
            day_rows.append({"date": c, "entrees_manquantes": int(first[c].isna().sum()),
                             "sorties_manquantes": int(last[c].isna().sum()), "paires_absentes": int(both_missing[c].sum()),
                             "entrees_sans_sortie": int(entry_only[c].sum()), "sorties_sans_entree": int(exit_only[c].sum()),
                             "paires_valides": int(durations[c].count()), "amplitude_moyenne_heures": durations[c].mean(),
                             "jour_entierement_vide": bool(both_missing[c].all())})
        daily = self.save("badgeages_par_date", pd.DataFrame(day_rows))
        self.save("badgeages_controles_temporaux", pd.DataFrame(temporal))
        full_empty_dates = daily.loc[daily.jour_entierement_vide, "date"].tolist()
        weekday_expected = pd.bdate_range("2015-01-01", "2015-12-31")
        employee = pd.DataFrame({"EmployeeID": ids.to_numpy(), "paires_valides": durations.count(axis=1).to_numpy(),
                                 "paires_absentes": both_missing.sum(axis=1).to_numpy(),
                                 "amplitude_moyenne_heures_audit": durations.mean(axis=1).to_numpy(),
                                 "amplitude_mediane_heures_audit": durations.median(axis=1).to_numpy()})
        self.save("badgeages_par_salarie_audit", employee)
        self.save("badgeages_distributions_salaries", employee.drop(columns="EmployeeID").describe().T.rename_axis("mesure").reset_index())
        flat = pd.Series(durations.to_numpy().ravel()).dropna()
        duration_iqr = iqr_summary(flat)
        self.save("badgeages_amplitudes_iqr", pd.DataFrame([{"unite": "heures de présence par paire valide", **duration_iqr}]))
        self.summary["time"] = {
            "dates": len(dates), "dates_start": first.columns[0], "dates_end": first.columns[-1],
            "missing_weekday_columns": [x.strftime("%Y-%m-%d") for x in weekday_expected.difference(dates)],
            "weekend_dates": int((dates.day_of_week >= 5).sum()), "all_empty_dates": full_empty_dates,
            "cells_per_file_excluding_id": first.size, "missing_per_file": int(first.isna().sum().sum()),
            "missing_percentage_per_file": float(100 * first.isna().to_numpy().mean()),
            "missing_pairs_calendar_empty_dates": len(full_empty_dates) * len(first),
            "missing_pairs_other_dates": int(both_missing.sum().sum()) - len(full_empty_dates) * len(first),
            "entry_without_exit": int(entry_only.sum().sum()), "exit_without_entry": int(exit_only.sum().sum()),
            "unparseable_timestamps": sum(x["horodatages_invalides"] for x in temporal),
            "nonconforming_timestamp_format": sum(x["formats_horodatages_non_conformes"] for x in temporal),
            "timestamp_date_mismatch": sum(x["dates_horodatage_differentes_colonne"] for x in temporal),
            "negative_durations": int(negative.sum().sum()), "zero_durations": int(durations.eq(0).sum().sum()),
            "over24_durations": int(over24.sum().sum()), "overlaps_previous_valid_day": int(overlap.sum().sum()),
            "valid_pairs": len(flat), "duration_hours_describe": flat.describe().to_dict(),
            "duration_iqr": duration_iqr, "entry_exit_missing_masks_identical": bool(first.isna().equals(last.isna())),
        }
        # Corrélations de manque sur toutes les dates : les colonnes constantes
        # sont exclues uniquement du calcul (variance nulle), pas des sources.
        varying = first.isna().columns[first.isna().nunique().gt(1)]
        corr = first[varying].isna().astype(int).corr()
        self.save("badgeages_correlation_manquants_dates", corr.rename_axis("date").reset_index())
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(corr, ax=ax, cmap="coolwarm", vmin=-1, vmax=1, center=0, xticklabels=25, yticklabels=25,
                    cbar_kws={"label": "Corrélation des indicatrices de manque"})
        ax.set_title("Manquants par date — entrée et sortie identiques ; 12 dates constantes exclues")
        self.figure("badgeages_correlation_manquants_dates", fig)
        fig, ax = plt.subplots(figsize=(14, 4))
        ax.plot(pd.to_datetime(daily.date), 100 * daily.entrees_manquantes / len(first), color="#346a91")
        ax.set(title="Badgeages manquants par date — entrées et sorties concordantes", ylabel="% des salariés", xlabel="Date de 2015")
        ax.grid(alpha=.2)
        self.figure("badgeages_manquants_calendrier", fig)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].hist(flat, bins=60, color="#346a91")
        axes[0].set(title="Toutes les paires valides", xlabel="Amplitude de présence (heures)", ylabel="Paires salarié-date")
        sns.boxplot(x=flat, ax=axes[1], color="#83b0cc")
        axes[1].set(title="IQR descriptif ; pas d'erreur prouvée", xlabel="Amplitude de présence (heures)")
        self.figure("badgeages_amplitudes", fig)
        # Vérifier si les répétitions RH sont aussi des duplications temporelles.
        h_entry = pd.util.hash_pandas_object(first, index=False)
        h_exit = pd.util.hash_pandas_object(last, index=False)
        h_missing = pd.util.hash_pandas_object(first.isna(), index=False)
        h_duration = pd.util.hash_pandas_object(seconds, index=False)
        hashes = pd.DataFrame({"EmployeeID": ids.to_numpy(), "entrees": h_entry.to_numpy(), "sorties": h_exit.to_numpy(),
                               "masque_manque": h_missing.to_numpy(), "amplitudes_secondes": h_duration.to_numpy()}).merge(self.group_mapping, on="EmployeeID", validate="one_to_one")
        repetition = hashes.groupby("groupe_audit")[["entrees", "sorties", "masque_manque", "amplitudes_secondes"]].nunique().rename_axis("groupe_audit").reset_index()
        self.save("repetitions_badgeages_dans_groupes_rh", repetition)
        self.summary["profiles"]["groups_with_identical_entry_rows_hash_screen"] = int(repetition.entrees.eq(1).sum())
        self.summary["profiles"]["groups_with_identical_exit_rows_hash_screen"] = int(repetition.sorties.eq(1).sum())
        self.summary["profiles"]["groups_with_identical_missing_masks_hash_screen"] = int(repetition.masque_manque.eq(1).sum())
        self.summary["profiles"]["groups_with_identical_duration_rows_hash_screen"] = int(repetition.amplitudes_secondes.eq(1).sum())
        self.summary["profiles"]["badge_hash_note"] = "Empreintes pandas pour diagnostic ; pas une preuve cryptographique d'identité"
        self.finding("B_CALENDRIER", "in_time.csv et out_time.csv", len(full_empty_dates), "dates entièrement vides dans les deux fichiers", "Modérée",
                     "Journées sans aucun badgeage", "Absence structurelle/calendaire possible ; faux taux d'absence si comptées sans distinction",
                     "Calendrier métier ; isoler les dates globalement vides ; conserver les sources",
                     "Conserver ; demander le calendrier d'ouverture, sans affirmer qu'il s'agit de jours fériés", len(dates))
        self.finding("B_AUTRES_MANQUANTS", "in_time.csv et out_time.csv", self.summary["time"]["missing_pairs_other_dates"],
                     "paires salarié-date absentes hors dates globalement vides", "Modérée",
                     "Absences de paires hors journées entièrement vides", "Cause inconnue : congé, déplacement, non-présence, problème technique ou génération",
                     "Conserver NA ; calendrier/justificatifs métier ; indicateurs futurs avec prudence",
                     "Ne pas remplacer par zéro heure et ne pas qualifier d'absence injustifiée", len(first) * (len(dates)-len(full_empty_dates)))
        self.finding("B_ENTETE", "in_time.csv et out_time.csv", 2, "en-têtes d'identifiant vides", "Faible",
                     "pandas attribue automatiquement Unnamed: 0 à la première colonne", "Jointure incorrecte si ce nom est ignoré",
                     "Renommage explicite ultérieur, conservant la trace du nom brut", "Ne pas renommer les sources ; définir une règle de lecture future", 2)
        if duration_iqr["atypiques"]:
            self.finding("B_IQR", "in_time.csv et out_time.csv", duration_iqr["atypiques"], "paires salarié-date atypiques selon IQR", "À examiner, pas erreur avérée",
                         "Amplitudes de présence au-delà des bornes IQR", "Présence longue possible ; ne mesure ni pauses ni productivité",
                         "Vérifier le contexte ; conserver ; analyses robustes", "Aucune troncature automatique", len(flat))
        self.duration_audit = durations
        return daily

    def finalize(self):
        assert self.before == self.raw_hashes(), "Une source a changé pendant l'audit"
        self.summary["raw_files_unchanged"] = True
        self.summary["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        self.save("registre_anomalies", pd.DataFrame(self.findings))
        target = self.tables[SMALL_FILES[0]].Attrition.value_counts(dropna=False)
        self.save("distribution_cible_audit", target.rename_axis("Attrition").rename("effectif").reset_index())
        self.summary["target"] = {str(k): int(v) for k, v in target.items()}
        (self.metrics / "synthese_audit.json").write_text(json.dumps(self.summary, ensure_ascii=False, indent=2, default=json_default)+"\n", encoding="utf-8")
        self.write_report()
        return self.outputs["registre_anomalies"]

    def write_report(self):
        p, t = self.summary["profiles"], self.summary["time"]
        structure = self.outputs["structure_fichiers"]
        anomalies = self.outputs["registre_anomalies"]
        rules = self.outputs["controles_metier"]
        lines = ["# Rapport d'audit — HumanForYou", "", f"Audit terminé à {self.summary['finished_at_utc']} (horodatage UTC réel). Aucun nettoyage, aucune imputation définitive, aucune suppression et aucun entraînement.", "",
                 "Les chiffres sont générés à partir des fichiers locaux fournis et confirmés CESI par l'utilisateur. Les contrôles SHA-256 avant/après garantissent leur intégrité pendant l'audit. Le sujet reste disponible sous la forme du texte transmis, pas d'un nouveau téléchargement authentifié.", "",
                 "## 1. Structure et couverture", "", md_table(structure), "",
                 "Les 555 occurrences de colonnes sont décrites dans `DICTIONNAIRE_DONNEES.html` et `../results/metrics/audit/dictionnaire_complet.csv`. Les en-têtes des badgeages sont vides pour l'identifiant ; pandas leur attribue `Unnamed: 0`. Les 522 colonnes-dates sont décrites individuellement. Les types informatiques proviennent de la lecture, les types statistiques du sens métier.", "",
                 "Chaque fichier dispose d'un `*_info.txt`, `*_head.csv`, `*_describe.csv` et `*_value_counts.csv.gz`. Ces derniers contiennent toutes les valeurs uniques avec leurs fréquences, y compris la catégorie manquante ; aucun échantillonnage du calcul n'est pratiqué. Le notebook limite seulement certains affichages de haute cardinalité et renvoie aux exports complets.", "",
                 "## 2. Identifiants et profils répétés", "", md_table(self.outputs["identifiants"]), "",
                 "Les vingt comparaisons orientées d'identifiants entre paires de fichiers sont exportées dans `identifiants_inter_fichiers.csv`. Les doublons complets incluent l'identifiant ; les profils sans identifiant sont comptés séparément. Un doublon excédentaire compte seulement les occurrences au-delà de la première ; les lignes participantes comptent aussi la première.", "",
                 f"La jointure de diagnostic des trois tables RH/enquêtes, en mémoire et validée un-à-un, contient {p['merged_rows']} lignes et {p['merged_columns']} colonnes. Sans identifiant ni cible : **{p['strict_feature_profiles']} profils stricts**, **{p['strict_feature_duplicate_excess']} occurrences excédentaires** et **{p['strict_feature_rows_in_repeated_profiles']} salariés dans des profils strictement répétés**. Les manquants sont comparés comme motifs de manque, pas imputés.", "",
                 f"Le noyau des caractéristiques intégralement renseignées, construit sans la cible, donne **{p['core_groups']} groupes**, avec les tailles {p['core_group_sizes']}. Champs exclus du noyau parce qu'incomplets : {', '.join(p['excluded_incomplete_features'])}. Il y a **{p['core_groups_with_observed_feature_conflicts']} groupe(s)** avec des valeurs renseignées divergentes parmi les autres champs et **{p['core_groups_with_missingness_differences']} groupe(s)** dont les motifs de manque diffèrent. La cible a été vérifiée seulement après construction : {p['core_groups_with_target_conflicts']} groupe(s) avec des cibles différentes.", "",
                 f"La recherche exhaustive de noyaux distincts différant sur au plus un champ trouve **{p['distinct_core_pairs_hamming_le_1']} paire(s)**. Cette distance de Hamming compte des champs différents ; elle ne prouve pas que tous les profils numériquement proches ont été trouvés et ne mesure pas une distance salariale ou d'âge. L'examen des différences de manque au sein des noyaux traite les profils presque identiques pertinents ici.", "",
                 "La comparaison complémentaire des badgeages au sein des groupes RH donne :", "",
                 f"- {p['groups_with_identical_entry_rows_hash_screen']} groupes à empreinte de lignes d'entrée identique ; {p['groups_with_identical_exit_rows_hash_screen']} pour les sorties.",
                 f"- {p['groups_with_identical_missing_masks_hash_screen']} groupes à empreinte de masque de manque identique ; {p['groups_with_identical_duration_rows_hash_screen']} à empreinte d'amplitudes identique.",
                 "Ces empreintes pandas servent au diagnostic et ne sont pas des preuves cryptographiques. Des badgeages différents ne rendent pas indépendants des profils RH clonés. Ne supprimer aucun salarié distinct automatiquement.", "",
                 "### Risque de fuite", "", md_table(self.outputs["risque_fuite_theorique"].drop(columns="hypothese")), "",
                 "Pour un groupe de taille k et une affectation indépendante au test de probabilité t, la probabilité de partage est `1 − t^k − (1−t)^k`. Pour une ligne déjà au test, la probabilité qu'au moins un autre membre soit dans l'apprentissage est `1 − t^(k−1)`. À 20 % de test et k=3, ces valeurs sont 48 % et 96 %. Ce sont des calculs théoriques illustratifs, pas des performances et pas un découpage réellement effectué ; l'affectation indépendante approxime un split de taille fixée. Recommandation : futurs découpages par groupes, définition figée sans cible, et examen de la dépendance des observations.", "",
                 "## 3. Valeurs manquantes", "", md_table(self.outputs["structure_colonnes"].query("manquants > 0 and fichier not in @TIME_FILES")[["fichier", "variable", "manquants", "pourcentage_manquant", "representations_manquantes_brutes"]]), "",
                 f"Au total dans les tables RH/enquêtes : **{self.summary['missing_hr']['cells']} cellules**, **{self.summary['missing_hr']['employees']} salariés** et **{self.summary['missing_hr']['employees_with_multiple_missing']} salarié(s)** avec plusieurs champs manquants. Les représentations lexicales sont contrôlées avec une seconde lecture sans reconnaissance de NA (`representations_manquantes.csv`). Les indicatrices de manque, leurs corrélations phi, cooccurrences, motifs et taux par variables observées sont exportés. Les tableaux de taux sont descriptifs : peu de manquants et profils répliqués, donc aucune p-value naïve fondée sur l'indépendance de 4 410 personnes.", "",
                 "MCAR signifie que la probabilité de manque ne dépend pas des valeurs observées ou non observées. MAR suppose qu'une dépendance aux valeurs observées suffit à expliquer cette probabilité, conditionnellement à ces valeurs. MNAR laisse une dépendance aux valeurs non observées après conditionnement. Une corrélation de manque ou son absence ne permet pas de choisir avec certitude le mécanisme. Pour les enquêtes volontaires, non-réponse aléatoire, conditions d'organisation observables ou autocensure liée à la satisfaction non observée sont des hypothèses possibles, pas des faits. Pour l'expérience, une omission de saisie ou un processus lié au parcours sont possibles, sans preuve. L'absence simultanée de toutes les personnes à certaines dates suggère une structure calendaire à vérifier ; elle n'établit ni un congé ni un jour férié.", "",
                 "Les matrices Missingno utilisent toutes les lignes. Les graphiques temporels montrent toutes les dates avec des repères mensuels pour rester lisibles. Les colonnes toujours pleines ou toujours vides n'ont pas de corrélation de manque définie ; elles sont exclues seulement de ces calculs, pas des fichiers. Entrées et sorties ont des masques identiques ; la corrélation de manque entre dates est donc présentée une fois, pour les deux.", "",
                 "## 4. Règles métier et atypiques", "",
                 f"{len(rules)} règles de format, domaine ou plausibilité sont détaillées dans `controles_metier.csv`. {int(rules.observations_affectees.eq(0).sum())} ne signalent aucune observation ; les autres sont présentées ci-dessous et dans le registre. Les bornes de plausibilité sont des conventions d'audit, pas des seuils juridiques. Les domaines seulement observés ne sont pas présentés comme des référentiels autorisés.", "",
                 md_table(rules.loc[rules.observations_affectees.gt(0), ["regle", "description", "observations_affectees", "nature"]]), "",
                 "L'ambiguïté `YearsSinceLastPromotion` est conservée : dernière augmentation individuelle dans l'énoncé, promotion dans le nom. Le salaire reste en INR/mois selon CESI sans conversion arbitraire. `TrainingTimesLastYear` reste défini en jours selon CESI avec réserve. `YearsWithCurrManager` correspond au nom raccourci réellement présent ; `Department` n'est pas défini dans la liste RH du texte transmis.", "",
                 "Pour chaque variable quantitative retenue, Q1 et Q3 sont les quantiles à 25 % et 75 %, calculés par interpolation linéaire pandas. `IQR = Q3 − Q1`. On signale les valeurs strictement hors `[Q1 − 1,5×IQR ; Q3 + 1,5×IQR]`. Ce sont des signaux de distribution, pas une preuve d'erreur. Les scores ordinaux et identifiants ne sont pas soumis à un automatisme IQR ; leurs codes ne sont pas des distances quantitatives fiables. Les boxplots utilisent les mêmes bornes ; les moustaches atteignent les valeurs observées dans ces bornes.", "",
                 md_table(self.outputs["atypiques_iqr"].round(3)), "",
                 "## 5. Badgeages", "",
                 f"Chaque fichier contient {len(g := self.tables[SMALL_FILES[0]])} identifiants et **{t['dates']} dates**, du {t['dates_start']} au {t['dates_end']}. Toutes les colonnes correspondent aux jours lundi-vendredi de l'année 2015 ; dates de week-end : {t['weekend_dates']}, jours lundi-vendredi manquants dans les en-têtes : {len(t['missing_weekday_columns'])}. Cela décrit la grille des fichiers, sans présumer du calendrier réel de travail.", "",
                 "Dates entièrement vides dans les deux fichiers : " + ", ".join(t["all_empty_dates"]) + ".", "",
                 f"Chaque fichier comporte **{t['missing_per_file']} cellules manquantes sur {t['cells_per_file_excluding_id']}**, soit **{t['missing_percentage_per_file']:.4f} %** hors identifiant. Les deux fichiers ont des masques de manque identiques. Les dates entièrement vides expliquent {t['missing_pairs_calendar_empty_dates']} paires salarié-date absentes ; les autres dates en expliquent {t['missing_pairs_other_dates']}. Ce sont des paires, pas des jours d'absence prouvés. Ne pas additionner les deux fichiers comme deux ensembles de journées distinctes.", "",
                 f"Entrées sans sortie : **{t['entry_without_exit']}** ; sorties sans entrée : **{t['exit_without_entry']}** ; horodatages non convertibles : **{t['unparseable_timestamps']}** ; formats non conformes : **{t['nonconforming_timestamp_format']}** ; désaccord entre date et colonne : **{t['timestamp_date_mismatch']}** ; durées négatives : **{t['negative_durations']}** ; durées nulles : **{t['zero_durations']}** ; durées >24 h : **{t['over24_durations']}** ; chevauchements avec la sortie du précédent jour renseigné : **{t['overlaps_previous_valid_day']}**.", "",
                 f"Les **{t['valid_pairs']} paires valides** donnent une amplitude moyenne de **{t['duration_hours_describe']['mean']:.4f} h**, un minimum de **{t['duration_hours_describe']['min']:.4f} h** et un maximum de **{t['duration_hours_describe']['max']:.4f} h**. Le signal IQR concerne **{t['duration_iqr']['atypiques']} paires**. L'amplitude sortie−entrée ne mesure pas le travail effectif, les pauses, la productivité ou les heures supplémentaires rémunérées. Aucun fuseau n'est fourni ; aucun fuseau du PC n'est appliqué.", "",
                 "## 6. Registre complet des anomalies et recommandations", "",
                 "Les comptes portent sur des unités différentes et se recouvrent : ne pas les additionner pour obtenir un nombre global de salariés affectés. « Critique » décrit le risque pour la validation, pas une certitude de donnée erronée. Les ambiguïtés de dictionnaire concernent toutes les lignes de la variable mais ne sont pas des erreurs individuelles prouvées.", ""]
        for finding in anomalies.to_dict("records"):
            lines += [f"### {finding['id']} — {finding['description']}", "",
                      f"- Fichier : {finding['fichier']}.",
                      f"- Compte réel : **{finding['nombre']} {finding['unite_comptee']}** ; dénominateur : {finding['denominateur']}.",
                      f"- Gravité : {finding['gravite']}.", f"- Impact : {finding['impact']}.",
                      f"- Méthodes possibles : {finding['methodes_possibles']}.",
                      f"- Recommandation : {finding['recommandation']}.", ""]
        lines += ["## 7. Contrôles de livraison et arrêt", "",
                  "Empreintes avant/après identiques pour les six fichiers bruts. Aucune imputation, suppression, réécriture des originaux, sélection de variables, séparation ou modélisation n'est effectuée. Les tables jointes et conversions de dates servent uniquement à l'audit en mémoire. Les sorties par salarié restent locales et ignorées par Git. Le protocole de test final devra déclarer l'audit global et l'exploration antérieure déjà réalisés.", "",
                  "Le notebook `../notebooks/01_Audit_Donnees.ipynb` expose les étapes et les explications ; `ETAPE_03_PEDAGOGIE.md` détaille le code, les limites et les questions du jury. La vérification exécutée est consignée dans `verification_etape_03.json`.", "",
                  "## Références", "",
                  "- [pandas : describe](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.describe.html) : statistiques et limites selon les types.",
                  "- [Missingno, documentation du projet](https://github.com/ResidentMario/missingno) : matrices et corrélations de manque.",
                  "- [NIST : valeurs atypiques et boxplots](https://www.itl.nist.gov/div898/handbook/prc/section1/prc16.htm) : quartiles et bornes IQR.",
                  "- [S. van Buuren : MCAR, MAR, MNAR](https://stefvanbuuren.name/fimd/sec-MCAR.html) : mécanismes de manque, hypothèses et limites.",
                  "- [scikit-learn : fuites de données](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage) : séparation entre apprentissage et évaluation.",
                  "Consultées le 3 décembre 2026. Les annotations figurent dans la bibliographie du projet."]
        (self.root / "docs" / "RAPPORT_AUDIT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def run_audit(root=ROOT):
    started = time.monotonic()
    audit = Audit(root)
    for name in ("structure", "identifiers_and_profiles", "missingness", "business_rules", "outliers", "time_audit"):
        print(f"AUDIT {name}", flush=True)
        getattr(audit, name)()
    audit.summary["duration_seconds"] = round(time.monotonic() - started, 2)
    audit.finalize()
    print("Audit terminé ; données brutes inchangées.", flush=True)
    return audit


if __name__ == "__main__":
    run_audit()
