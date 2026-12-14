"""Nettoyage structurel déterministe, sans apprentissage ni imputation.

Les CSV intermédiaires sont accompagnés d'un schéma : CSV seul ne conserve
ni les types pandas ni les distinctions entre identifiant et quantité.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from audit_data import iqr_summary, md_table, IQR_COLUMNS
from load_data import CSV_FILES, load_raw_tables

ROOT = Path(__file__).resolve().parents[1]
MISSING_TOKENS = {"", "NA"}  # NA attesté ; vide accepté, jamais une catégorie inventée.
CONTINUOUS = {"distance_from_home", "monthly_income", "percent_salary_hike", "standard_hours"}
INTEGERS = {"age", "education", "employee_count", "job_level", "num_companies_worked", "stock_option_level",
            "total_working_years", "training_times_last_year", "years_at_company", "years_since_last_promotion",
            "years_with_current_manager", "job_involvement", "performance_rating", "environment_satisfaction",
            "job_satisfaction", "work_life_balance"}
SCORES = {"job_involvement", "performance_rating", "environment_satisfaction", "job_satisfaction", "work_life_balance"}
TEXT_DOMAINS = {"attrition": {"No", "Yes"}, "business_travel": {"Non-Travel", "Travel_Rarely", "Travel_Frequently"},
                "marital_status": {"Single", "Married", "Divorced"}}


def canonical_name(name: str) -> str:
    """Conserver les dates comme labels ; harmoniser explicitement les alias."""
    name = str(name).strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", name):
        pd.to_datetime(name, format="%Y-%m-%d", errors="raise")
        return name
    if name in {"", "Unnamed: 0", "EmployeeID", "EmployeeId", "employee_id"}:
        return "employee_id"
    if name in {"YearsWithCurrManager", "YearsWithCurrentManager", "years_with_curr_manager", "years_with_current_manager"}:
        return "years_with_current_manager"
    if name in {"Over18", "over18", "over_18"}:
        return "over_18"
    name = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def resolve_duplicates(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Supprimer uniquement des lignes entièrement identiques, clé incluse.

    Une même clé avec deux versions différentes bloque l'export : on ne choisit
    ni le premier ni le mode sans justification. L'entrée n'est jamais modifiée.
    """
    if frame.employee_id.isna().any():
        raise ValueError("Identifiant manquant : résolution nécessaire avant export, aucune ligne supprimée")
    duplicate = frame.duplicated(keep="first")
    removed = pd.DataFrame({"ligne_source_1_base": frame.index[duplicate] + 2,
                            "employee_id": frame.loc[duplicate, "employee_id"].to_numpy(),
                            "motif": "Ligne entièrement identique, identifiant compris ; première occurrence conservée"})
    result = frame.loc[~duplicate].copy()
    if result.employee_id.duplicated().any():
        conflicts = result.loc[result.employee_id.duplicated(keep=False), "employee_id"].unique().tolist()
        raise ValueError(f"Identifiants contradictoires : {conflicts[:10]}. Export bloqué ; vérifier la source.")
    return result.reset_index(drop=True), removed


def clean_table(raw: pd.DataFrame, filename: str) -> tuple[pd.DataFrame, list, pd.DataFrame, pd.DataFrame]:
    """Fonction testable sur une table brute de chaînes ; n'écrit aucun fichier."""
    names = {c: canonical_name(c) for c in raw}
    if len(set(names.values())) != len(names):
        raise ValueError("Collision de noms après harmonisation : aucun export")
    result = raw.rename(columns=names).copy(deep=True)
    events, invalid = [], []
    inverse = {new: old for old, new in names.items()}

    def log(column, operation, count, before, after, reason, code, limits):
        events.append({"fichier": filename, "colonne_source": inverse[column], "colonne_nettoyee": column,
                       "operation": operation, "observations_concernees": int(count),
                       "exemple_reel_avant": before, "exemple_reel_apres": after,
                       "probleme_initial": reason, "methodes_envisagees": "Conserver le brut ; conversion explicite et traçable",
                       "methode_retenue_et_justification": reason, "code_utilise": code, "limites_et_risques": limits})

    def invalidate(column, mask, reason):
        for index in result.index[mask.fillna(False)]:
            invalid.append({"fichier": filename, "ligne_source_1_base": int(index) + 2,
                            "employee_id": str(result.at[index, "employee_id"]), "variable": column,
                            "valeur_source": str(raw.at[index, inverse[column]]), "motif": reason,
                            "action": "Cellule marquée manquante ; salarié conservé"})

    for original, column in names.items():
        if original != column:
            log(column, "nom_colonne", len(raw), original, column,
                "Convention snake_case et clé commune ; dates ISO préservées", "canonical_name() + rename()",
                "Modification d'en-tête, pas de valeur ; sens promotion/augmentation non arbitré")
        source = result[column].astype("string")
        trimmed = source.str.strip()
        trim_mask = source.notna() & source.ne(trimmed)
        if trim_mask.any():
            index = trim_mask[trim_mask].index[0]
            before, after = repr(source.loc[index]), repr(trimmed.loc[index])
        else:
            before = after = "Aucun cas modifié observé"
        log(column, "espaces", trim_mask.sum(), before, after,
            "Retirer uniquement les espaces de bord, sans changer la casse ni fusionner des catégories",
            "Series.str.strip()", "Aucun rapprochement flou ; espaces internes conservés")
        missing = trimmed.isna() | trimmed.isin(MISSING_TOKENS)
        if missing.any():
            index = missing[missing].index[0]
            log(column, "representation_manquante", missing.sum(), repr(source.loc[index]),
                "pd.NA puis NaT pour les horodatages ; NA à l'export",
                "Reconnaître NA/vide sans attribuer de valeur métier", "mask(isin(MISSING_TOKENS), pd.NA)",
                "Représentation seule ; aucune estimation de moyenne, médiane ou mode")
        result[column] = trimmed.mask(missing, pd.NA)

    if "employee_id" not in result:
        raise ValueError("Clé employee_id absente")
    if (~result.employee_id.fillna("").str.fullmatch(r"[1-9]\d*")).any():
        raise ValueError("Clé manquante ou non conforme : export bloqué sans invention d'identifiant")

    for column in result:
        source = result[column].copy()
        valid_index = source.first_valid_index()
        before = f"{source.loc[valid_index]!r} (string)" if valid_index is not None else "NA (colonne entièrement manquante)"
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", column):
            parsed = pd.to_datetime(source, format="%Y-%m-%d %H:%M:%S", errors="coerce", exact=True)
            bad_format = source.notna() & ~source.str.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", na=False)
            bad = source.notna() & (parsed.isna() | bad_format | parsed.dt.normalize().ne(pd.Timestamp(column)))
            invalidate(column, bad, "Horodatage invalide, format non conforme ou date différente de l'en-tête")
            result[column] = parsed.mask(bad).astype("datetime64[ns]")
        elif column in CONTINUOUS | INTEGERS:
            parsed = pd.to_numeric(source, errors="coerce").astype("Float64")
            bad = source.notna() & (parsed.isna() | ~np.isfinite(parsed.fillna(0)))
            bad |= parsed.lt(0).fillna(False)
            if column in INTEGERS:
                bad |= parsed.mod(1).ne(0).fillna(False)
            if column == "age":
                bad |= parsed.le(0).fillna(False)
            if column == "monthly_income":
                bad |= parsed.le(0).fillna(False)
            if column == "standard_hours":
                bad |= (parsed.le(0) | parsed.gt(24)).fillna(False)
            if column in SCORES:
                bad |= (parsed.notna() & ~parsed.isin([1, 2, 3, 4]))
            if column in {"education", "job_level"}:
                bad |= (parsed.notna() & ~parsed.isin([1, 2, 3, 4, 5]))
            if column == "employee_count":
                bad |= (parsed.notna() & ~parsed.isin([0, 1]))
            invalidate(column, bad, "Nombre non convertible, non fini, négatif ou hors domaine certain")
            result[column] = parsed.mask(bad, pd.NA).astype("Int64" if column in INTEGERS else "Float64")
        elif column in TEXT_DOMAINS:
            bad = source.notna() & ~source.isin(TEXT_DOMAINS[column])
            invalidate(column, bad, "Modalité hors domaine explicite ; aucune cible ni catégorie inventée")
            result[column] = source.mask(bad, pd.NA).astype("string")
        if str(result[column].dtype) != "string":
            after = f"{result.loc[valid_index, column]!r} ({result[column].dtype})" if valid_index is not None else f"NA ({result[column].dtype})"
            log(column, "type", source.notna().sum(), before, after,
                "Type numérique nullable ou date explicite, sans remplir les manquants",
                "to_numeric()/to_datetime() puis astype(Int64/Float64/datetime64[ns])",
                "Les scores entiers restent ordinalement décrits dans le schéma ; fuseau non fourni")
    result, removed = resolve_duplicates(result)
    return result, events, removed, pd.DataFrame(invalid, columns=["fichier", "ligne_source_1_base", "employee_id", "variable", "valeur_source", "motif", "action"])


def load_intermediate(root: Path = ROOT) -> dict[str, pd.DataFrame]:
    """Relecture typée des exports ; aucun réajustement statistique."""
    folder = root / "data" / "intermediate"
    schema = json.loads((folder / "schema_nettoyage.json").read_text(encoding="utf-8"))
    tables = {}
    for filename, fields in schema["files"].items():
        table = pd.read_csv(folder / filename, dtype="string", keep_default_na=False, na_values=["NA"], encoding="utf-8-sig")
        for column, description in fields.items():
            dtype = description["dtype"]
            table[column] = (pd.to_datetime(table[column], format="%Y-%m-%d %H:%M:%S", errors="raise").astype(dtype)
                             if dtype.startswith("datetime") else table[column].astype(dtype))
        tables[filename] = table
    return tables


class Cleaning:
    """Orchestration, preuve avant/après, exports et rapport pédagogique."""

    def __init__(self, root=ROOT):
        self.root = root
        self.metrics = root / "results" / "metrics" / "nettoyage"
        self.figures = root / "results" / "figures" / "nettoyage"
        self.folder = root / "data" / "intermediate"
        for path in (self.metrics, self.figures, self.folder):
            path.mkdir(parents=True, exist_ok=True)
        self.audit = json.loads((root / "results" / "metrics" / "audit" / "synthese_audit.json").read_text(encoding="utf-8"))
        self.before_hashes = self.hashes()
        assert self.before_hashes == self.audit["source_sha256"], "Sources différentes de celles auditées : refaire l'audit"
        self.original = load_raw_tables(root)
        self.cleaned, self.events, self.removed, self.invalid = {}, [], [], []

    def hashes(self):
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (self.root / "data" / "raw").iterdir()
                if p.is_file() and p.name != ".gitkeep"}

    def save(self, name, frame):
        frame.to_csv(self.metrics / (name + ".csv"), index=False, encoding="utf-8-sig")
        return frame

    def transform(self):
        for name in CSV_FILES:
            raw = pd.read_csv(self.root / "data" / "raw" / name, dtype="string", keep_default_na=False, na_filter=False, encoding="utf-8-sig")
            table, events, removed, invalid = clean_table(raw, name)
            self.cleaned[name] = table
            self.events.extend(events)
            self.removed.extend({"fichier": name, **r} for r in removed.to_dict("records"))
            self.invalid.extend(invalid.to_dict("records"))
        self.save("journal_modifications", pd.DataFrame(self.events))
        self.save("suppressions", pd.DataFrame(self.removed, columns=["fichier", "ligne_source_1_base", "employee_id", "motif"]))
        self.save("cellules_invalides", pd.DataFrame(self.invalid, columns=["fichier", "ligne_source_1_base", "employee_id", "variable", "valeur_source", "motif", "action"]))
        return self.cleaned

    def compare(self):
        files, columns, categories = [], [], []
        for name, before in self.original.items():
            after = self.cleaned[name]
            files.append({"fichier": name, "lignes_avant": len(before), "lignes_apres": len(after),
                          "colonnes_avant": len(before.columns), "colonnes_apres": len(after.columns),
                          "salaries_avant": before.iloc[:, 0 if name in {"in_time.csv", "out_time.csv"} else list(before).index("EmployeeID")].nunique(),
                          "salaries_apres": after.employee_id.nunique(), "manquants_avant": int(before.isna().sum().sum()),
                          "manquants_apres": int(after.isna().sum().sum())})
            for old in before:
                new = canonical_name(old)
                first, last = before[old], after[new]
                # Les cinq fichiers courants n'ont aucun doublon ni correction.
                # Comparaison exacte des masques et valeurs métier observées.
                assert len(first) == len(last), "Une suppression impose une comparaison par identifiant avant publication"
                same_missing = first.isna().equals(last.isna())
                keep = first.notna() & last.notna()
                if new in CONTINUOUS | INTEGERS:
                    same_values = bool(np.array_equal(first[keep].to_numpy(dtype=float), last[keep].to_numpy(dtype=float)))
                elif str(last.dtype).startswith("datetime"):
                    same_values = bool(first[keep].astype("string").reset_index(drop=True).equals(last[keep].dt.strftime("%Y-%m-%d %H:%M:%S").astype("string").reset_index(drop=True)))
                else:
                    same_values = bool(first[keep].astype("string").reset_index(drop=True).equals(last[keep].astype("string").reset_index(drop=True)))
                    for value, count in last.value_counts(dropna=False).items():
                        categories.append({"fichier": name, "variable": new, "modalite": "NA" if pd.isna(value) else str(value),
                                           "effectif_apres": int(count), "effectif_avant": int(first.isna().sum()) if pd.isna(value) else int(first.astype("string").eq(str(value)).sum())})
                columns.append({"fichier": name, "nom_avant": old, "nom_apres": new, "type_avant_lecture_audit": str(first.dtype),
                                "type_apres": str(last.dtype), "manquants_avant": int(first.isna().sum()),
                                "manquants_apres": int(last.isna().sum()), "uniques_avant": first.nunique(), "uniques_apres": last.nunique(),
                                "meme_masque_manquant": same_missing, "memes_valeurs_metier_renseignees": same_values})
                assert same_missing and same_values, f"Changement de valeur inattendu pour la cohorte auditée : {name}/{old}"
            assert after.employee_id.is_unique and after.employee_id.notna().all()
        reference = set(self.cleaned["general_data.csv"].employee_id)
        assert all(set(frame.employee_id) == reference for frame in self.cleaned.values())
        self.comparison = self.save("comparaison_fichiers", pd.DataFrame(files))
        self.column_comparison = self.save("comparaison_colonnes", pd.DataFrame(columns))
        self.save("categories_avant_apres", pd.DataFrame(categories))
        return self.comparison

    def export(self):
        # Même arborescence et même forme large : pas de feature engineering.
        schema = {"schema_version": 1, "missing_csv": "NA", "timezone": "Non fourni ; horodatages naïfs conservés",
                  "notes": "Aucune imputation ; scores ordinaux stockés Int64, catégories nominales en string ; voir dictionnaire d'audit",
                  "files": {}}
        for name, table in self.cleaned.items():
            schema["files"][name] = {c: {"dtype": str(table[c].dtype),
                                          "ordinal": c in SCORES | {"education", "job_level", "stock_option_level", "business_travel"},
                                          "source_column": next(old for old in self.original[name] if canonical_name(old) == c)} for c in table}
            table.to_csv(self.folder / name, index=False, encoding="utf-8-sig", na_rep="NA", date_format="%Y-%m-%d %H:%M:%S")
        (self.folder / "schema_nettoyage.json").write_text(json.dumps(schema, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        reloaded = load_intermediate(self.root)
        for name in self.cleaned:
            pd.testing.assert_frame_equal(self.cleaned[name], reloaded[name], check_dtype=True, check_exact=True)
        manifest = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "source_sha256": self.before_hashes,
                    "audit_source": "results/metrics/audit/synthese_audit.json", "statistical_imputation": False,
                    "rows_deleted": len(self.removed), "invalid_cells_marked_missing": len(self.invalid),
                    "typed_roundtrip_passed": True,
                    "files": [{"path": (self.folder / name).relative_to(self.root).as_posix(),
                               "size_bytes": (self.folder / name).stat().st_size,
                               "sha256": hashlib.sha256((self.folder / name).read_bytes()).hexdigest(),
                               "rows": len(table), "columns": len(table.columns)} for name, table in self.cleaned.items()]}
        manifest["schema_sha256"] = hashlib.sha256((self.folder / "schema_nettoyage.json").read_bytes()).hexdigest()
        assert self.hashes() == self.before_hashes
        manifest["originals_unchanged"] = True
        (self.folder / "manifest_nettoyage.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        self.manifest = manifest
        return manifest

    def validate_relations(self):
        """Réappliquer les relations métier sans décider quel champ serait faux."""
        g = self.cleaned["general_data.csv"]
        conditions = {
            "age_plausibilite_120": (g.age.le(0) | g.age.gt(120), "Plausibilité d'audit, aucune valeur connue pour corriger"),
            "age_moins_18": (g.age.lt(18), "Signal de cohorte, pas une règle juridique"),
            "revenu_positif": (g.monthly_income.le(0), "Domaine numérique certain"),
            "contrat_quotidien": (g.standard_hours.le(0) | g.standard_hours.gt(24), "Durée quotidienne"),
            "anciennete_experience": (g.years_at_company.gt(g.total_working_years), "Définitions à vérifier si conflit"),
            "manager_anciennete": (g.years_with_current_manager.gt(g.years_at_company), "Ne pas choisir arbitrairement le champ à corriger"),
            "promotion_anciennete": (g.years_since_last_promotion.gt(g.years_at_company), "Sous hypothèse d'événement interne ; sens ambigu"),
            "experience_age": (g.total_working_years.gt(g.age), "Relation de plausibilité"),
            "anciennete_age": (g.years_at_company.gt(g.age), "Relation de plausibilité"),
            "experience_avant_18": (g.total_working_years.gt(g.age-18), "Pas une erreur démontrée"),
            "over_18_strict": (g.over_18.eq("Y") & g.age.le(18), "Convention >18 ou >=18 non résolue ; conserver"),
        }
        controls, cases = [], []
        for rule, (mask, note) in conditions.items():
            mask = mask.fillna(False)
            controls.append({"regle": rule, "observations_signalees": int(mask.sum()), "action": "Conserver et signaler ; aucune correction sans valeur vraie", "limite": note})
            for employee in g.loc[mask, "employee_id"]:
                cases.append({"regle": rule, "employee_id": employee, "motif": note, "action": "Valeurs inchangées"})
        self.save("controles_relations_apres", pd.DataFrame(controls))
        self.save("points_vigilance_conserves", pd.DataFrame(cases, columns=["regle", "employee_id", "motif", "action"]))
        return pd.DataFrame(controls)

    def figures_and_iqr(self):
        rows = []
        for old in IQR_COLUMNS:
            before = iqr_summary(self.original["general_data.csv"][old])
            after = iqr_summary(self.cleaned["general_data.csv"][canonical_name(old)])
            assert before == after
            rows.append({"variable": canonical_name(old), "atypiques_avant": before["atypiques"], "atypiques_apres": after["atypiques"],
                         "q1": after["q1"], "q3": after["q3"], "borne_basse": after["borne_basse"], "borne_haute": after["borne_haute"]})
        self.iqr = self.save("iqr_avant_apres", pd.DataFrame(rows))
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, table, column, title in [(axes[0], self.original["general_data.csv"], "MonthlyIncome", "Avant"),
                                         (axes[1], self.cleaned["general_data.csv"], "monthly_income", "Après — salaires inchangés")]:
            sns.boxplot(x=table[column], ax=ax, color="#83b0cc")
            ax.set(title=title, xlabel="INR/mois selon CESI")
        fig.suptitle("Les valeurs atypiques plausibles sont conservées ; aucune winsorisation")
        fig.tight_layout()
        fig.savefig(self.figures / "salaires_avant_apres.png", dpi=135, bbox_inches="tight")
        plt.close(fig)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for ax, badge in zip(axes, [False, True]):
            subset = self.comparison[self.comparison.fichier.isin(["in_time.csv", "out_time.csv"]).eq(badge)]
            x = np.arange(len(subset))
            ax.bar(x-.18, subset.manquants_avant, width=.36, label="Avant")
            ax.bar(x+.18, subset.manquants_apres, width=.36, label="Après")
            ax.set_xticks(x, subset.fichier.str.replace(".csv", "", regex=False), rotation=20, ha="right")
            ax.set_ylabel("Cellules manquantes")
            ax.set_title("Badgeages" if badge else "RH et enquêtes")
            ax.legend()
        fig.suptitle("Manquants conservés — aucune imputation")
        fig.tight_layout()
        fig.savefig(self.figures / "manquants_avant_apres.png", dpi=135, bbox_inches="tight")
        plt.close(fig)
        return self.iqr

    def report(self):
        journal = pd.DataFrame(self.events)
        grouped = journal.groupby(["fichier", "operation"]).agg(colonnes=("colonne_nettoyee", "nunique"),
                                                                 cellules_ou_lignes_concernees=("observations_concernees", "sum")).reset_index()
        # Le journal complet contient une ligne par variable/opération et un
        # exemple réel ; pas besoin de répéter 522 conversions identiques ici.
        self.save("operations_resume", grouped)
        text = ["# Rapport comparatif — nettoyage structurel HumanForYou", "",
                f"Exécution : {self.manifest['created_at_utc']} (UTC). Sources identiques à celles auditées.", "",
                "Aucune imputation statistique, suppression de salarié, fusion finale ou modélisation. Les corrections certaines se limitent à la représentation et aux types ; aucune valeur métier renseignée n'a changé.", "",
                "## Avant / après", "", md_table(self.comparison), "",
                "Les cinq tables conservent chacune 4 410 salariés, leur ordre, leurs colonnes de métier et leurs manquants. Le contrôle compare aussi chaque colonne, chaque masque de manque et toutes les valeurs renseignées. Les six empreintes des sources sont inchangées. La relecture des CSV avec leur schéma reproduit exactement les types et les valeurs en mémoire.", "",
                "## Opérations appliquées et absence de corrections inventées", "", md_table(grouped), "",
                "Le nombre de la dernière colonne compte des cellules ou des lignes par opération : les sommes se recouvrent et ne constituent pas un nombre de salariés distincts. `nom_colonne` compte les lignes auxquelles l'en-tête s'applique, sans changer leurs valeurs ; `type` compte les cellules renseignées converties.", "",
                "- Noms : clé `employee_id` commune ; noms de variables en snake_case ; `YearsWithCurrManager` devient `years_with_current_manager`, alias confirmé dans l'audit. Les 261 dates ISO de chaque badgeage sont validées et conservées comme labels de colonnes.",
                "- Types : identifiants et catégories en string ; comptages et scores en Int64 nullable ; montants, distances, pourcentages et durée contractuelle en Float64 nullable ; badgeages en datetime64[ns] sans fuseau inventé. Le schéma conserve le caractère ordinal des scores ; leur stockage entier ne suppose pas des distances égales.",
                "- Espaces : retrait des espaces de bord prévu et contrôlé ; zéro valeur concernée dans les sources actuelles. Aucune variante catégorielle équivalente n'a été établie : aucun regroupement ni changement de casse n'est inventé.",
                "- NA : le marqueur brut NA devient pd.NA/NaT en mémoire puis NA à l'export. Les absences existantes restent aux mêmes positions ; ce n'est pas une imputation.",
                "- Doublons : zéro doublon complet et zéro identifiant contradictoire dans l'audit et les contrôles présents. Aucune suppression. La fonction réutilisable peut éliminer uniquement une ligne entièrement identique, identifiant compris, et bloque sur un identifiant contradictoire.",
                "- Incohérences : zéro cellule manifestement invalide à remplacer dans cette cohorte. Les fonctions testées savent marquer une cellule invalide comme manquante en conservant sa valeur source et l'identifiant dans un journal ; les exports de cette cohorte refusent tout changement de valeur inattendu.",
                "- Profils : les 1 470 noyaux RH répétés sont conservés avec leurs salariés et leurs badgeages différents. Le futur protocole devra maintenir ces groupes dans une seule partition ; aucune partition n'est créée ici.",
                "- Ambiguïtés : les 24 cas Age=18/Over18=Y restent inchangés ; ni âge ni indicateur ne sont modifiés. Promotion/augmentation et jours/occurrences restent à clarifier. Les constantes sont conservées ; leur exclusion des prédicteurs sera une décision ultérieure.", "",
                "## Traçabilité détaillée et exemples réels", "",
                "`../results/metrics/nettoyage/journal_modifications.csv` décrit pour chaque opération le problème, les options, le choix, sa justification, le code, le compte, un exemple réel avant/après et les limites. Le journal utilise les chaînes brutes avant conversion ; `comparaison_colonnes.csv` utilise les types de la lecture d'audit comme référence, ce qui explique la différence de présentation initiale des nombres.", "",
                md_table(journal.loc[(journal.operation.eq("nom_colonne") | journal.operation.eq("type") | journal.operation.eq("representation_manquante"))].groupby("operation", sort=False).head(3)[["fichier", "colonne_source", "operation", "observations_concernees", "exemple_reel_avant", "exemple_reel_apres"]]), "",
                "Les fichiers `suppressions.csv` et `cellules_invalides.csv` contiennent leurs en-têtes et zéro cas réel. Aucun exemple de suppression ou de correction non observée n'est inventé.", "",
                "## Atypiques conservés", "", md_table(self.iqr), "",
                "Les 342 salaires signalés par l'IQR restent présents et identiques. Les autres atypiques quantitatifs et toutes les amplitudes de badgeage restent aussi inchangés. Les quartiles calculés ici servent uniquement à vérifier les distributions, jamais à remplir les NA. Aucun Z-score n'est nécessaire pour prendre une décision supplémentaire ; aucune winsorisation, suppression ou borne salariale n'est appliquée.", "",
                "## Stratégies d'imputation : décisions différées", "",
                "La documentation `ETAPE_04_PEDAGOGIE.md` compare suppression, moyenne, médiane, mode, catégorie Non renseigné, indicateur, imputation par groupe, KNN et imputation prédictive. Point de départ envisagé : médiane pour les quantités et stratégie adaptée aux catégories/scores, à valider sur le développement. Aucun imputeurt statistique n'est instancié ni ajusté ici. Les futurs paramètres seront appris sur l'apprentissage dans chaque pli, puis appliqués à la validation ou au test. Les horaires ne seront pas artificiellement remplis et une cible inconnue ne sera jamais inventée.", "",
                "## Fichiers et reprise", "",
                "Les cinq CSV nettoyés sont dans `data/intermediate/`, avec `schema_nettoyage.json` et `manifest_nettoyage.json`. Utiliser `load_intermediate()` de `src/clean_data.py` pour restaurer leurs types. CSV seul ne porte pas cette information. Le format reste large : aucune variable de présence ni table fusionnée n'est produite. Les exports sont locaux et ignorés par Git.", "",
                "Le notebook `02_Nettoyage_Donnees.ipynb` et `ETAPE_04_PEDAGOGIE.md` expliquent les traitements et leurs limites. Les contrôles exécutés se trouvent dans `verification_etape_04.json`. Arrêt avant le Machine Learning et l'imputation statistique."]
        (self.root / "docs" / "RAPPORT_NETTOYAGE.md").write_text("\n".join(text).replace("imputeurt", "imputeur")+"\n", encoding="utf-8")
        return grouped


def run_cleaning(root=ROOT):
    cleaning = Cleaning(root)
    cleaning.transform()
    cleaning.compare()
    cleaning.validate_relations()
    cleaning.export()
    cleaning.figures_and_iqr()
    cleaning.report()
    return cleaning


if __name__ == "__main__":
    result = run_cleaning()
    print(result.comparison.to_string(index=False))
