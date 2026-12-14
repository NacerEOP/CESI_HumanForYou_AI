"""Variables de présence 2015, sans cible, imputation ni modèle."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from audit_data import md_table

ROOT = Path(__file__).resolve().parents[1]
LONG_DAY_HOURS = 9.0  # Convention descriptive fixée avant toute étude de cible.
KEY = ["employee_id", "date"]
FEATURES = ["AverageDailyHours", "MedianDailyHours", "StdDailyHours", "MinDailyHours", "MaxDailyHours",
            "ValidDaysCount", "IncompletePunchCount", "LongDaysCount", "LongDaysRatio", "AverageArrivalTime", "AverageDepartureTime"]


def wide_to_long(wide: pd.DataFrame, direction: str) -> pd.DataFrame:
    """melt conserve la grille, y compris les cellules sans badgeage."""
    if direction not in {"arrival", "departure"}:
        raise ValueError("Direction invalide")
    if wide.employee_id.isna().any() or wide.employee_id.duplicated().any():
        raise ValueError("Identifiants manquants ou répétés dans la table large")
    dates = wide.columns.drop("employee_id").tolist()
    parsed_dates = pd.to_datetime(dates, format="%Y-%m-%d", errors="raise")
    if parsed_dates.duplicated().any():
        raise ValueError("Dates répétées")
    long = wide.melt(id_vars="employee_id", value_vars=dates, var_name="date", value_name=direction)
    long["employee_id"] = long.employee_id.astype("string")
    long["date"] = pd.to_datetime(long.date, format="%Y-%m-%d", errors="raise").astype("datetime64[ns]")
    raw = long[direction].astype("string")
    present = raw.notna() & ~raw.fillna("").isin(["", "NA"])
    long[direction + "_present"] = present
    long[direction] = pd.to_datetime(raw.mask(~present), format="%Y-%m-%d %H:%M:%S", errors="coerce", exact=True).astype("datetime64[ns]")
    long[direction + "_invalid"] = present & (long[direction].isna() | ~raw.str.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}", na=False))
    long.loc[long[direction + "_invalid"], direction] = pd.NaT
    if long[KEY].isna().any().any() or long.duplicated(KEY).any():
        raise ValueError("Clé employee_id + date absente ou non unique")
    return long


def match_and_compute(arrivals: pd.DataFrame, departures: pd.DataFrame, threshold=LONG_DAY_HOURS) -> pd.DataFrame:
    """Outer + contrôle des clés + contrôle des valeurs : aucun produit croisé."""
    if not np.isfinite(threshold) or threshold <= 0 or threshold > 24:
        raise ValueError("Seuil de longue journée hors ]0,24]")
    for frame in (arrivals, departures):
        if frame[KEY].isna().any().any() or frame.duplicated(KEY).any():
            raise ValueError("Clé composée manquante ou dupliquée avant jointure")
    daily = arrivals.merge(departures, on=KEY, how="outer", validate="one_to_one", indicator=True)
    for flag in ["arrival_present", "departure_present", "arrival_invalid", "departure_invalid"]:
        daily[flag] = daily[flag].astype("boolean").fillna(False).astype(bool)
    both = daily.arrival_present & daily.departure_present
    daily["incomplete"] = daily.arrival_present ^ daily.departure_present
    daily["no_punch"] = ~daily.arrival_present & ~daily.departure_present
    daily["invalid_timestamp"] = daily.arrival_invalid | daily.departure_invalid
    daily["raw_duration_hours"] = (daily.departure-daily.arrival).dt.total_seconds()/3600
    daily["negative_duration"] = daily.raw_duration_hours.lt(0)
    daily["over_24_hours"] = daily.raw_duration_hours.gt(24)
    daily["zero_duration"] = daily.raw_duration_hours.eq(0)
    arrival_day = daily.arrival.dt.normalize()
    departure_day = daily.departure.dt.normalize()
    daily["date_mismatch"] = ((daily.arrival.notna() & arrival_day.ne(daily.date)) |
                              (daily.departure.notna() & departure_day.ne(daily.date)))
    daily["possible_night_shift"] = (both & daily.arrival.notna() & daily.departure.notna() &
                                      ((departure_day.eq(arrival_day + pd.Timedelta(days=1))) | daily.negative_duration))
    # Un poste de nuit n'est pas intrinsèquement erroné. Sans convention de
    # rattachement des shifts, il est signalé et laissé hors agrégats initiaux.
    daily["valid_day"] = (both & ~daily.invalid_timestamp & ~daily.date_mismatch &
                           ~daily.possible_night_shift & daily.raw_duration_hours.gt(0) & daily.raw_duration_hours.le(24))
    daily["daily_hours"] = daily.raw_duration_hours.where(daily.valid_day)
    daily["long_day"] = daily.valid_day & daily.daily_hours.gt(threshold)
    for direction in ("arrival", "departure"):
        stamp = daily[direction]
        clock_hours = stamp.dt.hour + stamp.dt.minute/60 + stamp.dt.second/3600
        daily[direction + "_hours"] = clock_hours.where(daily.valid_day)
    assert daily.employee_id.notna().all() and not daily.duplicated(KEY).any()
    return daily


def aggregate_attendance(daily: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par salarié ; NA pour les statistiques sans journée valide."""
    if daily[KEY].isna().any().any() or daily.duplicated(KEY).any():
        raise ValueError("Agrégation bloquée : clé journalière dupliquée")
    result = daily.groupby("employee_id", sort=False, dropna=False).agg(
        AverageDailyHours=("daily_hours", "mean"), MedianDailyHours=("daily_hours", "median"),
        StdDailyHours=("daily_hours", "std"), MinDailyHours=("daily_hours", "min"), MaxDailyHours=("daily_hours", "max"),
        ValidDaysCount=("valid_day", "sum"), IncompletePunchCount=("incomplete", "sum"), LongDaysCount=("long_day", "sum"),
        AverageArrivalTime=("arrival_hours", "mean"), AverageDepartureTime=("departure_hours", "mean"),
        _arrival_min=("arrival_hours", "min"), _arrival_max=("arrival_hours", "max"),
        _departure_min=("departure_hours", "min"), _departure_max=("departure_hours", "max"),
    )
    result["LongDaysRatio"] = result.LongDaysCount / result.ValidDaysCount.replace(0, np.nan)
    # Éviter une moyenne linéaire absurde en cas de proximité de minuit.
    result.loc[(result._arrival_max-result._arrival_min).gt(12), "AverageArrivalTime"] = np.nan
    result.loc[(result._departure_max-result._departure_min).gt(12), "AverageDepartureTime"] = np.nan
    result = result.reset_index()[["employee_id", *FEATURES]]
    for c in FEATURES:
        result[c] = result[c].astype("Int64" if c.endswith("Count") else "Float64")
    result.employee_id = result.employee_id.astype("string")
    assert result.employee_id.is_unique
    assert result.LongDaysRatio.dropna().between(0, 1).all()
    return result


def feature_dictionary(threshold=LONG_DAY_HOURS):
    definitions = [
        ("AverageDailyHours", "Moyenne des amplitudes valides", "heures décimales de présence", "Journées valides", "Candidat initial ; corrélé à la médiane et aux moyennes horaires"),
        ("MedianDailyHours", "Médiane des amplitudes valides", "heures", "Journées valides", "Diagnostic robuste ; ne pas cumuler automatiquement avec la moyenne"),
        ("StdDailyHours", "Écart-type échantillon, ddof=1", "heures", "n−1 ; NA si moins de deux jours valides", "Candidat de dispersion ; pas un diagnostic de comportement individuel"),
        ("MinDailyHours", "Minimum valide", "heures", "Journées valides", "Diagnostic ; sensible à la couverture et aux extrêmes"),
        ("MaxDailyHours", "Maximum valide", "heures", "Journées valides", "Diagnostic ; sensible à la couverture et aux extrêmes"),
        ("ValidDaysCount", "Nombre de paires validées", "journées salarié-date", "Grille disponible", "Qualité/couverture ; pas un nombre de jours contractuellement travaillés"),
        ("IncompletePunchCount", "Nombre de dates avec exactement un événement renseigné", "journées à paire incomplète", "Grille disponible, y compris clés non appariées", "Qualité de collecte ; ne pas présenter comme faute ni classer une paire absente comme incomplète"),
        ("LongDaysCount", f"Nombre de durées valides strictement supérieures à {threshold:g} h", "journées", "Journées valides", "Diagnostic ; redondant avec ratio × nombre de jours valides"),
        ("LongDaysRatio", "LongDaysCount / ValidDaysCount", "proportion 0 à 1", "Journées valides ; NA si zéro", "Candidat descriptif ; seuil conventionnel, pas heures supplémentaires"),
        ("AverageArrivalTime", "Moyenne linéaire des heures d'arrivée sur paires valides", "heures décimales depuis minuit", "Même ensemble que AverageDailyHours", "Diagnostic ; NA si étendue >12 h ; pas de fuseau connu"),
        ("AverageDepartureTime", "Moyenne linéaire des heures de départ sur paires valides", "heures décimales depuis minuit", "Même ensemble que AverageDailyHours", "Diagnostic ; redondance algébrique avec arrivée et durée moyenne"),
    ]
    return pd.DataFrame(definitions, columns=["variable", "definition", "unite", "denominateur_ou_population", "role_et_limites"])


class AttendanceEngineering:
    def __init__(self, root=ROOT, threshold=LONG_DAY_HOURS):
        self.root, self.threshold = root, threshold
        self.metrics = root / "results/metrics/badgeages"
        self.figures = root / "results/figures/badgeages"
        for path in (self.metrics, self.figures):
            path.mkdir(parents=True, exist_ok=True)
        self.raw_before = self.raw_hashes()
        audit = json.loads((root / "results/metrics/audit/synthese_audit.json").read_text(encoding="utf-8"))
        assert self.raw_before == audit["source_sha256"]
        manifest = json.loads((root / "data/intermediate/manifest_nettoyage.json").read_text(encoding="utf-8"))
        self.wide, self.inputs = {}, []
        for filename in ("in_time.csv", "out_time.csv"):
            receipt = next(x for x in manifest["files"] if Path(x["path"]).name == filename)
            path = root / receipt["path"]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == receipt["sha256"]
            self.inputs.append(receipt)
            self.wide[filename] = pd.read_csv(path, dtype="string", keep_default_na=False, na_values=["NA"], encoding="utf-8-sig")
        assert set(self.wide["in_time.csv"].employee_id) == set(self.wide["out_time.csv"].employee_id)
        self.summary = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "threshold_hours_strict": threshold,
                        "inputs": self.inputs, "source_sha256": self.raw_before,
                        "attrition_accessed": False, "statistical_imputation": False, "model_trained": False}

    def raw_hashes(self):
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (self.root / "data/raw").iterdir() if p.name != ".gitkeep"}

    def save(self, name, table):
        table.to_csv(self.metrics / (name + ".csv"), index=False, encoding="utf-8-sig", na_rep="NA")
        return table

    def reshape_and_match(self):
        self.arrivals = wide_to_long(self.wide["in_time.csv"], "arrival")
        self.departures = wide_to_long(self.wide["out_time.csv"], "departure")
        self.daily = match_and_compute(self.arrivals, self.departures, self.threshold)
        self.summary.update({"employees": self.daily.employee_id.nunique(), "dates": self.daily.date.nunique(),
                             "arrival_long_rows": len(self.arrivals), "departure_long_rows": len(self.departures),
                             "matched_grid_rows": len(self.daily),
                             "merge_key_counts": {str(k): int(v) for k,v in self.daily._merge.value_counts().items()},
                             "duplicate_daily_keys": int(self.daily.duplicated(KEY).sum())})
        for flag in ["valid_day", "incomplete", "no_punch", "invalid_timestamp", "negative_duration", "over_24_hours", "zero_duration", "possible_night_shift", "date_mismatch"]:
            self.summary[flag + "_count"] = int(self.daily[flag].sum())
        quality = self.daily.groupby("date").agg(grid_rows=("employee_id", "size"), valid_days=("valid_day", "sum"),
                                                 incomplete=("incomplete", "sum"), no_punch=("no_punch", "sum"),
                                                 invalid_timestamp=("invalid_timestamp", "sum"), possible_night_shift=("possible_night_shift", "sum")).reset_index()
        quality["globally_empty_date"] = quality.no_punch.eq(quality.grid_rows)
        self.summary["globally_empty_dates"] = quality.loc[quality.globally_empty_date, "date"].dt.strftime("%Y-%m-%d").tolist()
        self.save("qualite_par_date", quality)
        for direction in ("arrival", "departure"):
            observed = self.daily.loc[self.daily.valid_day, direction]
            # Min/max des heures, pas des timestamps du calendrier.
            hours = self.daily.loc[self.daily.valid_day, direction + "_hours"]
            self.summary[direction + "_clock_range_hours"] = [float(hours.min()), float(hours.max())]
        return quality

    def aggregate(self):
        self.features = aggregate_attendance(self.daily)
        self.summary["feature_shape"] = list(self.features.shape)
        self.summary["employees_without_valid_day"] = int(self.features.ValidDaysCount.eq(0).sum())
        assert set(self.features.employee_id) == set(self.wide["in_time.csv"].employee_id)
        assert self.features.ValidDaysCount.sum() == self.daily.valid_day.sum()
        self.save("statistiques_features", self.features.drop(columns="employee_id").describe().T.rename_axis("variable").reset_index())
        self.save("dictionnaire_features", feature_dictionary(self.threshold))
        self.save("manquants_features", self.features.isna().sum().rename_axis("variable").rename("manquants").reset_index())
        sensitivity = []
        for threshold in (8., self.threshold, 10.):
            long = self.daily.valid_day & self.daily.daily_hours.gt(threshold)
            sensitivity.append({"seuil_strict_heures": threshold, "longues_journees": int(long.sum()),
                                "denominateur_paires_valides": int(self.daily.valid_day.sum()),
                                "ratio_global_pondere_par_jour": float(long.sum()/self.daily.valid_day.sum())})
        self.save("sensibilite_seuil", pd.DataFrame(sensitivity).drop_duplicates("seuil_strict_heures"))
        varying = self.features.drop(columns="employee_id").loc[:, self.features.drop(columns="employee_id").nunique().gt(1)]
        self.corr = varying.corr()
        self.save("correlations_features_sans_cible", self.corr.rename_axis("variable").reset_index())
        self.summary["constant_features"] = [c for c in FEATURES if self.features[c].nunique(dropna=False) == 1]
        return self.features

    def examples(self):
        selected = self.wide["in_time.csv"].employee_id.iloc[:3].tolist()
        rows = self.daily[self.daily.employee_id.isin(selected) & self.daily.valid_day].sort_values(KEY).groupby("employee_id", sort=False).head(3)
        self.save("exemples_reels_journaliers", rows[["employee_id", "date", "arrival", "departure", "raw_duration_hours", "daily_hours", "long_day"]])
        self.save("exemples_reels_agreges", self.features[self.features.employee_id.isin(selected)])
        # Vérification indépendante depuis les tableaux wide pour trois salariés.
        checks = []
        for employee in selected:
            first = self.wide["in_time.csv"].set_index("employee_id").loc[employee]
            last = self.wide["out_time.csv"].set_index("employee_id").loc[employee]
            hours = ((pd.to_datetime(last, errors="raise")-pd.to_datetime(first, errors="raise")).dt.total_seconds()/3600).dropna()
            feature = self.features.set_index("employee_id").loc[employee]
            assert np.isclose(hours.mean(), feature.AverageDailyHours)
            assert np.isclose(hours.median(), feature.MedianDailyHours)
            assert np.isclose(hours.std(ddof=1), feature.StdDailyHours)
            assert hours.count() == feature.ValidDaysCount
            assert hours.gt(self.threshold).sum() == feature.LongDaysCount
            checks.append({"employee_id": employee, "jours_valides_depuis_wide": len(hours),
                           "moyenne_depuis_wide": hours.mean(), "mediane_depuis_wide": hours.median(),
                           "ecart_type_depuis_wide": hours.std(ddof=1), "longues_depuis_wide": int(hours.gt(self.threshold).sum()),
                           "controle_agregat": "exact à la précision flottante"})
        return self.save("controles_exemples_depuis_wide", pd.DataFrame(checks))

    def export_and_report(self):
        path = self.root / "data/intermediate/employee_attendance_features.csv"
        self.features.to_csv(path, index=False, encoding="utf-8-sig", na_rep="NA")
        reloaded = pd.read_csv(path, encoding="utf-8-sig", dtype={"employee_id": "string", **{c: str(self.features[c].dtype) for c in FEATURES}})
        pd.testing.assert_frame_equal(self.features, reloaded, check_exact=False, rtol=1e-12, atol=1e-12)
        self.summary["export"] = {"path": path.relative_to(self.root).as_posix(), "size_bytes": path.stat().st_size,
                                  "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "roundtrip_passed": True}
        assert self.raw_hashes() == self.raw_before
        self.summary["originals_unchanged"] = True
        schema = {"threshold_strict_hours": self.threshold, "missing_csv": "NA", "columns": {c: str(self.features[c].dtype) for c in self.features},
                  "time_features_unit": "heures décimales depuis minuit, moyennes sur paires valides uniquement",
                  "sample_std_ddof": 1, "unknown_duration_zero_filled": False}
        (self.root / "data/intermediate/employee_attendance_features.schema.json").write_text(json.dumps(schema, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        (self.root / "docs/attendance_features_manifest.json").write_text(json.dumps(self.summary, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        fig, axes = plt.subplots(1, 3, figsize=(14,4))
        for ax, c in zip(axes, ["AverageDailyHours", "StdDailyHours", "LongDaysRatio"]):
            ax.hist(self.features[c].dropna().astype(float), bins=35, color="#346a91")
            ax.set(title=c, xlabel="proportion" if c.endswith("Ratio") else "heures", ylabel="Salariés")
        fig.suptitle("Variables de présence — distributions sans consultation d'Attrition")
        fig.tight_layout()
        fig.savefig(self.figures / "distributions_features.png", dpi=135, bbox_inches="tight")
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(11,9))
        sns.heatmap(self.corr.astype(float), vmin=-1,vmax=1,center=0,cmap="coolwarm", ax=ax, annot=True, fmt=".2f", annot_kws={"fontsize":8})
        ax.set_title("Redondance entre variables — constantes exclues, aucune cible")
        fig.tight_layout()
        fig.savefig(self.figures / "correlations_features.png", dpi=135, bbox_inches="tight")
        plt.close(fig)
        s = self.summary
        quality = pd.DataFrame([{"controle":k, "nombre":v} for k,v in s.items() if k.endswith("_count")])
        report = ["# Feature engineering des badgeages — qualité et variables", "", f"Exécution UTC : {s['created_at_utc']}. Seuil descriptif strict : >{self.threshold:g} h. Aucun accès à Attrition, modèle ou imputation.", "",
                  "## Transformation et rapprochement", "",
                  f"Deux tables larges de {s['employees']} salariés × {s['dates']} dates donnent chacune {s['arrival_long_rows']} lignes via melt(). Les cellules NA sont conservées. La jointure externe sur employee_id + date, validée un-à-un, donne {s['matched_grid_rows']} paires de grille. Clés dupliquées : {s['duplicate_daily_keys']}. Indicateur de jointure : {s['merge_key_counts']}.", "",
                  "L'indicateur de jointure décrit la présence de la clé, pas celle d'un timestamp : une ligne both peut avoir deux NA. Les flags de présence identifient les événements incomplets. Joindre sur le salarié seul associerait chaque entrée aux sorties de toutes ses dates, créant un produit plusieurs-à-plusieurs. La démonstration du notebook utilise deux dates réelles, sans créer ce produit sur tout le jeu.", "",
                  "## Qualité des paires", "", md_table(quality), "",
                  f"Dates globalement sans badgeage : {', '.join(s['globally_empty_dates'])}. Les journées sans événement ne sont pas qualifiées d'absences injustifiées et leur durée ne devient pas zéro. Les postes de nuit potentiels sont signalés sans ajout automatique de 24 h ; ils seraient exclus des agrégats initiaux tant que la convention de rattachement n'est pas confirmée. Aucun cas n'est observé ici.", "",
                  "## Dictionnaire et dénominateurs", "", md_table(feature_dictionary(self.threshold)), "",
                  "La moyenne, médiane, min et max excluent les durées inconnues ; l'écart-type échantillon utilise n−1 et reste NA si n<2. Sans jour valide, les durées et le ratio restent NA ; les comptes valent zéro comme dénombrements, sans transformer une durée inconnue en zéro.", "",
                  "Les heures moyennes d'arrivée/départ utilisent les mêmes journées valides, en heures depuis minuit. Une moyenne linéaire est laissée inconnue si l'étendue horaire d'un salarié dépasse 12 h, afin d'éviter un résultat trompeur autour de minuit. La source ne fournit pas de fuseau. Les paires de nuit nécessiteraient une convention et éventuellement une statistique circulaire distincte.", "",
                  "## Sensibilité du seuil et redondance", "",
                  md_table(pd.read_csv(self.metrics / "sensibilite_seuil.csv").round(6)), "",
                  "Le seuil de 9 h est un choix descriptif, pas une limite légale ni une preuve d'heures supplémentaires. Il n'est pas choisi selon une relation avec la cible. Les seuils 8/10 h sont des contrôles de sensibilité, pas des prédicteurs additionnels.", "",
                  "Les onze variables demandées sont exportées pour inspection. Le trio AverageDailyHours, StdDailyHours, LongDaysRatio constitue un point de départ compact à comparer ultérieurement, sans sélection définitive. Min/max/médiane et heures moyennes sont surtout diagnostiques. LongDaysCount = LongDaysRatio × ValidDaysCount ; sur les mêmes jours valides, AverageDailyHours = AverageDepartureTime − AverageArrivalTime. Ces dépendances interdisent de présenter toutes les colonnes comme des informations indépendantes. Constantes observées : " + ", ".join(s["constant_features"]) + ".", "",
                  "## Exemples réels et statistiques", "",
                  "Les tableaux exemples_reels_journaliers.csv, exemples_reels_agreges.csv et controles_exemples_depuis_wide.csv permettent de suivre trois salariés depuis leurs horaires jusqu'aux agrégats. Les trois jours affichés ne sont pas confondus avec l'année entière : l'agrégation porte sur toutes leurs paires valides. Une vérification indépendante depuis les tableaux larges confirme moyenne, médiane, écart-type et compte de longues journées.", "",
                  "Les statistiques descriptives, comptes de manque, corrélations sans cible et qualité par date sont dans results/metrics/badgeages/. Les graphiques sont dans results/figures/badgeages/. La table finale comporte " + str(s["feature_shape"]) + ", soit une clé et onze variables.", "",
                  "## Limites éthiques et suite", "",
                  "La présence n'est ni un temps de travail effectif, ni une mesure de productivité, ni une heure supplémentaire certifiée. Les comptes de qualité ne prouvent ni une faute ni une volonté de non-réponse : congés, déplacements, calendrier ou collecte peuvent intervenir. La disponibilité variable peut biaiser les moyennes et les ratios ; elle ne justifie pas un classement disciplinaire. Ne pas faire passer une erreur de collecte pour un trait du salarié.", "",
                  "Les profils RH répétés restent à regrouper dans les futurs découpages. L'apport prédictif sera évalué avec et sans badgeages sous le même protocole de validation, après les prochaines instructions. Aucune conclusion sur leur relation avec Attrition n'est produite ici. Les originaux et les exports nettoyés de l'étape 4 sont inchangés."]
        (self.root / "docs/RAPPORT_BADGEAGES.md").write_text("\n".join(report)+"\n", encoding="utf-8")
        return self.summary


def run_attendance(root=ROOT):
    engineering = AttendanceEngineering(root)
    engineering.reshape_and_match()
    engineering.aggregate()
    engineering.examples()
    engineering.export_and_report()
    return engineering


if __name__ == "__main__":
    result = run_attendance()
    print(result.features.shape)
