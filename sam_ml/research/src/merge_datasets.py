"""Fusion contrôlée, versions A/B et test final figé par groupes.

Aucun ajustement de prétraitement ni modèle. Les partitions ne sont jamais
redessinées silencieusement et les fichiers figés ne sont pas écrasés.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from audit_data import md_table
from clean_data import canonical_name

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
TEST_SIZE = .20


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_key(frame: pd.DataFrame, source="table"):
    if "employee_id" not in frame or str(frame.employee_id.dtype) != "string":
        raise ValueError(f"{source} : employee_id doit être une chaîne explicite")
    if frame.employee_id.isna().any() or frame.employee_id.eq("").any() or frame.employee_id.duplicated().any():
        raise ValueError(f"{source} : clé manquante, vide ou répétée")


def encode_target(target: pd.Series) -> pd.Series:
    if target.isna().any() or not target.isin(["No", "Yes"]).all():
        raise ValueError("Cible inconnue ou invalide : aucune imputation de la réponse")
    return target.map({"No": 0, "Yes": 1}).astype("Int8").rename("attrition")


def left_join_checked(left: pd.DataFrame, right: pd.DataFrame, source: str):
    validate_key(left, "référence")
    validate_key(right, source)
    collisions = set(left.columns).intersection(right.columns) - {"employee_id"}
    if collisions:
        raise ValueError(f"Colonnes en conflit dans {source} : {sorted(collisions)}")
    ids, target = left.employee_id.copy(), left.attrition.copy()
    joined = left.merge(right, on="employee_id", how="left", validate="one_to_one", indicator="_match", sort=False)
    missing_ids = joined.loc[joined._match.eq("left_only"), "employee_id"].tolist()
    joined = joined.drop(columns="_match")
    assert len(joined) == len(left) == joined.employee_id.nunique()
    pd.testing.assert_series_equal(ids.reset_index(drop=True), joined.employee_id.reset_index(drop=True))
    pd.testing.assert_series_equal(target.reset_index(drop=True), joined.attrition.reset_index(drop=True))
    return joined, {"source_ajoutee": source, "lignes_avant": len(left), "lignes_apres": len(joined),
                    "colonnes_avant": len(left.columns), "colonnes_apres": len(joined.columns),
                    "salaries_uniques": joined.employee_id.nunique(), "correspondances_manquantes": len(missing_ids),
                    "attrition_identique": True, "cardinalite": "one_to_one"}, missing_ids


def create_groups(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    if set(columns) & {"employee_id", "attrition", "group_id", "partition"}:
        raise ValueError("La cible, l'identifiant et la partition sont interdits dans la signature de groupe")
    if not columns or frame[columns].isna().any().any():
        raise ValueError("Le noyau de groupage figé doit être renseigné ; aucune imputation entre copies")
    signatures = frame[columns].astype("string").apply(lambda row: json.dumps(row.tolist(), ensure_ascii=False, separators=(",", ":")), axis=1)
    return pd.DataFrame({"employee_id": frame.employee_id,
                         "group_id": signatures.map(lambda text: hashlib.sha256(text.encode("utf-8")).hexdigest()).astype("string")})


def split_groups(groups: pd.DataFrame, target: pd.Series, seed=SEED, test_size=TEST_SIZE):
    """Stratifier les unités de groupe, jamais les lignes de clones séparément."""
    validate_key(groups, "groupes")
    table = groups.assign(target=target.to_numpy())
    labels = table.groupby("group_id", sort=True).target.agg(["nunique", "first", "size"])
    if not labels["nunique"].eq(1).all():
        raise ValueError("Cibles contradictoires dans un groupe ; ne pas fabriquer de sous-groupes avec la cible")
    if labels["size"].nunique() != 1:
        raise ValueError("Groupes de tailles inégales : le protocole exact 80/20 en salariés doit être réexaminé")
    dev, test = train_test_split(labels.index.to_numpy(), test_size=test_size, random_state=seed, shuffle=True,
                                 stratify=labels["first"].to_numpy())
    assignments = groups.copy()
    assignments["partition"] = pd.array(np.where(assignments.group_id.isin(test), "final_test", "development"), dtype="string")
    assert set(dev).isdisjoint(test)
    return assignments


def locked_csv(path: Path, frame: pd.DataFrame):
    """Écriture initiale puis comparaison ; un fichier figé différent bloque."""
    content = frame.to_csv(index=False, na_rep="NA", lineterminator="\n").encode("utf-8-sig")
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Refus de modifier un export figé : {path.name}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(content)
    return hashlib.sha256(content).hexdigest()


def freeze_assignments(folder: Path, groups: pd.DataFrame, target: pd.Series, policy: dict, dataset_sha256: str):
    path = folder / "split_assignments.csv"
    lock = folder / "split_manifest.json"
    if lock.exists():
        manifest = json.loads(lock.read_text(encoding="utf-8"))
        if manifest["policy"] != policy or manifest["dataset_sha256"] != dataset_sha256:
            raise ValueError("Le découpage est figé : modification de données ou de politique refusée")
        if digest(path) != manifest["assignments_sha256"]:
            raise ValueError("Affectations figées modifiées")
        assignments = pd.read_csv(path, dtype="string", encoding="utf-8-sig")
        pd.testing.assert_frame_equal(assignments[["employee_id", "group_id"]], groups.reset_index(drop=True))
        if not assignments.partition.isin(["development", "final_test"]).all():
            raise ValueError("Partition inconnue")
        for name, checksum in manifest.get("artifacts", {}).items():
            if not (folder/name).is_file() or digest(folder/name) != checksum:
                raise ValueError("Un artefact du découpage figé a changé ou manque : " + name)
        return assignments, manifest
    if path.exists():
        raise ValueError("Affectations sans manifeste : vérifier leur origine, ne pas les remplacer")
    assignments = split_groups(groups, target, policy["seed"], policy["test_fraction"])
    checksum = locked_csv(path, assignments)
    manifest = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "status": "prepared",
                "policy": policy, "dataset_sha256": dataset_sha256, "assignments_sha256": checksum, "artifacts": {}}
    lock.write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    return assignments, manifest


def typed_read(path: Path, fields: dict):
    frame = pd.read_csv(path, dtype="string", encoding="utf-8-sig", keep_default_na=False, na_values=["NA"])
    if list(frame) != list(fields):
        raise ValueError("Schéma de colonnes inattendu : " + path.name)
    for c, dtype in fields.items():
        frame[c] = frame[c].astype(dtype)
    return frame


def validate_development_tables(a, b, y, controls):
    """Contrôles sémantiques complémentaires aux empreintes ordonnées des fichiers."""
    if not len(a) or not (len(a)==len(b)==len(y)==len(controls)):
        raise ValueError("Développement vide ou dimensions non alignées")
    if not all(frame.index.equals(a.index) for frame in (b,y,controls)):
        raise ValueError("Index de développement non alignés")
    forbidden={"attrition","employee_id","employeeid","group_id","partition","target","y"}
    for frame in (a,b):
        if not frame.columns.is_unique or any(c.lower() in forbidden for c in frame.columns):
            raise ValueError("Cible, identifiant, partition ou colonnes répétées dans les prédicteurs")
    if not set(a).issubset(b) or not a.equals(b[list(a)]):
        raise ValueError("Valeurs communes A/B ou ordre des observations différents")
    validate_key(controls,"développement")
    if controls.group_id.isna().any() or controls.group_id.str.strip().eq("").any():
        raise ValueError("Groupe manquant ou vide")
    if y.isna().any() or set(y.unique())!={0,1}:
        raise ValueError("Cible de développement : classes 0 et 1 requises, aucune valeur inconnue")
    grouped=controls.assign(_y=y.to_numpy()).groupby("group_id")._y.agg(["size","nunique"])
    if not grouped["size"].eq(3).all() or not grouped["nunique"].eq(1).all():
        raise ValueError("Groupes de trois complets et cibles cohérentes requis")


def load_development(root=ROOT):
    """Point d'entrée des prochaines étapes : ne lit aucun fichier final_test."""
    folder = Path(root) / "data/processed"
    lock = json.loads((folder/"split_manifest.json").read_text(encoding="utf-8"))
    paths = ["development/X_A.csv", "development/X_B.csv", "development/y.csv", "development/ids_and_groups.csv"]
    for name in ["feature_sets.json",*paths]:
        if name not in lock.get("artifacts",{}) or digest(folder/name) != lock["artifacts"][name]:
            raise ValueError("Données de développement modifiées : " + name)
    # Le schéma n'est interprété qu'après sa vérification, sans modifier le verrou.
    spec = json.loads((folder/"feature_sets.json").read_text(encoding="utf-8"))
    if (not spec["A"] or not spec["B"] or len(set(spec["A"]))!=len(spec["A"])
        or len(set(spec["B"]))!=len(spec["B"]) or not set(spec["A"]).issubset(spec["B"])
        or set(spec["dtypes"])!=set(spec["B"]) or spec["target"]!="attrition"
        or spec["mapping"]!={"No":0,"Yes":1} or spec["target_dtype"]!="Int8"):
        raise ValueError("Schéma A/B ou définition de cible incohérents")
    a = typed_read(folder/paths[0], {c:spec["dtypes"][c] for c in spec["A"]})
    b = typed_read(folder/paths[1], {c:spec["dtypes"][c] for c in spec["B"]})
    y = typed_read(folder/paths[2], {"attrition":"Int8"}).attrition
    controls = typed_read(folder/paths[3], {"employee_id":"string", "group_id":"string"})
    validate_development_tables(a,b,y,controls)
    return a, b, y, controls


class DatasetMerging:
    def __init__(self, root=ROOT):
        self.root = root
        self.folder = root/"data/processed"
        self.metrics = root/"results/metrics/fusion"
        self.folder.mkdir(parents=True, exist_ok=True)
        self.metrics.mkdir(parents=True, exist_ok=True)
        self.inputs = {}
        self.sources = {}
        schema = json.loads((root/"data/intermediate/schema_nettoyage.json").read_text(encoding="utf-8"))["files"]
        receipt = json.loads((root/"data/intermediate/manifest_nettoyage.json").read_text(encoding="utf-8"))
        self.raw_before = {p.name:digest(p) for p in (root/"data/raw").iterdir() if p.name!=".gitkeep"}
        if self.raw_before != receipt["source_sha256"]:
            raise ValueError("Sources brutes différentes de la collecte nettoyée")
        for name in ("general_data.csv", "manager_survey_data.csv", "employee_survey_data.csv"):
            path = root/"data/intermediate"/name
            expected = next(x["sha256"] for x in receipt["files"] if Path(x["path"]).name==name)
            if digest(path)!=expected: raise ValueError("Source nettoyée modifiée : "+name)
            self.inputs[str(path.relative_to(root))] = expected
            self.sources[name] = typed_read(path, {c:s["dtype"] for c,s in schema[name].items()})
        attendance = json.loads((root/"docs/attendance_features_manifest.json").read_text(encoding="utf-8"))
        path = root/attendance["export"]["path"]
        assert digest(path)==attendance["export"]["sha256"]
        self.inputs[str(path.relative_to(root))] = digest(path)
        fields = json.loads((root/"data/intermediate/employee_attendance_features.schema.json").read_text(encoding="utf-8"))["columns"]
        self.sources["attendance"] = typed_read(path,fields)
        self.summary = {"created_at_utc":datetime.now(timezone.utc).isoformat(), "input_sha256":self.inputs,
                        "global_statistical_imputation":False, "model_trained":False}

    def save(self, name, frame):
        frame.to_csv(self.metrics/(name+".csv"),index=False,encoding="utf-8-sig",na_rep="NA")
        return frame

    def audit_matches(self):
        rows, comparison, unmatched = [], [], []
        for name, frame in self.sources.items():
            validate_key(frame,name)
            rows.append({"fichier":name,"lignes":len(frame),"colonnes":len(frame.columns),"type_cle":str(frame.employee_id.dtype),
                         "ids_manquants":int(frame.employee_id.isna().sum()),"ids_uniques":frame.employee_id.nunique(),"ids_repetes":int(frame.employee_id.duplicated().sum())})
        for first, second in combinations(self.sources,2):
            match = self.sources[first][["employee_id"]].merge(self.sources[second][["employee_id"]],on="employee_id",how="outer",validate="one_to_one",indicator=True)
            counts=match._merge.value_counts()
            comparison.append({"gauche":first,"droite":second,"both":int(counts.get("both",0)),
                               "left_only":int(counts.get("left_only",0)),"right_only":int(counts.get("right_only",0))})
            for record in match.loc[match._merge.ne("both")].to_dict("records"):
                unmatched.append({"gauche":first,"droite":second,**record})
        self.save("audit_cles",pd.DataFrame(rows))
        self.save("audit_correspondances",pd.DataFrame(comparison))
        self.save("identifiants_non_apparies",pd.DataFrame(unmatched,columns=["gauche","droite","employee_id","_merge"]))
        return pd.DataFrame(comparison)

    def merge(self):
        base = self.sources["general_data.csv"].copy()
        self.target = encode_target(base.attrition)
        logs=[]
        for name in ("manager_survey_data.csv","employee_survey_data.csv","attendance"):
            base,log,missing = left_join_checked(base,self.sources[name],name)
            logs.append(log)
            if name=="employee_survey_data.csv":
                self.baseline = base.copy()
        self.merged=base
        self.joins=self.save("controle_jointures",pd.DataFrame(logs))
        self.a_columns=[c for c in self.baseline if c not in {"employee_id","attrition"}]
        self.b_columns=[c for c in self.merged if c not in {"employee_id","attrition"}]
        assert not set(self.a_columns+self.b_columns) & {"employee_id","attrition","group_id","partition"}
        assert self.merged.employee_id.is_unique
        self.summary.update({"merged_shape":list(base.shape),"features_A":len(self.a_columns),"features_B":len(self.b_columns),
                             "joins":logs,"employees":len(base),"target_encoding":{"No":0,"Yes":1}})
        self.dataset_hash = locked_csv(self.folder/"humanforyou_merged.csv",base)
        return self.joins

    def temporal_checks(self):
        rows=[]
        for name in ("in_time.csv","out_time.csv"):
            path=self.root/"data/intermediate"/name
            table=pd.read_csv(path,dtype="string",encoding="utf-8-sig",keep_default_na=False,na_values=["NA"])
            dates=pd.to_datetime(table.columns.drop("employee_id"),format="%Y-%m-%d",errors="raise")
            parsed=table.drop(columns="employee_id").apply(lambda s:pd.to_datetime(s,format="%Y-%m-%d %H:%M:%S",errors="coerce"))
            invalid=int((table.drop(columns="employee_id").notna() & parsed.isna()).sum().sum())
            outside=int(parsed.apply(lambda s:s.notna() & ~s.dt.year.eq(2015)).sum().sum())
            assert invalid==outside==0 and (dates.year==2015).all()
            rows.append({"source":name,"colonnes_dates":len(dates),"invalides":invalid,"timestamps_hors_2015":outside,
                         "debut":str(parsed.min().min()),"fin":str(parsed.max().max())})
        self.temporal=self.save("controle_chronologie_badgeages",pd.DataFrame(rows))
        ledger=[]
        for c in self.b_columns:
            source=next(name for name,table in self.sources.items() if c in table)
            proof = ("Calcul sur les timestamps 2015 vérifiés ; convention >9 h sans cible" if source=="attendance" else
                     "Évaluation février 2015 selon CESI" if source=="manager_survey_data.csv" else
                     "Enquête juin 2015 selon CESI" if source=="employee_survey_data.csv" else
                     "Photographie RH 2015 selon CESI, sans timestamp individuel de disponibilité")
            ledger.append({"variable":c,"source":source,"disponibilite_attendue":"au plus tard 2015-12-31 selon l'énoncé",
                           "preuve_et_limite":proof,"cible_2016_utilisee_pour_calcul":False})
        self.save("provenance_temporelle_predictors",pd.DataFrame(ledger))
        self.summary["temporal_badges"] = rows
        self.summary["temporal_limit"] = "RH/enquêtes datés par l'énoncé ; absence d'horodatage individuel empêchant une certification indépendante de disponibilité"
        return self.temporal

    def split_and_export(self):
        audit=json.loads((self.root/"results/metrics/audit/synthese_audit.json").read_text(encoding="utf-8"))
        core=[canonical_name(c) for c in audit["profiles"]["features_for_core"]]
        groups=create_groups(self.baseline,core)
        # Vérifier que la nouvelle représentation produit la même partition
        # de profils que l'audit, sans dépendre des numéros de groupes.
        previous=pd.read_csv(self.root/"results/metrics/audit/groupes_profils_audit.csv",dtype={"EmployeeID":"string"}).rename(columns={"EmployeeID":"employee_id"})
        match=groups.merge(previous,on="employee_id",validate="one_to_one")
        assert match.groupby("group_id").groupe_audit.nunique().eq(1).all()
        assert match.groupby("groupe_audit").group_id.nunique().eq(1).all()
        policy={"version":1,"seed":SEED,"test_fraction":TEST_SIZE,"strategy":"stratified_unique_equal_size_groups",
                "group_columns":core,"target_not_used_for_group_signature":True}
        assignments,manifest=freeze_assignments(self.folder,groups,self.target,policy,self.dataset_hash)
        artifacts=dict(manifest.get("artifacts",{}))
        devgroups=set(assignments.loc[assignments.partition.eq("development"),"group_id"])
        testgroups=set(assignments.loc[assignments.partition.eq("final_test"),"group_id"])
        assert devgroups.isdisjoint(testgroups)
        summaries=[]
        for partition in ("development","final_test"):
            mask=assignments.partition.eq(partition)
            ids=assignments.loc[mask,["employee_id","group_id"]].reset_index(drop=True)
            y=self.target.loc[mask].reset_index(drop=True).to_frame()
            a=self.merged.loc[mask,self.a_columns].reset_index(drop=True)
            b=self.merged.loc[mask,self.b_columns].reset_index(drop=True)
            assert a.equals(b[self.a_columns]) and len(a)==len(b)==len(y)==len(ids)
            for name,frame in [("X_A.csv",a),("X_B.csv",b),("y.csv",y),("ids_and_groups.csv",ids)]:
                relative=partition+"/"+name
                artifacts[relative]=locked_csv(self.folder/relative,frame)
            summaries.append({"partition":partition,"salaries":len(ids),"groupes":ids.group_id.nunique(),
                              "cible_0":int(y.attrition.eq(0).sum()),"cible_1":int(y.attrition.eq(1).sum()),
                              "pourcentage_depart_controle_stratification":float(100*y.attrition.mean()),
                              "colonnes_X_A":len(a.columns),"colonnes_X_B":len(b.columns)})
        spec={"A":self.a_columns,"B":self.b_columns,"dtypes":{c:str(self.merged[c].dtype) for c in self.b_columns},
              "target":"attrition","target_dtype":"Int8","mapping":{"No":0,"Yes":1},"ids_in_X":False,
              "preprocessing_fitted":False,"note":"Colonnes constantes conservées pour traçabilité ; choix ultérieurs sur développement seulement"}
        spec_path=self.folder/"feature_sets.json"
        content=json.dumps(spec,ensure_ascii=False,indent=2)+"\n"
        if spec_path.exists() and spec_path.read_text(encoding="utf-8")!=content:
            raise ValueError("Ensembles A/B figés différents : révision explicite nécessaire")
        if not spec_path.exists(): spec_path.write_text(content,encoding="utf-8")
        artifacts["feature_sets.json"]=digest(spec_path)
        artifacts["humanforyou_merged.csv"]=self.dataset_hash
        manifest.update({"status":"frozen","artifacts":artifacts,"groups_disjoint":True,"same_split_A_B":True})
        (self.folder/"split_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        (self.folder/"final_test/README.md").write_text(
            "# Test final réservé\n\nNe pas analyser X ou y pour choisir variables, imputations, standardisation, modèles, hyperparamètres ou seuils.\n"
            "Utiliser load_development() pour les prochaines étapes. Les fichiers figés sont vérifiés par split_manifest.json.\n"
            "Les contrôles de constitution ne sont pas une autorisation d'évaluer un modèle avant la sélection finale.\n",encoding="utf-8")
        self.assignments=assignments
        self.split_summary=self.save("bilan_separation",pd.DataFrame(summaries))
        self.summary.update({"split":summaries,"group_columns":core,"groups_total":groups.group_id.nunique(),
                             "groups_disjoint":True,"same_split_A_B":True,"seed":SEED,"test_fraction":TEST_SIZE,
                             "split_status":"frozen","split_manifest_path":"data/processed/split_manifest.json"})
        # Les exemples de contrôle concernent uniquement les IDs du développement.
        examples=[]
        selected=assignments.loc[assignments.partition.eq("development"),"employee_id"].head(3)
        for employee in selected:
            merged=self.merged.set_index("employee_id").loc[employee]
            for name,frame in self.sources.items():
                row=frame.set_index("employee_id").loc[employee]
                for c,value in row.items():
                    observed=merged[c]
                    assert (pd.isna(value) and pd.isna(observed)) or (pd.notna(value) and pd.notna(observed) and value==observed)
                    examples.append({"employee_id_developpement":employee,"source":name,"variable":c,
                                     "valeur_source":value,"valeur_fusionnee":observed,"identique":True})
        self.save("controles_exemples_developpement",pd.DataFrame(examples))
        return self.split_summary

    def finalize(self):
        assert all(digest(self.root/name)==value for name,value in self.inputs.items())
        assert self.raw_before=={p.name:digest(p) for p in (self.root/"data/raw").iterdir() if p.name!=".gitkeep"}
        self.summary["inputs_unchanged"]=True
        (self.root/"docs/fusion_summary.json").write_text(json.dumps(self.summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        text=["# Fusion HumanForYou et test final réservé","",f"Exécution UTC : {self.summary['created_at_utc']}. Aucun prétraitement appris, aucune imputation statistique, aucun modèle.","",
              "## Correspondances et jointures","",md_table(self.joins),"",
              "Référence : general_data.csv nettoyé. Trois LEFT JOIN un-à-un par employee_id ajoutent managers, satisfaction puis badgeages. Les ensembles de clés des quatre tables sont comparés par six jointures externes avant fusion. Les tableaux complets de correspondance restent locaux dans results/metrics/fusion/.","",
              f"Le consolidé conserve {len(self.merged)} salariés uniques et {len(self.merged.columns)} colonnes ; sa cible textuelle et son ordre de référence sont inchangés. L'export demandé est data/processed/humanforyou_merged.csv. Les NA restent inconnus. Les exemples de réconciliation cellule par cellule concernent trois salariés de développement seulement.","",
              "## Versions A/B et X/y","",
              f"A contient {len(self.a_columns)} caractéristiques RH/managers/satisfaction ; B contient les mêmes plus onze badgeages, soit {len(self.b_columns)}. EmployeeID, cible, group_id et partition ne sont jamais des entrées X. La cible valide No/Yes est encodée 0/1 séparément, sans remplir une réponse inconnue. Les identifiants et groupes restent dans ids_and_groups.csv ; l'alignement des lignes est identique pour A, B et y.","",
              "Les constantes et variables personnelles restent dans les exports de préparation pour traçabilité, sans décision d'inclusion finale. Leur éventuelle exclusion, l'encodage des catégories et toutes les transformations apprises seront décidés sur le développement.","",
              "## Séparation retenue","",md_table(self.split_summary.round(5)),"",
              "Le split 80/20 stratifié s'applique aux 1 470 groupes de trois identifiés par l'audit, pas aux lignes. Les signatures SHA-256 utilisent les 22 caractéristiques complètes déjà fixées pendant l'audit, sans cible, identifiant, badgeage, imputation ou statistique de remplissage. Les classes sont contrôlées seulement après groupage pour stratifier ; aucune sous-division des groupes selon leur cible n'est autorisée. Les tailles égales rendent 20 % des groupes équivalents à 20 % des salariés.","",
              "Graine fixée à 42, aucun essai de graines. Les proportions de classe ci-dessus contrôlent uniquement la stratification ; ce ne sont ni performances ni critères de choix de modèle. Aucun groupe ni salarié n'est partagé. Les datasets A et B utilisent les mêmes fichiers d'affectation, pas deux tirages indépendants.","",
              "Les affectations, la politique, le fingerprint du consolidé et les hashes des exports sont figés dans data/processed/split_assignments.csv et split_manifest.json. Une réexécution recharge les affectations, sans relancer le tirage ; un changement de politique, de cohorte ou d'artefact bloque au lieu de redessiner le test. Ces fichiers et toutes les données traitées restent exclus de Git.","",
              "## Chronologie et fuites","",md_table(self.temporal),"",
              "Les dates et timestamps de badgeage sont tous vérifiés en 2015. Managers en février et enquête en juin 2015 : datation fournie par CESI. Les variables RH sont décrites comme une photographie 2015 par l'énoncé, mais n'ont pas de timestamp individuel de disponibilité : ce contrôle ne peut pas certifier indépendamment une extraction avant départ. Aucune colonne explicitement postérieure à 2015 n'est ajoutée comme prédicteur.","",
              "La cible 2016 est exclue des prédicteurs et des signatures de groupes. Les indicateurs de badgeage sont calculés sans cible. Les répétitions synthétiques sont maintenues dans une seule partition. Aucun imputeur, scaler, encodeur appris, sélection de variables, rééquilibrage, algorithme ou seuil n'est ajusté ici. La future validation croisée doit elle aussi respecter les groupes au sein du développement.","",
              "## Protection et limites du test","",
              "Le test est dans data/processed/final_test/. À partir de maintenant, il est réservé à l'évaluation finale d'une procédure figée. Les prochaines analyses utiliseront load_development() : cette fonction ne lit aucun fichier de test. Le consolidé complet est un artefact de traçabilité, pas le point d'entrée des prochaines EDA. Ne pas calculer des médianes, échelles, choix de variables ou scores de modèle sur le test.","",
              "Cette séparation assure l'absence de groupes communs ; elle n'est pas une validation externe ou temporelle sur une autre cohorte. L'audit global et des analyses descriptives ont déjà exposé le jeu auparavant : le test n'a pas été totalement inconnu depuis l'origine. L'isolement commence désormais ; cette limite doit être déclarée au jury, sans prétendre effacer les explorations passées.","",
              "Le notebook et le rapport ne montrent aucune ligne ni distribution de caractéristiques du test. Les exemples individuels sont limités au développement ; les affectations et données réservées ne sont pas publiées sur GitHub. La protection est méthodologique et appuyée par des empreintes, pas une prétendue interdiction d'accès système.","",
              "## Reprise","",
              "Notebook : notebooks/04_Fusion_Datasets.ipynb. Pédagogie : docs/ETAPE_06_PEDAGOGIE.md. Pour l'étape suivante, charger X_A, X_B, y et les identifiants/groupes via load_development(). Les schémas et colonnes des versions sont dans feature_sets.json. Tests et exécution datés : docs/verification_etape_06.json. Arrêt avant l'EDA de développement et le Machine Learning."]
        (self.root/"docs/RAPPORT_FUSION.md").write_text("\n".join(text)+"\n",encoding="utf-8")
        return self.summary


def run_merging(root=ROOT):
    merging=DatasetMerging(root)
    merging.audit_matches()
    merging.merge()
    merging.temporal_checks()
    merging.split_and_export()
    merging.finalize()
    return merging


if __name__=="__main__":
    result=run_merging()
    print(result.joins.to_string(index=False))
    print(result.split_summary.to_string(index=False))
