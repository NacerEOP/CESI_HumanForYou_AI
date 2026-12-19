# Oral practice for the HumanForYou presentation

**80 questions in English, with a model answer immediately below each question.**

Use this page directly on GitHub, or open [the plain-text file](questions-r%C3%A9ponses.txt).

Practice: answer aloud before reading the model answer. Start with the project basics, then work through the code and critical jury questions. The final section contains formulas, project facts and statements to avoid.

These speaking notes are based on the project versions reviewed on 18-19 December 2026. They distinguish SAM, the colleague's historical notebook and the demonstration. Later changes to the final submission should be checked against these notes; the notes are not a new scientific validation.

---

# HumanForYou — Oral Examination Questions and Model Answers

80 questions covering the project from the business problem to the code, evaluation, interface and limitations.

Use the answers as speaking notes, not as a script to memorise word for word. Try answering each question aloud before reading its model answer. The answers distinguish the historical SAM project from the colleague's final notebook: they do not describe all experiments as one identical protocol.

**Question types:** Theory = general concepts; Project = choices and results specific to HumanForYou; Code = implementation and debugging; Critical = difficult questions about evidence and limitations.

## 1. Business problem and project scope

### 1. What is the main objective of the HumanForYou project? — Project

**Model answer:** The objective is to identify factors associated with employee attrition and support collective discussions about working conditions and retention. We use classification models to explore predictive relationships. The project does not establish the causes of departures or justify individual employment decisions.

### 2. Why is this a supervised binary classification problem? — Theory

**Model answer:** We have historical examples with a known target: whether an employee left the company. There are two target classes, encoded as 1 for attrition and 0 for no attrition. Supervised learning uses these labelled observations to learn a relationship between input features and the target.

### 3. What is the difference between predicting attrition and explaining why employees leave? — Critical

**Model answer:** Prediction identifies patterns that help distinguish departures from non-departures. Explaining why employees leave requires stronger evidence about mechanisms and causality. A variable can be predictive without being a cause, and changing it does not necessarily change real attrition.

### 4. What are the inputs and the output of your models? — Project

**Model answer:** The inputs include professional characteristics, career information, manager assessments and employee surveys. Some variants also use aggregated presence information from badge records. The output is an attrition score; a threshold can convert this score into a simulated binary alert. Sensitive attributes and identifiers are excluded from the retained professional predictors.

### 5. What would count as business success beyond a good machine-learning score? — Project

**Model answer:** Success would require useful collective insights, protected employee privacy and actions that improve working conditions without causing harm. A prospective pilot would need to measure observed outcomes, such as retention, well-being and operational costs. An improvement in predicted scores alone would not prove business success.

## 2. Data sources, provenance and time

### 6. Which data sources are combined in the project? — Project

**Model answer:** We combine general employee information, manager survey data, employee survey data, and entry and exit badge records. These represent five files or tables, with the badge records sometimes supplied together in an archive. EmployeeID is the common key used to connect the sources.

### 7. Why should EmployeeID not be used as a predictive feature? — Theory / Project

**Model answer:** EmployeeID is a technical identifier, not a meaningful explanation of attrition. A model could learn accidental ordering or dataset-generation patterns from it. We retain identifiers separately for joining, alignment and group checks, but exclude them from the predictors.

### 8. What is the temporal relationship between the features and the target? — Project / Critical

**Model answer:** According to the project description, the features describe 2015 and the target concerns departures in 2016. This supports a predictive interpretation in which inputs precede the outcome. However, the HR fields do not all have independently verified extraction timestamps, so we should not claim that their availability was fully certified by the code alone.

### 9. What are the limitations of using synthetic or artificially repeated HR data? — Critical

**Model answer:** Results may reflect the data generator rather than real employee behaviour. Repetition reduces the number of independent profiles and can inflate performance if it is ignored. Even a technically correct evaluation on this dataset does not demonstrate that the model would work in a real company or on a future cohort.

### 10. How do you verify the provenance and redistribution rights of the data? — Project / Critical

**Model answer:** We document the supplied files, declared source, hashes and available permissions. A Kaggle reference or a file already present on GitHub does not automatically establish redistribution rights. The precise CESI permissions and the badge-data generation process still require clarification; we should state that limitation rather than invent a licence.

## 3. Cleaning, types and missing values

### 11. What is the difference between deterministic cleaning and statistical preprocessing? — Theory / Code

**Model answer:** Deterministic cleaning applies explicit rules, such as harmonising column names, parsing timestamps and validating allowed codes. Statistical preprocessing learns values such as medians, modes or scaling parameters. These learned transformations must be fitted on training data only, including inside cross-validation folds.

### 12. Why do missing values require a documented strategy? — Theory

**Model answer:** A missing value can have several meanings, including non-response or a collection problem. Replacing it without understanding the context can introduce bias or misleading certainty. We distinguish its representation from the later imputation strategy and avoid treating non-response as proof of dissatisfaction or absence.

### 13. Why use the median for numerical imputation and the mode for ordinal scores? — Theory / Project

**Model answer:** The median is less sensitive to extreme values than the mean. The mode keeps an ordinal score within observed valid categories, instead of inventing a value such as 2.5 on a 1–4 scale. These are reasonable baseline choices, not universally optimal solutions, and they must be learned within the training fold.

### 14. Why can imputing before the train–test split cause leakage? — Theory / Code

**Model answer:** The imputation statistic would include information from observations later used for evaluation. The validation or test set would therefore influence how the training inputs are constructed. A pipeline prevents this specific leakage by learning its imputer during each training fit.

### 15. How do you handle outliers and apparently inconsistent career information? — Project / Critical

**Model answer:** We first distinguish invalid values from unusual but plausible observations. We do not delete high salaries or long careers simply because an IQR rule flags them. Career inequalities also depend on definitions: for example, experience on the same type of job is not necessarily identical to total career experience. Unresolved cases should be documented rather than silently corrected.

## 4. Joins, identifiers and row alignment

### 16. Why is validate='one_to_one' useful in a pandas merge? — Code

**Model answer:** It checks that the join keys are unique on both sides and prevents an unintended many-to-many expansion. However, it does not prove that both tables contain exactly the same identifiers. We must also check matched and unmatched keys, row counts and alignment.

### 17. What is the difference between an inner join and a left join in this project? — Theory / Code

**Model answer:** An inner join retains only employees found in both sources, so missing matches can silently remove observations. A left join preserves the reference employee table and exposes missing information as missing values. Either choice requires justification, but the SAM code explicitly checks preservation of the reference population.

### 18. Which checks should run before and after each merge? — Code

**Model answer:** Before joining, check missing and duplicate identifiers, compatible key types and unexpected columns. After joining, check row counts, unmatched keys, identifier order and preservation of the target. We should also confirm that the join did not duplicate an employee or misalign features and labels.

### 19. What could happen if X and y have different row orders? — Code

**Model answer:** The model could learn from one employee's features paired with another employee's outcome. The code might still execute and return plausible-looking scores, which makes this particularly dangerous. We protect positional relationships through keys, explicit alignment checks and integrity checks on frozen exports.

### 20. Why do CSV files need an accompanying schema or data dictionary? — Theory / Code

**Model answer:** CSV does not reliably preserve nullable types, categorical meaning, units or the distinction between an identifier and a quantity. A schema specifies expected columns, types and allowed values. A data dictionary explains what each feature means and records unresolved ambiguities.

## 5. Repeated profiles and grouped splitting

### 21. Why do you have both 4,410 observations and 1,470 profile families? — Project

**Model answer:** The dataset contains families of three highly repeated HR profiles. The SAM project retains the 4,410 observations while keeping each family together. The colleague's notebook selects one representative per family and works with 1,470 rows. These approaches have different implications for missing values and badge records.

### 22. Are the three observations in a family necessarily identical in every field? — Critical

**Model answer:** No. Shared HR characteristics do not prove identical missingness patterns or badge records. The colleague's check ignores missing values in nunique and creates the groups before adding badge features. We therefore need a separate comparison of observed values, missingness and attendance information before claiming complete identity.

### 23. Why should profile families be constructed independently of Attrition? — Theory / Critical

**Model answer:** Grouping should identify shared profiles, not encode the outcome. If Attrition is part of the grouping key, two otherwise identical profiles with different labels are placed in separate groups, hiding the contradiction. The SAM approach constructs groups without the target and then checks target consistency separately.

### 24. How do 3,528/882 observations relate to 1,176/294 profiles? — Project

**Model answer:** In SAM, 3,528 development observations correspond to 1,176 families of three, and 882 reserved observations correspond to 294 families. The colleague uses 1,176 and 294 representatives. These equal sizes do not establish identical membership: the order of groups and the splitting procedure can change which families are assigned to each partition.

### 25. Why is the same random seed not enough to reproduce the same split? — Theory / Code

**Model answer:** A seed makes a procedure reproducible only when its inputs and their order are also the same. SAM splits sorted family signatures, while the colleague splits representatives ordered by EmployeeID. Applying the same seed to differently ordered units can produce different memberships.

## 6. Badge records and feature engineering

### 26. How do you turn raw entry and exit records into machine-learning features? — Code / Project

**Model answer:** We match entries and exits by employee and date, validate the pairs and calculate elapsed presence time. We then aggregate valid daily measurements into features such as mean duration, variability, coverage and the proportion of long days. The retained compact C variant adds only mean daily presence to the professional feature set.

### 27. Why is presence time different from effective working time? — Critical

**Model answer:** The interval between entry and exit can include breaks and other activities. It does not directly measure productive work, paid overtime or contractual compliance. We should describe it as presence or elapsed time on site, and avoid interpreting it as a verified measure of workload.

### 28. Does a missing badge record mean that an employee was absent? — Critical

**Model answer:** Not necessarily. It could reflect leave, remote work, a collection failure or another unobserved situation. The SAM project describes valid-day counts as coverage rather than unjustified absence. The colleague's AbsenceDays label is stronger than the evidence supports.

### 29. Which timestamp anomalies should your code detect? — Code

**Model answer:** It should detect missing or duplicate employee-date keys, incomplete pairs, invalid timestamps, date mismatches, zero or negative durations and durations exceeding 24 hours. A potential night shift should be flagged separately, since crossing midnight is not automatically an error. Aggregates should use an explicitly defined set of valid pairs.

### 30. What is the difference between the A, C, D and S feature sets? — Project

**Model answer:** In the colleague's notebook, A contains professional HR and survey features, C adds average presence, D adds further attendance indicators, and S adds sensitive attributes to C for an experiment. SAM also has A and C, but some other letters refer to different selections. We must compare the actual column lists rather than assuming that a shared letter means identical inputs.

## 7. Encoding, scaling and pipelines

### 31. Why do you use One-Hot Encoding? — Theory / Code

**Model answer:** It represents nominal categories as indicator columns without imposing an artificial numerical order. For example, departments do not have a meaningful distance such as department 3 being twice department 1. The encoder is fitted within the training pipeline, and its handling of unknown categories must be documented.

### 32. Why is BusinessTravel represented differently in the two projects? — Project / Critical

**Model answer:** The colleague maps travel frequency to 0, 1 and 2, treating it as an ordered numerical feature. The retained SAM pipeline handles its string representation through nominal encoding. This changes the modelling assumptions, especially for linear models: numerical coding implies a specific relationship between successive levels.

### 33. Why is scaling useful for logistic regression, SVM and KNN? — Theory

**Model answer:** Their optimisation, regularisation or distance calculations can be affected by differences in feature scale. Standardisation helps avoid a large numerical unit dominating simply because of its magnitude. Tree-based models generally do not require the same scaling. StandardScaler is not an outlier-removal method.

### 34. What do Pipeline and ColumnTransformer each do? — Code

**Model answer:** ColumnTransformer applies different transformations to selected groups of columns, such as numerical, ordinal and nominal features. Pipeline chains preprocessing and the estimator into a single fit and predict interface. During cross-validation, each cloned pipeline learns its transformations from the training fold rather than from the full dataset.

### 35. Does using a pipeline guarantee that the whole experiment is leakage-free? — Critical

**Model answer:** No. A pipeline protects the operations placed inside it, but it cannot fix a bad split, target-dependent grouping or model choices made using evaluation results. Hyperparameter search, feature selection, threshold choice and calibration also need appropriate boundaries. We must audit the complete procedure, not just the preprocessing code.

## 8. Models and mathematical principles

### 36. How does logistic regression produce an attrition score? — Theory

**Model answer:** It calculates a linear score z = b + sum(beta_j × x_j), then applies the sigmoid p = 1 / (1 + exp(-z)). The result is between 0 and 1. The coefficients describe changes in log-odds under the model assumptions; they do not demonstrate causal effects.

### 37. What is the difference between a decision tree and a Random Forest? — Theory

**Model answer:** A decision tree uses a sequence of splits to partition the feature space. A Random Forest combines many trees fitted with randomness in observations and candidate features. Averaging their predictions often reduces variance compared with one tree, although a forest can still overfit and is less directly interpretable than a small tree.

### 38. What is the main difference between Random Forest and Gradient Boosting? — Theory

**Model answer:** Random Forest mainly averages trees trained with random variation, whereas Gradient Boosting builds trees sequentially to improve the current model according to a loss function. Boosting controls the contribution of new trees through a learning rate. Both approaches need regularisation and appropriate validation; neither is universally better.

### 39. Why compare XGBoost and simpler models? — Theory / Project

**Model answer:** XGBoost provides a powerful boosting implementation with additional regularisation and sampling controls. However, complexity does not guarantee better generalisation, calibration or operational usefulness. Comparing it with logistic regression and constrained tree models shows whether the additional complexity provides a useful benefit under the chosen protocol.

### 40. Why include a DummyClassifier? — Theory / Project

**Model answer:** It provides a baseline that does not learn meaningful feature relationships. With around 16% attrition, predicting no departures gives roughly 84% accuracy while detecting none of them. A useful model should therefore be assessed against an appropriate baseline using more than accuracy.

## 9. Imbalance, thresholds and classification metrics

### 41. What do TP, FP, TN and FN mean in this project? — Theory

**Model answer:** A true positive is a departure correctly flagged by the model. A false positive is a non-departure incorrectly flagged. A true negative is a non-departure correctly left unflagged, and a false negative is a departure the model misses. The positive class is Attrition = 1.

### 42. What are TPR, recall and FPR? — Theory

**Model answer:** TPR and recall are the same quantity: TP / (TP + FN), the proportion of departures detected. FPR is FP / (FP + TN), the proportion of non-departures incorrectly flagged. A higher recall usually comes with more false alerts when we lower the threshold, so both rates should be examined together.

### 43. What are precision and F1-Score? — Theory

**Model answer:** Precision is TP / (TP + FP): among the alerts, how many correspond to observed departures? F1 is 2 × precision × recall / (precision + recall). It summarises their balance but does not represent all business costs, calibration quality or fairness requirements.

### 44. Why do you report Average Precision as well as ROC-AUC? — Theory / Project

**Model answer:** ROC-AUC measures how well scores rank positives above negatives across thresholds. Average Precision summarises precision at increases in recall and is particularly informative when the positive class is uncommon. AP depends on class prevalence and should not be confused with accuracy or a trapezoidal PR area. We must compare it within clearly specified populations.

### 45. How do class weighting, resampling and threshold adjustment differ? — Theory / Critical

**Model answer:** Weighting changes the training loss, resampling changes the training sample, and threshold adjustment changes how existing scores become binary decisions. Weighting and resampling can alter both score ranking and calibration; they are not simply threshold shifts. A threshold should be selected within development data and assessed on observations not used to choose it.

## 10. Cross-validation, tuning and model selection

### 46. Why do you use grouped cross-validation? — Theory / Project

**Model answer:** Members of the same repeated-profile family are dependent. If they appear on both sides of a fold, the model may effectively be evaluated on profiles it already knows. Grouped splitting keeps each complete family in one side of every split. Stratification additionally aims to maintain a suitable class balance.

### 47. What is nested cross-validation? — Theory

**Model answer:** The inner loop selects settings using only the outer training data. The selected procedure is then evaluated on the outer validation fold, which was excluded from that choice. Repeating this estimates the performance of the selection procedure. With repeated profiles, the group boundary must be respected in both loops.

### 48. How do the validation procedures differ between SAM and the colleague's notebook? — Project / Critical

**Model answer:** SAM's optimisation stage uses five grouped outer folds and three grouped inner folds. The colleague uses repeated stratified cross-validation, selects hyperparameters on the full training partition, then evaluates the selected settings again within that partition. That is not nested evaluation of the search and can produce optimistic selection scores, even though preprocessing is inside a pipeline.

### 49. Why does the colleague retain Random Forest while SAM retains Gradient Boosting? — Project / Critical

**Model answer:** The protocols use different data representations, folds, candidate settings and selection rules. The colleague accepts models within 0.03 AP of the best and ranks Random Forest before boosting for explainability. SAM uses a 0.005 AP band with different predefined tie-breaks. In SAM, the selected C Gradient Boosting has about 0.469 AP versus about 0.421 for its regularised Random Forest candidate; these are selection scores, not directly comparable to the colleague's test results.

### 50. Why should you not change the retained model after seeing which candidate performs best on the test? — Critical

**Model answer:** The test would become another selection set, making its winning score optimistic. We should preserve the model chosen under the declared protocol and record the other test results as historical observations. Further selection needs an explicitly revised development plan and an honest account of the data already exposed.

## 11. Optimisation, overfitting and calibration

### 51. How do you diagnose overfitting and underfitting? — Theory

**Model answer:** High training performance with substantially worse validation performance suggests overfitting. Poor performance on both can suggest underfitting, but also weak features, noisy labels or a difficult problem. Learning curves and controlled comparisons help distinguish these explanations. A small train–validation gap alone does not prove that a model is adequate.

### 52. Which hyperparameters can regularise tree-based models? — Theory / Code

**Model answer:** We can limit depth, increase minimum leaf size and restrict candidate features. For boosting, learning rate, the number of estimators and subsampling also interact. Regularisation trades flexibility against variance, so changes must be assessed under the same validation protocol rather than selected from test performance.

### 53. What did regularisation change for the historical SAM Gradient Boosting C model? — Project

**Model answer:** The documented mean training AP decreased from about 0.931 to 0.773, while validation AP increased from about 0.412 to 0.469. The gap was reduced, but it remained substantial. These are development results for fixed configurations on the recorded folds, not proof of independent real-world generalisation.

### 54. Why was the later 11ter candidate not adopted despite a higher mean AP? — Project / Critical

**Model answer:** Its mean AP was approximately 0.476 versus 0.469 for the historical fixed reference, an improvement of about 0.007. This did not satisfy the predefined minimum gain of 0.02, and the exploratory interval for the AP difference included zero. Other adoption safeguards were also not established. Keeping the historical model respects the decision rule instead of lowering the requirements after seeing the results.

### 55. What is probability calibration, and how would you assess or improve it? — Theory / Critical

**Model answer:** A calibrated score of 0.30 should correspond approximately to a 30% observed positive rate among comparable predictions. Reliability plots, Brier score and log-loss help assess probability quality, although the latter two are not measures of calibration alone. A calibrator must be fitted within the permitted training data and assessed externally; we should not choose it from the final test curve.

## 12. Statistics and explainability

### 56. How do you interpret a logistic-regression coefficient and its odds ratio? — Theory / Code

**Model answer:** A coefficient is a change in log-odds for a one-unit increase in the encoded input, holding the other inputs fixed within the model. Exponentiating it gives an odds multiplier, not a probability multiplier. For a standardised numerical feature, one unit means one training standard deviation. The interpretation of categorical coefficients depends on the encoding and reference scheme.

### 57. Does the colleague's One-Hot Encoding create an omitted reference category? — Code / Critical

**Model answer:** No: the encoder does not use drop='first'. We should not describe each exponentiated category coefficient as an odds ratio relative to an omitted category. A comparison between two categories involves a coefficient contrast and appropriate uncertainty. Regularisation and correlated predictors also limit simple inferential interpretations.

### 58. How do permutation importance, SHAP and Partial Dependence Plots differ? — Theory

**Model answer:** Permutation importance measures how much predictive performance changes when a feature is shuffled. SHAP attributes a model prediction to feature contributions relative to a specified explanation setup. PDP averages model responses when a feature is varied across observations. These methods explain model behaviour, not causal effects, and correlated features can complicate all three interpretations.

### 59. Why should bootstrap resampling respect profile families? — Theory / Critical

**Model answer:** Resampling individual rows would incorrectly treat dependent copies as independent evidence. We should resample whole families and use the same draws for paired model comparisons. Intervals based on fixed predictions remain conditional: they do not automatically capture uncertainty from refitting, repeated model selection or earlier exploration.

### 60. Can overlapping intervals or an AP difference smaller than one fold standard deviation prove that two models are equivalent? — Critical

**Model answer:** No. Those observations do not establish either a formal difference test or statistical equivalence. A paired comparison of differences is more appropriate than comparing separate intervals, and equivalence requires a justified margin and a suitable procedure. We should say that the evidence is insufficient to establish superiority, rather than claiming that the models are proven equal.

## 13. Test exposure, fairness and privacy

### 61. Was the reserved test completely unseen throughout the whole project? — Project / Critical

**Model answer:** We cannot claim that. SAM already documented exploratory exposure before reservation, and the colleague later used the common corpus for demonstrations and additional analyses. The reserved SAM test files were not opened during our recent interface work, but this does not erase earlier exposure. Exact intersections require the private partition assignments, which are not in the published SAM export.

### 62. Would creating a new random split of the same data give you a new independent test? — Critical

**Model answer:** No. The same underlying profiles may already have influenced exploration, features or selection decisions. A new split changes the arrangement but does not undo that information. A stronger independent evaluation would use a genuinely separate cohort or source that remained outside development.

### 63. Does excluding age, gender and marital status guarantee fairness? — Theory / Critical

**Model answer:** No. Other variables, such as experience, job level or career history, can act as proxies. Fairness also depends on outcomes, thresholds and the context of use. We need explicit criteria, group-level error rates, adequate independent sample sizes and uncertainty estimates, rather than relying only on feature exclusion.

### 64. How should you interpret a recall of zero in a subgroup with only three departures? — Theory / Critical

**Model answer:** It describes what happened in a very small sample, but it is highly uncertain. We should report the denominator and avoid concluding that the model always fails for that population. Where disclosure or instability is a concern, small cells should be suppressed or combined under a predefined rule. SAM and the colleague also use different populations and age bands, which prevents a direct fairness comparison.

### 65. What privacy problems remain after removing EmployeeID? — Theory / Project

**Model answer:** Combinations of salary, role, age or career characteristics may still identify or reveal information about a person. Small-group summaries and differences between totals can also disclose information. Removing an identifier is therefore not sufficient: access control, minimisation, aggregation rules and restrictions on exports remain necessary.

## 14. Interface, predictions and saved models

### 66. What do predict_proba and the alert threshold each do in the interface? — Code

**Model answer:** predict_proba returns a class score from the fitted pipeline; we must identify the column corresponding to class 1. The alert compares that score with the model's threshold using the declared rule p >= threshold. The interface should keep the exact threshold for calculations and round only the displayed value.

### 67. What is the difference between an evaluated model and a model refitted for demonstration? — Project / Critical

**Model answer:** The evaluated model was fitted on its development partition and assessed under a specific protocol and threshold. Refitting on more observations creates a different object, and recalculating the threshold changes its decision policy. We can report the old evaluation as historical evidence for the earlier version, but cannot present it as a new independent validation of the refitted object.

### 68. Why do the displayed TPR, FPR, F1, precision and recall stay fixed when the fictitious profile changes? — Project / Theory

**Model answer:** These metrics summarise predictions against known outcomes for an evaluated dataset. A single fictitious profile has no observed future departure label, so it cannot provide those dataset-level performance measures. Changing the profile changes its predicted score, while the selected model's historical metrics remain fixed.

### 69. Why did the Jupyter interface fail to render, and what did you change? — Code / Project

**Model answer:** VS Code reported that it could not render the Jupyter widget MIME output, even though the inference code and saved widget state were present. This was a presentation failure, not evidence that the classifier had failed. We provided a standard HTML notebook preview and a separate widget-free HTML page with model and fictional-profile selectors. The exact internal renderer failure was not conclusively diagnosed.

### 70. Does the widget-free HTML page calculate a new prediction for any profile entered by a user? — Project / Critical

**Model answer:** No. It displays 36 predictions precomputed from the saved models for three entirely fictional scenarios across twelve models. The selectors choose among those recorded results, so the page works without loading models or sending employee information. It should not be described as an unrestricted live prediction service.

## 15. Code architecture, security and reproducibility

### 71. Why must you avoid loading an arbitrary Joblib file? — Code / Security

**Model answer:** Joblib relies on executable Python serialisation, so loading an untrusted file can execute code. We should accept only approved model files, verify their hashes against a trusted manifest and use the intended environment. A hash establishes identity with a reference; it does not make an unknown reference trustworthy.

### 72. Why do you lock dependency versions and separate environments? — Code

**Model answer:** Fitted pipelines depend on library behaviour and serialisation formats. SAM's frozen models use scikit-learn 1.9.1, while the colleague's models use 1.10.0. Mixing these environments can produce failures or unsupported behaviour. We record exact dependencies, test reloading and distinguish functional compatibility checks from a guarantee of identical behaviour in every environment.

### 73. What should CSV and prediction-input validation check? — Code

**Model answer:** It should check required columns, types, finite numbers, allowed ordinal codes, unknown categories and consistent units. It should also handle empty or oversized files and contradictory profiles, such as time with a manager exceeding company tenure. These technical checks do not themselves authorise real individual scoring or solve small-group disclosure.

### 74. What did you test for the new interface, and what did you not establish? — Code / Critical

**Model answer:** We checked inference on fictional profiles, model-file integrity and the association of each selected model with its metrics. The widget-free presentation tests cover 36 model/profile selections and three full comparisons; the HTML notebook was also executed. These checks do not establish real HR validity, independent predictive performance or visual compatibility with every browser and editor.

### 75. How do the frontend, backend, ML service and LLM differ in the wider architecture? — Code / Project

**Model answer:** The frontend collects input and displays responses; the backend validates requests and coordinates services. The ML service applies a frozen predictive pipeline, while the LLM supports conversation and explanation. The LLM must not invent missing feature values or probabilities. Components on separate Git branches do not prove that the complete application has been integrated and tested end to end.

## 16. Recommendations, governance and difficult jury questions

### 76. Why is a 14% predicted-score reduction different from a 14% reduction in real departures? — Critical

**Model answer:** The first is a model-based simulation of how scores change after hypothetical feature edits. It is not an observed intervention outcome and does not identify a causal effect. We need a prospective evaluation of real outcomes before claiming that a policy reduces departures by any particular amount.

### 77. How do you explain the 14% single-scenario reduction versus the 10.3% combined reduction? — Project / Critical

**Model answer:** The scenarios are different: the 14% result uses an eight-hour presence cap, whereas the combination uses a nine-hour cap together with other edits. They are not nested interventions, so those numbers are not an arithmetic contradiction. However, the statement that the combination is the strongest scenario is inconsistent with the displayed results and should be corrected.

### 78. How would you test an HR recommendation in practice? — Project / Theory

**Model answer:** Define a prospective pilot with responsibilities, outcomes, a timetable and stopping rules before collecting results. Where feasible, randomisation at an appropriate organisational level strengthens causal interpretation; otherwise, comparability and prior trends require careful assessment. Measure actual retention and employee well-being, protect small groups and monitor harmful unintended effects.

### 79. How do the seven ALTAI requirements apply to your project? — Project

**Model answer:** They concern human agency and oversight, technical robustness and safety, privacy and data governance, transparency, diversity and fairness, societal and environmental well-being, and accountability. We translate them into concrete controls, such as restricted use, group-aware evaluation, documented limitations, protected outputs and named decision-makers. Listing the requirements is not the same as demonstrating that every control is implemented.

### 80. What are the main strengths, limitations and next steps of HumanForYou? — Project / Critical

**Model answer:** Its strengths include multiple data sources, group-aware historical work, documented model comparisons and an interface that exposes the limits of the metrics. Its limitations include artificial repetition, uncertain badge provenance, historical data exposure and differences between the two protocols. Next, reconcile the methods and decision rules, preserve historical objects and seek an appropriately independent cohort or prospective pilot before making real HR claims.

## Quick-reference sheet

### Core formulas

- Positive class: departure, Attrition = 1.
- Recall = TPR = TP / (TP + FN).
- FPR = FP / (FP + TN).
- Precision = TP / (TP + FP).
- F1 = 2 × Precision × Recall / (Precision + Recall).
- Specificity = TN / (TN + FP) = 1 − FPR.
- Accuracy = (TP + TN) / (TP + FP + TN + FN).
- Balanced accuracy = (TPR + Specificity) / 2.
- Logistic score: p = 1 / (1 + exp(-(b + sum(beta_j × x_j)))).

When a denominator is zero, the theoretical metric is undefined. Explain the convention used in the code instead of treating the software's replacement value as an observed property of the population.

### Project facts to remember

| Item | Correct speaking point |
|---|---|
| Corpus | 4,410 observations, organised into 1,470 repeated-profile families |
| SAM development/reserved sizes | 3,528/882 observations = 1,176/294 families |
| Colleague's sizes | 1,176/294 representatives; identical membership with SAM is not established |
| SAM A / C | 21 professional features / 22 with mean presence |
| SAM retained models | Gradient Boosting, 200 estimators, depth 2, learning rate 0.05, minimum leaf 12, subsample 0.8, seed 42, unweighted |
| SAM A threshold | 0.23557583879360103 |
| SAM C threshold | 0.17777829345748677 |
| Selection bands | SAM: 0.005 AP; colleague: 0.03 AP, with different tie-breaks |
| Colleague's retained model | Optimised Random Forest under its own selection rule |
| Historical colleague RF test metrics | AP≈0.403, ROC-AUC≈0.762, recall≈0.447, precision≈0.375, F1≈0.408 |
| Historical colleague RF confusion counts | TP=21, FP=35, FN=26, TN=212 |
| New widget-free demonstration | 12 models × 3 fictional scenarios = 36 precomputed predictions |
| Historical versus current metrics | Old evaluation metrics do not independently validate refitted demonstration weights |
| Generalisation claim | Academic predictive evidence with important limitations; no demonstrated real HR effectiveness |

### Statements to avoid in the oral examination

| Avoid saying | Say instead |
|---|---|
| “We have 4,410 independent employees.” | “We have 4,410 observations in 1,470 repeated-profile families.” |
| “The three copies are completely identical.” | “We identified repeated HR profiles; missingness and badge information require separate checks.” |
| “Our test has always been completely unseen.” | “Earlier global exploration and the colleague's experiments exposed the common corpus.” |
| “A new split makes the data independent again.” | “Repartitioning does not erase earlier exposure.” |
| “The pipeline eliminates all leakage.” | “It protects the transformations inside it; the overall protocol still needs auditing.” |
| “Random Forest is statistically better.” | “It was retained under the colleague's specific rule; superiority was not established.” |
| “No significant difference means equivalent models.” | “Insufficient evidence of superiority is not proof of equivalence.” |
| “Age exclusion guarantees fairness.” | “Proxies and outcome disparities can remain.” |
| “Badge time measures effective work.” | “It measures elapsed presence under the available recording assumptions.” |
| “The simulation proves a 14% reduction in departures.” | “It shows a 14% relative change in the mean predicted score for that scenario.” |
| “The new interface recomputes model quality for each profile.” | “It displays the selected model's historical dataset-level metrics.” |
| “The HTML page can score any employee.” | “It selects among precomputed predictions for three fictional scenarios.” |

## How to practise

1. Answer the basic questions in 30–45 seconds each without reading.
2. Practise the critical questions in 60–90 seconds, stating the limitation before defending the useful parts of the work.
3. For code questions, explain the inputs, the operation, the output and the failure that the check prevents.
4. Keep SAM results, the colleague's historical evaluation and the refitted demonstration objects clearly separated.
5. If evidence is missing, say: “We have not established that yet; this is how we would verify it.”
