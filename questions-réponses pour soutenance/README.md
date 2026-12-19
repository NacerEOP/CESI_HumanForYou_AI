# Oral practice for the HumanForYou presentation

**140 questions in English, with a model answer immediately below each question.**

Use this page directly on GitHub, or open [the plain-text file](questions-r%C3%A9ponses.txt).

[Coverage map and revision priorities](COUVERTURE.md): check which questions cover each part of the project.

Practice: answer aloud before reading the model answer. Start with the project basics, then work through the code and critical jury questions. The final section contains formulas, project facts and statements to avoid.

These speaking notes are based on the project versions reviewed on 18-19 December 2026. They distinguish SAM, the colleague's historical notebook and the demonstration. Later changes to the final submission should be checked against these notes; the notes are not a new scientific validation.

---

# HumanForYou — Oral Examination Questions and Model Answers

140 questions covering the project from the business problem to the code, evaluation, interface and limitations.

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

## 17. Exploratory analysis and statistical assumptions

### 81. How do you distinguish numerical, ordinal and nominal variables? — Theory / Project

**Model answer:** Numerical variables measure quantities, such as salary or years of experience. Ordinal variables have an order, such as satisfaction scores, but their distances are not necessarily equal. Nominal variables, such as departments, have no inherent order. This distinction determines suitable summaries, visualisations and encodings.

### 82. When would you use Pearson correlation rather than Spearman correlation? — Theory

**Model answer:** Pearson correlation summarises linear association between numerical values and is sensitive to extreme observations. Spearman correlation uses ranks and captures monotonic association without requiring equal numerical spacing. Neither coefficient proves causality, and a low value does not rule out a nonlinear predictive relationship.

### 83. What do MCAR, MAR and MNAR mean for missing values? — Theory / Critical

**Model answer:** MCAR means missingness is independent of observed and unobserved values. Under MAR, missingness may depend on observed information but not on the missing value after conditioning on that information. MNAR means dependence on unobserved information remains. The observed data alone generally cannot establish which mechanism generated our missing values.

### 84. Why should you examine feature distributions before choosing a transformation? — Theory / Code

**Model answer:** Distributions reveal skew, extreme values, impossible codes, constants and limited variability. For example, a log transformation may help a linear model represent a skewed positive quantity, but it should not be applied automatically or selected from test performance. We must also preserve units and explain how the transformed feature is interpreted.

### 85. What is multicollinearity, and how could it affect this project? — Theory / Project

**Model answer:** Multicollinearity occurs when predictors contain strongly overlapping information, such as experience, tenure and time with the current manager. It can make individual coefficients unstable and complicate attribution. Predictive performance may remain useful, but interpreting one coefficient as an isolated effect becomes more difficult. Penalisation can help stability without establishing causality.

## 18. Preprocessing choices in detail

### 86. What happens when OneHotEncoder encounters an unknown category? — Code

**Model answer:** With handle_unknown='ignore', an unseen category is represented by zeros across that feature's indicator block. This avoids an exception but does not make the category familiar or meaningful to the model. The application should make its policy explicit, for example by rejecting unsupported values or flagging the prediction as outside the known categories.

### 87. How do StandardScaler, RobustScaler and MinMaxScaler differ? — Theory / Code

**Model answer:** StandardScaler uses the training mean and standard deviation. RobustScaler typically centres on the median and scales using an interquartile range. MinMaxScaler uses the training minimum and maximum; later values can fall outside the requested interval. None of these methods automatically fixes invalid data or removes outliers.

### 88. Why are missing-value indicators sometimes useful? — Theory / Critical

**Model answer:** An indicator allows a model to distinguish an observed value from an imputed value. Missingness may contain predictive information, but it may also reflect collection practices or sensitive circumstances. Indicators must be constructed within a controlled pipeline, assessed on development data and justified rather than treated as evidence of a known missingness mechanism.

### 89. Why should we not automatically encode every ordinal variable as equally spaced numbers? — Theory

**Model answer:** Coding satisfaction as 1, 2, 3 and 4 assumes a numerical progression that may be too restrictive, especially for a linear model. One-Hot Encoding allows separate category contributions but increases dimensionality and ignores ordering. The representation should reflect the measurement scale and be compared within the permitted development protocol.

### 90. Why should you check whether the three copies have different observed values before consolidating them? — Project / Critical

**Model answer:** Consolidating values assumes that the copies describe the same underlying quantity and that their observations are compatible. Conflicting known values cannot be resolved by automatically keeping the first row or averaging everything. Different badge records may represent a distinct measurement process. The consolidation rule must be justified and versioned without rewriting historical evaluations.

## 19. Algorithms that need more detailed explanations

### 91. How does an RBF-kernel SVM work, and what do C and gamma control? — Theory

**Model answer:** An RBF kernel measures similarity in a nonlinear feature space, allowing a nonlinear decision boundary. C controls the trade-off between margin regularisation and penalties for training errors. Gamma controls how local the influence of an observation is. Scaling matters, and the combination of C and gamma must be selected within training folds.

### 92. How does KNN classify an observation, and what does k change? — Theory

**Model answer:** KNN uses the labels of nearby training observations under a chosen distance. A small k can produce a flexible, noisy boundary, while a larger k smooths the decision and may miss local patterns. Scaling, distance choice and class imbalance matter. Retaining the training observations also has memory and confidentiality implications.

### 93. What is the curse of dimensionality, and why can it affect KNN after One-Hot Encoding? — Theory

**Model answer:** As dimensionality increases, data become sparse and distances can become less informative. One-Hot Encoding can add many dimensions, some representing rare categories. This can weaken nearest-neighbour relationships. It does not prove KNN cannot work, but it helps explain why distance-based methods need careful representation and validation.

### 94. How do Extra Trees differ from Random Forest? — Theory

**Model answer:** Both average multiple randomised decision trees. Extra Trees typically introduce additional randomness by drawing candidate split thresholds, whereas Random Forest searches for the best split among its candidate features. Bootstrap behaviour also depends on the configuration. The extra randomness changes the bias–variance trade-off; it does not guarantee better performance.

### 95. Why did you not make a neural network the main model? — Project / Critical

**Model answer:** We have a modest number of independent profile families, tabular predictors and strong requirements for traceability and explanation. Simpler baselines and tree ensembles are reasonable first choices. A neural network would add tuning and validation requirements without a demonstrated benefit here. This does not establish that neural networks are universally unsuitable for tabular HR data.

## 20. Logistic regression, losses and optimisation

### 96. Which loss does logistic regression minimise? — Theory

**Model answer:** Logistic regression usually minimises binary log-loss, possibly with a regularisation penalty and sample weights. Log-loss penalises confident incorrect predictions strongly. Minimising it is different from directly maximising accuracy, F1 or Average Precision, which explains why the training objective and selection metric need to be distinguished.

### 97. What is the difference between L1 and L2 regularisation? — Theory

**Model answer:** L1 penalises the sum of absolute coefficient values and can drive some coefficients to zero. L2 penalises the sum of squared coefficients and usually shrinks them more smoothly. Their effects depend on feature scale, correlated variables and solver support. Zero or nonzero coefficients are not a causal selection result.

### 98. What does C mean in scikit-learn's LogisticRegression? — Code

**Model answer:** C is the inverse of regularisation strength: smaller C generally means stronger regularisation, and larger C means weaker regularisation. It is a hyperparameter chosen through development validation. We should not confuse it with the project's feature set C, which is a separate naming convention.

### 99. Why do solver choice and convergence warnings matter? — Code

**Model answer:** Solvers differ in their supported penalties and numerical optimisation methods. A convergence warning means the algorithm has not met its stopping criterion; it should be investigated rather than hidden. We may need to check scaling, the iteration limit, tolerance, solver compatibility or separation, while keeping the evaluation protocol unchanged.

### 100. What are model parameters and hyperparameters? — Theory

**Model answer:** Parameters are estimated during fitting, such as logistic coefficients or tree split rules. Hyperparameters govern the learning procedure, such as C, maximum tree depth or the number of trees. Hyperparameters are selected using permitted development data; their selection itself can overfit if we repeatedly reuse the same evaluation results.

## 21. Tree ensembles and their hyperparameters

### 101. What do Gini impurity and entropy measure in a classification tree? — Theory

**Model answer:** Both describe how mixed the class labels are within a node. Gini impurity is 1 minus the sum of squared class proportions; entropy is the negative sum of p times log(p). A split is evaluated through its weighted impurity reduction. Low training impurity alone does not imply good generalisation.

### 102. How do max_depth, min_samples_leaf and min_samples_split differ? — Code

**Model answer:** max_depth limits the length of a tree's decision paths. min_samples_leaf sets a lower bound on the observations in a leaf, while min_samples_split sets a minimum node size before splitting is considered. These controls interact. If several are changed together, the observed improvement cannot be attributed to just one without a controlled comparison.

### 103. Does increasing n_estimators have the same effect in Random Forest and Gradient Boosting? — Theory

**Model answer:** No. More Random Forest trees primarily improve the averaging of randomised trees, often with diminishing returns and greater computation. More boosting iterations continue modifying the fitted function and can increase complexity and overfitting. In boosting, the effect must be considered together with learning rate and other regularisation settings.

### 104. How do learning_rate and n_estimators interact in boosting? — Theory

**Model answer:** A smaller learning rate reduces the contribution of each added tree and often requires more trees to learn a useful function. Different combinations can have different generalisation and computational costs. Simply increasing the number of trees or decreasing learning rate does not guarantee an improvement.

### 105. What do row and feature subsampling contribute to an ensemble? — Theory / Code

**Model answer:** Sampling rows or candidate features introduces randomness and can reduce dependence or overfitting, depending on the algorithm. It also changes computation and the information available to individual trees. A fixed seed supports reproducibility, but versions, input order and parallel numerical behaviour can still affect exact results.

## 22. Imbalance and resampling in detail

### 106. How are balanced class weights calculated, and where should they be calculated? — Code

**Model answer:** A common binary balanced weight is n divided by twice the number of training observations in that class. It gives each class equal total training weight. The counts must come from the training portion of the current fit, not from validation or test labels. In SAM, Gradient Boosting receives training-only sample weights when that option is used.

### 107. How do random oversampling, random undersampling and SMOTE differ? — Theory

**Model answer:** Random oversampling repeats minority observations, undersampling removes some majority observations, and SMOTE creates synthetic minority examples by interpolation. Oversampling can reinforce repeated information, undersampling can discard useful information and SMOTE can produce implausible combinations. Each method belongs inside the training part of a properly validated procedure.

### 108. Why is ordinary SMOTE problematic after One-Hot Encoding? — Theory / Project

**Model answer:** Interpolation between category indicators can produce fractional values, such as 0.4 and 0.6, rather than a valid single category. Numerical interpolation can also invent invalid ordinal scores. The colleague tested this representation, so its limitations should be acknowledged. SAM's historical optimisation did not use SMOTE; it compared weighting without generating additional employees.

### 109. What does SMOTENC change, and would it automatically solve our data issues? — Theory / Critical

**Model answer:** SMOTENC explicitly handles a mixture of numerical and categorical features instead of treating every column as continuous. It is a potential alternative for appropriate mixed data, but it does not establish realism, fairness or independent observations. It still requires a justified representation, training-only application and a separately authorised experiment.

### 110. Why must family boundaries remain intact when testing imbalance treatments? — Critical

**Model answer:** No resampling strategy should let copies or descendants of one profile family cross a training–validation boundary. The original observations must be split by group before any training-only resampling. We must also check whether each inner training fold contains enough minority examples for the chosen method; an invalid fold cannot be repaired by using validation observations.

## 23. Threshold selection and decision policies

### 111. Is 0.5 always an incorrect threshold for an imbalanced problem? — Theory / Critical

**Model answer:** No. Its suitability depends on probability quality, class prevalence, decision costs and the objective. It may be a useful baseline, but it is not automatically optimal for F1 or the intended application. We select any alternative within development data and report how recall and false alerts change.

### 112. How does precision_recall_curve support choosing an F1 threshold? — Code

**Model answer:** It returns precision and recall values associated with score thresholds. The precision and recall arrays contain an extra endpoint, so threshold-based F1 calculations must align the arrays correctly. The selection code should handle zero denominators, use the declared comparison rule and avoid rounding scores before selecting the threshold.

### 113. How does SAM resolve ties when several thresholds achieve the same F1? — Project / Code

**Model answer:** SAM selects the largest threshold among F1 values tied within its declared numerical tolerance of 1e-12. This gives fewer alerts among equivalent F1 choices. The colleague's argmax approach selects the first maximum, so the tie policy can differ. Such details should be recorded before evaluation rather than chosen after inspecting the test.

### 114. Why is the maximum F1 on the OOF predictions used to choose a threshold optimistic? — Theory / Critical

**Model answer:** Those predictions are out of fold for model fitting, but their labels are still used to search for the best threshold. Reporting the same maximum as an independent estimate ignores this selection. The entire threshold-selection policy should be evaluated on an outer fold excluded from that choice.

### 115. How could decision costs affect the threshold? — Theory / Critical

**Model answer:** If scores are calibrated probabilities, and only false positives and false negatives have constant costs, the minimum-expected-cost threshold is C_FP divided by C_FP plus C_FN. This result depends on those assumptions and does not automatically apply to uncalibrated scores. Our project does not have validated operational HR costs or authorisation for individual decisions, so we should not invent an optimal business threshold.

## 24. Numerical exercises and metric subtleties

### 116. Using TP=21, FP=35, FN=26 and TN=212, calculate the historical Random Forest metrics. — Exercise

**Model answer:** Recall and TPR are 21/47, approximately 44.7%. Precision is 21/56, or 37.5%. FPR is 35/247, approximately 14.2%. F1 is 42/103, approximately 0.408, and accuracy is 233/294, approximately 79.3%. These calculations use already published aggregate counts, not a new evaluation of test observations.

### 117. What do specificity and negative predictive value add to the confusion matrix? — Theory

**Model answer:** Specificity is TN/(TN+FP), the proportion of non-departures correctly left unflagged. Negative predictive value is TN/(TN+FN), the proportion of non-alerts corresponding to actual non-departures. They have different denominators and answer different questions. As with precision, predictive values depend on the population's prevalence and the decision policy.

### 118. Why might you report F2, MCC or balanced accuracy in addition to F1? — Theory

**Model answer:** F2 places more emphasis on recall than F1. MCC summarises association between binary predictions and outcomes using all four confusion counts. Balanced accuracy averages sensitivity and specificity, giving each class equal importance. They offer complementary views, but none defines the ethical acceptability or operational value of a model.

### 119. Why can mean fold AP differ from AP calculated on pooled OOF predictions? — Theory / Critical

**Model answer:** AP is nonlinear, so averaging separate fold values is not equivalent to calculating it after combining the predictions. Score scales and class composition can also differ between folds. We must label the aggregation method and avoid presenting these values as interchangeable, particularly when some fitted models use different weighting or calibration policies.

### 120. What happens to ROC-AUC and AP after a strictly increasing transformation of the scores? — Theory

**Model answer:** A strictly increasing transformation preserves ranking, so ROC-AUC and AP are unchanged when the ordering and tie structure remain unchanged. Probability losses and decisions at a fixed numerical threshold can still change. A non-strict transformation can create ties, and a transformation learned separately in different folds need not preserve the ranking of pooled predictions.

## 25. Diagnostic curves and analysis of errors

### 121. What does a learning curve show? — Theory

**Model answer:** It plots performance against the quantity of training data, typically showing training and validation scores. A persistent gap can suggest high variance, while low converging scores can indicate limited model capacity or limited information. In our project, training sizes must be defined using complete families, and the curve must not be used to tune on the reserved test.

### 122. How does a validation curve differ from a learning curve? — Theory

**Model answer:** A validation curve varies a hyperparameter, such as tree depth, while keeping the training-size protocol fixed. A learning curve varies the amount of training data. Both can diagnose generalisation, but selecting settings from their validation results is still development and must be accounted for in the evaluation procedure.

### 123. What should an aggregated false-positive and false-negative analysis contain? — Project / Code

**Model answer:** It should describe where errors concentrate across justified professional groups, missingness patterns or presence ranges, with denominators and uncertainty. We should use permitted development OOF results, account for families and protect small cells. This analysis can motivate hypotheses but should not create lists of employees to target or silently trigger test-driven feature selection.

### 124. Is the standard deviation across feature permutations a confidence interval? — Theory / Critical

**Model answer:** No. It mainly describes variability across repeated shuffles on the same evaluation sample. It is not automatically uncertainty about a broader population or model refitting. An importance exceeding twice this standard deviation does not establish a statistically reliable causal effect.

### 125. Why do calibration plots need bin counts and uncertainty? — Theory

**Model answer:** An observed departure rate in a small bin can vary substantially. Quantile bins help distribute observations but do not guarantee enough positive outcomes or stable estimates. We should show support, recognise the grouped structure and interpret the plot together with probability losses rather than claiming that an attractive curve proves calibration.

## 26. Explaining predictions without overstating them

### 126. What baseline and output scale should be stated when presenting SHAP? — Theory / Code

**Model answer:** We should identify the explainer, background or reference distribution, positive class and output scale. Depending on the model and explanation setup, contributions may refer to a raw margin, log-odds or probability. Mean absolute SHAP values describe contribution magnitude, not its direction or a causal change in departure probability.

### 127. How can correlated predictors affect permutation importance? — Theory

**Model answer:** A correlated predictor may substitute for the shuffled feature, making that feature appear less important. Conversely, shuffling can create unrealistic combinations and distort the measured loss. Importance therefore depends on the fitted model, evaluation data and permutation design. A low value does not establish that a variable has no real-world relevance.

### 128. How does an ICE plot differ from a PDP, and when might ALE help? — Theory

**Model answer:** A PDP averages model responses, while ICE plots show responses for individual reference observations and can reveal heterogeneous patterns. ALE summarises local model changes within observed feature intervals and can reduce some extrapolation problems with correlated features. None of these methods automatically establishes causality or guarantees that every generated combination is plausible.

### 129. Why should SHAP or permutation results from the test not automatically lead to a new feature search? — Critical

**Model answer:** Those explanations reveal information about the evaluation sample. Using them to redesign predictors and then reporting performance on the same sample would reuse it for development. We should document the analysis as post-evaluation exploration and use an explicitly revised protocol with appropriate independent evidence for further claims.

### 130. Why is changing a feature in a simulated profile not a valid personal recommendation? — Critical

**Model answer:** A model-input edit does not prove that the change is feasible, ethical or causally effective. For example, career duration cannot be changed instantly, and lower recorded presence is not equivalent to a healthier workload. Simulated score differences should be presented as model behaviour, not instructions for managing an individual employee.

## 27. Reading and defending the software

### 131. What is the difference between fit, transform and fit_transform? — Code

**Model answer:** fit learns parameters from its inputs, transform applies already learned parameters, and fit_transform performs both on the fitting data. For validation and test inputs, we normally call transform through the fitted pipeline rather than fit_transform. Calling fit again can change the representation and leak evaluation information.

### 132. Why use clone when fitting models in different folds? — Code

**Model answer:** clone creates a new unfitted estimator with the same configuration. It prevents learned state from one fold being reused in another. We must clone the complete pipeline, not only the final classifier, and ensure that any external weighting or threshold logic also uses only the appropriate training portion.

### 133. Why should code inspect model.classes_ rather than assume predict_proba's second column is always the intended class? — Code

**Model answer:** Probability columns follow the estimator's class order. With the confirmed labels 0 and 1, class 1 normally occupies the second column, but a robust contract should verify the classes and locate the intended positive label. This avoids returning the probability of the wrong event after a label or model change.

### 134. How should the backend handle invalid inputs or an unavailable model? — Code / Project

**Model answer:** It should return a controlled validation or availability error, such as the contract's 422 or 503 response, and handle timeouts explicitly. It must not invent a probability or ask the LLM to provide a replacement prediction. The client should explain that no result is available without exposing internal paths, secrets or personal data.

### 135. What is the difference between a local prototype and a production service? — Code / Critical

**Model answer:** A loopback prototype is designed for use on one machine and does not establish production readiness. Wider deployment requires appropriate authentication, access controls, transport protection, request limits, monitoring and operational ownership. CORS is a browser-origin mechanism, not authentication. Technical deployment also does not authorise real individual HR use.

## 28. Reproducibility, teamwork and final defence

### 136. What should a fresh-kernel reproducibility check verify? — Code

**Model answer:** It should confirm the intended environment, dependency versions, working directory, required files and execution order without relying on hidden notebook state. In demonstration mode, it should verify approved weights or fictional snapshots and block unintended training or data access. The full research pipeline is a different execution scope and must not be claimed reproduced by a successful interface run.

### 137. What is data drift, and how would you monitor a future model? — Theory / Project

**Model answer:** Input distributions can change, and the relationship between inputs and outcomes can also change. Monitoring should cover schema, missingness, category coverage and, when reliable outcomes become available, predictive performance, calibration and disparities. A monitoring alert should trigger a controlled review rather than automatic retraining or silent threshold changes.

### 138. What is your backup plan if the live demonstration fails during the presentation? — Project

**Model answer:** We can open the standalone HTML file, which includes the historical metrics and precomputed predictions for the three fictional scenarios. We should explain that it is a saved demonstration rather than pretending a live service is running. Keeping an offline copy and testing the presentation machine reduces dependence on extensions or network access.

### 139. How would you explain your individual contribution without claiming your colleagues' work? — Project

**Model answer:** I would identify the files, commits, experiments or interface changes I actually contributed to and explain how they connect to the group's work. I would distinguish implementation, review and integration from authorship of a model or earlier analysis. The decision register should record real roles and dates rather than invent meetings or validations after the fact.

### 140. How can you show that your presentation covers the official assignment? — Project / Critical

**Model answer:** Build a traceability table linking each official requirement to a notebook section, code component, result and stated limitation. Check the original assignment and workshops rather than assuming our question bank proves compliance. The full official materials were not all available during the review, so exhaustive certification remains open. We can still demonstrate broad coverage of the project components actually examined.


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
