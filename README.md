# Credit default prediction (Give Me Some Credit)

Continuous assessment project for Machine Learning [P375], CUNEF Universidad. Final submission: business problem, data source, formulation, exploratory data analysis (EDA, corrected after the initial submission), approach and metrics, partition, feature engineering, model comparison, hyperparameter selection, final evaluation and conclusions.

**Repository:** https://github.com/CarlosCUNEF/machine_learning_assignment

## Authors

| Full name | CUNEF email |
|---|---|
| Alejandro Alcázar | alejandro.alcazar@cunef.edu |
| Gregorio Atares | gregoriopedro.atares@cunef.edu |
| Carlos Rodrigo | carlos.rodrigo@cunef.edu |

## 1. Business problem

### Why it matters

Lending is the core business of a bank and also its main risk. A loan that is not repaid is a direct loss, and before it is lost the bank has to set aside provisions for it. Each lending decision is a trade-off: a permissive policy raises defaults, and a strict one turns away customers who would have paid.

The size of the problem in figures:

- EU/EEA banks held about EUR 370 billion of non-performing loans (NPLs) at the end of 2025, 1.8% of their loans [1]. The ratio is low on average, but consumer credit and SME loans are the segments with the highest NPL ratios [2].
- In Spain the NPL ratio of credit institutions was 2.59% in May 2026, while consumer-finance companies stood at 5.28% [3]. Unsecured consumer lending, the kind of credit this dataset describes, defaults about twice as often as the average loan.
- In the United States, where the dataset most likely comes from (the variables use US terms such as home equity lines), the annualised charge-off rate on credit card loans at commercial banks was 4.11% in Q4 2025 [4].
- Provisions depend directly on the probability of default. Under IFRS 9 a bank provisions the expected loss of the next 12 months for a performing loan and the lifetime expected loss once its credit risk has increased significantly (stage 2). The expected loss is PD × LGD × EAD, and the model of this project estimates the PD of a borrower. In Q2 2025 EU/EEA banks reported a cost of risk of 48 basis points and 9.4% of their loans in stage 2 [5].

The problem also has a social side. A good scoring system can grant credit to people with a short credit history but a good repayment profile, who would be excluded under rigid criteria.

### What a credit model must satisfy

A credit score cannot be a black box, because regulators require lenders to explain their decisions:

- United States: the Equal Credit Opportunity Act and Regulation B require the lender to give a rejected applicant the specific, principal reasons for the decision. In Circular 2022-03 the CFPB applied this to complex algorithms: a lender may not use a model if it cannot give accurate reasons [6]. The CFPB withdrew that circular in May 2025 together with other guidance [14], but the obligation in the law and in Regulation B did not change.
- European Union: the AI Act classifies AI systems that evaluate the creditworthiness of natural persons or establish their credit score as high-risk (Annex III, point 5(b)) [7]. High-risk systems carry requirements on data quality, documentation, transparency and human oversight, and the EBA has mapped them against the existing banking rules [8]. In the SCHUFA judgment (case C-634/21, 7 December 2023) the Court of Justice of the EU held that a credit score that plays a decisive role in a credit decision is an automated individual decision under article 22 of the GDPR.

Any model we propose must therefore be explainable at the level of the individual applicant, or come with a method that produces those explanations.

### Shortcomings of current solutions

- Fixed rules (for example, "reject if debt is more than X times income") are easy to explain. They treat each variable separately, the thresholds are set by hand, and they age badly when the population changes.
- Traditional scorecards are the industry standard. They split each variable into bins, replace each bin by its weight of evidence (WoE) and fit a logistic regression on the WoE values. The binning already handles non-linear shapes, missing values (they get a bin of their own) and extreme values (they fall in the last bin) [9]. Their limits are elsewhere:
  - Each variable enters the log-odds additively. Interactions, such as high utilization being riskier when income is low, have to be found and built by hand.
  - Risk is constant inside a bin, so the score jumps at the bin edges and the variation within a bin is lost.
  - The bins are designed by an analyst, usually with ad hoc or expert-driven procedures [10], and are often forced to be monotonic so that they are easy to explain. A forced monotonic binning would hide the U-shaped relationship we find between real estate loans and default (EDA, section 6.1).
  - Because the design is manual, rebuilding the scorecard when the population changes is slow.

Machine learning models such as gradient boosting learn interactions and non-linear shapes directly from the data, without manual binning. Their weakness is the one regulators care about: they are harder to explain. We therefore keep a logistic regression as the base model and only prefer a more complex model if its gain justifies the loss of interpretability (sections 8 to 11).

Business decision supported by the model: who should be granted credit and on what terms, by estimating the probability that a customer will have a serious default in the next two years.

## 2. Data source

- Dataset: *Give Me Some Credit*, Kaggle featured competition sponsored by Credit Fusion. It ran from 19 September to 15 December 2011.
- Link: https://www.kaggle.com/competitions/GiveMeSomeCredit
- Files: `cs-training.csv` (150,000 labelled rows), `cs-test.csv` (without labels), `sampleEntry.csv` and `Data Dictionary.xls`. We only use `cs-training.csv`. The test file has no labels, so it cannot be used for evaluation and we make the train/test split ourselves.

### License and terms of use

The Kaggle data page gives the license as "Subject to Competition Rules". To download the files you have to join the competition and accept its rules, which forbid sharing the data privately outside the team. The rules grant no open license. We use the data for this course project only and do not redistribute it: `data/` is excluded from the repository in `.gitignore` and is empty in the ZIP. Anyone reproducing the project has to download the file from Kaggle.

### Data dictionary

Descriptions from `Data Dictionary.xls`. The last two columns come from our EDA (`notebooks/01_EDA.ipynb`).

| Variable | Type | Description | Missing | Problems found in the EDA |
|---|---|---|---|---|
| `SeriousDlqin2yrs` | binary (target) | Person experienced 90 days past due delinquency or worse in the next two years | 0% | 6.68% positives: imbalanced |
| `RevolvingUtilizationOfUnsecuredLines` | ratio | Total balance on credit cards and personal lines of credit (except real estate and instalment debt) divided by the sum of credit limits | 0% | 241 values above 10, up to 50,708 |
| `age` | integer, years | Age of the borrower | 0% | One age of 0 |
| `NumberOfTime30-59DaysPastDueNotWorse` | count | Times the borrower was 30-59 days past due, but no worse, in the last two years | 0% | Codes 96 and 98 in 269 rows |
| `DebtRatio` | ratio | Monthly debt payments, alimony and living costs divided by monthly gross income | 0% | Holds a debt amount when the income is missing or below 100 (32,008 rows) |
| `MonthlyIncome` | real, currency not stated | Monthly income | 19.82% | 1,634 incomes of 0 and 643 between 1 and 99; maximum 3,008,750 |
| `NumberOfOpenCreditLinesAndLoans` | count | Number of open loans (instalment, like car loan or mortgage) and lines of credit (credit cards) | 0% | Long right tail, up to 58 |
| `NumberOfTimes90DaysLate` | count | Times the borrower was 90 days or more past due | 0% | Codes 96 and 98 in 269 rows |
| `NumberRealEstateLoansOrLines` | count | Number of mortgage and real estate loans, including home equity lines of credit | 0% | Long right tail, up to 54 |
| `NumberOfTime60-89DaysPastDueNotWorse` | count | Times the borrower was 60-89 days past due, but no worse, in the last two years | 0% | Codes 96 and 98 in 269 rows |
| `NumberOfDependents` | count | Number of dependents in the family, excluding the borrower | 2.62% | Always missing together with the income |

The CSV also carries a first column with the row number, which we drop.

### Advantages

- The data is real, with real errors, missing values and extreme values, which gives the EDA content.
- The size is manageable.
- All variables are numeric, so any algorithm in the syllabus can be applied without friction.
- The business problem is clear and fits the profile of CUNEF.
- The class imbalance (6.68% positives) gives a solid basis for the choice of metrics.

### Disadvantages

- There are only 10 variables, which limits feature engineering (section 7).
- There are no categorical variables and no dates, so a temporal validation is not possible.
- The origin is opaque: the institution, country, currency and observation dates are unknown.
- The data is from around 2011, after the financial crisis, so customer behaviour and default rates may have changed.
- The dataset has been heavily worked on in Kaggle, so there is little novelty.
- The test file has no labels.
- Selection bias (next section).

### Selection bias

The file contains borrowers who were granted credit. The applicants the lender rejected are not in it, because their repayment was never observed. A model trained on accepted borrowers learns how accepted borrowers default, and research on credit scoring shows that applying it to all applicants can degrade its performance and bias its estimates [11][12]. Correcting this (reject inference) needs the rejected applications, which we do not have. Our metrics will therefore be valid for a population like the one in the file, and any use on a wider population of applicants would need new data. We state this as a limitation of the project.

## 3. Problem formulation

We treat credit scoring as a supervised learning problem. Each row of the dataset is a borrower, and the model has to estimate whether that borrower will have a serious delinquency in the next two years. The task is binary classification, and the output we need is a probability (the PD), since the business uses it to set terms and provisions.

### Target

`SeriousDlqin2yrs` takes the value 1 if the person experienced 90 days past due delinquency or worse within two years, and 0 otherwise. 10,026 of the 150,000 borrowers (6.68%) are positive, so the classes are strongly imbalanced.

### Final feature vector

The model uses 15 features: the 10 original variables and 5 indicators created in the EDA. Each indicator marks rows whose value we replace, because the replacement (a median) would otherwise hide that those rows behave differently. The indicators and the fixed-rule corrections are produced by `clean_data` in `src/cleaning.py`.

| Feature | Origin | Treatment after the split (fitted on train) |
|---|---|---|
| `RevolvingUtilizationOfUnsecuredLines` | original | median imputation of the 241 values above 10 |
| `age` | original | median imputation of the age of 0 |
| `NumberOfTime30-59DaysPastDueNotWorse` | original | median imputation of the 96/98 codes |
| `NumberOfTime60-89DaysPastDueNotWorse` | original | median imputation of the 96/98 codes |
| `NumberOfTimes90DaysLate` | original | median imputation of the 96/98 codes |
| `DebtRatio` | original | median imputation where it holds an amount, cap at the 99th percentile |
| `MonthlyIncome` | original | median imputation, cap at the 99th percentile, log(1 + x) |
| `NumberOfOpenCreditLinesAndLoans` | original | cap at the 99th percentile for linear models only |
| `NumberRealEstateLoansOrLines` | original | cap at the 99th percentile for linear models only |
| `NumberOfDependents` | original | median imputation |
| `income_missing` | indicator | income missing (29,731 rows) |
| `dependents_missing` | indicator | dependents missing (3,924 rows, all inside the missing incomes) |
| `late_code_flag` | indicator | codes 96/98 in the late-payment counters (269 rows) |
| `util_error_flag` | indicator | utilization above 10 (241 rows) |
| `low_income_flag` | indicator | declared income below 100, 0 included (2,277 rows) |

Section 7.2 tests removing `dependents_missing`, which adds little beyond `income_missing`. The score does not improve, so the 15 variables stay. Section 7.1 adds four engineered variables, so the final model uses 19.

### Approach, metrics and validation

The metrics are PR-AUC (main) and ROC-AUC, and models are compared with 5-fold cross-validation on an 80% training set. Sections 5 and 6 explain and justify both choices.

## 4. Exploratory data analysis

The full analysis is in `notebooks/01_EDA.ipynb`. Each section ends with its conclusions and the action we take. Every default rate used to take a decision is given with its 95% confidence interval (Wilson), and the claims about missing values are tested.

### Main findings

- Duplicates: 609 duplicated rows (0.41%). With no customer ID they look like different people with very simple profiles, so we keep them.
- Missing values: `MonthlyIncome` is missing in 19.82% of the rows and `NumberOfDependents` in 2.62%, always inside the missing-income rows. The default rate is 5.61% (95% interval 5.36% to 5.88%) when the income is missing and 6.95% (6.81% to 7.09%) when it is observed. The chi-square test rejects independence (p ≈ 2e-16), so the income is not missing completely at random. Both variables are imputed with the training median and marked with an indicator.
- Errors: one age of 0. Codes 96 and 98 in the three late-payment counters (269 rows, default rate 54.7%, interval 48.7% to 60.5%), replaced by missing values and marked with `late_code_flag`. `DebtRatio` holds a debt amount instead of a ratio when the income is missing or below 100 (32,008 rows), so it is set to missing there.
- Outliers: the IQR rule is not enough on its own: it flags every late payment and every family with three dependents. Utilization above 10 is treated as an error (241 rows) and marked with `util_error_flag`, because the median imputation would place those rows in a range with a 2.7% default rate while their own rate is 7.05%. Incomes below 100 default 3.69% (2.99% to 4.54%) against 7.01%, and are marked with `low_income_flag`. The extreme values of `DebtRatio` and `MonthlyIncome` are real; they will be capped at the 99th percentile after the split, and income will also get a logarithm. Counts and ages over 100 are kept.
- Distributions after cleaning: the late-payment counters drop from a maximum of 98 to 13, 11 and 17, utilization from 50,708 to 8.85, and the 99th percentile of `DebtRatio` from 4,979 to 2.02, with a single population left. Income keeps its skewness (114) until the cap and the logarithm.
- Relationship with the target: the late-payment counters, utilization and age are the strongest variables. One late payment of 90 days or more raises the default rate from 4.6% to 33.7%. Real estate loans have a U-shaped relationship with default, confirmed by non-overlapping intervals: 8.3% with none, 5.3% with one, 17.9% with six or more. Open credit lines have a decreasing relationship that flattens (25.6% with none, 5.6% at its minimum, below 7.5% afterwards). The first submission called it a U; the finer groups show it is not.
- Collinearity: the three late-payment counters have a correlation of 0.98 to 0.99 with the 96/98 codes and of 0.22 to 0.31 without them, so we keep the three. The highest correlation between other variables is 0.61 (`DebtRatio` and real estate loans).

### What is applied now and what after the split

Rules with a fixed threshold (an age below 18, the codes 96 and 98, utilization above 10, an income below 100) and the five indicators are applied in the EDA and saved in `src/cleaning.py`. Transformations that learn a value from the data (median imputation, capping at the 99th percentile, the logarithm of income after capping) are fitted on the training set only, inside the modelling pipeline (section 6), and then applied to the test set.

## 5. Approach and evaluation metrics

Notebook: `02_feature_engineering.ipynb`, section 1.

The bank uses the probability of default to rank applicants and to compute provisions, so we compare models by how well they rank borrowers. The decision threshold is set at the end.

Accuracy is not useful: predicting "no default" for everybody gives 93%. The main metric is PR-AUC (average precision), which only rewards finding the defaulters; a random model scores the default rate, 0.067. The course notes on logistic regression (notebook 2.2) recommend it over ROC-AUC for heavily imbalanced data, where ROC-AUC can look too optimistic. ROC-AUC is the secondary metric because it is the standard in credit scoring and the metric of the Kaggle competition.

The course uses F1 for imbalanced data, but F1 depends on a cutoff. At the default cutoff of 0.5 it would rank Naive Bayes first among the candidates, only because that model pushes its probabilities to 0 or 1 (`03_modeling.ipynb`, section 4). F1, precision, recall and calibration are therefore computed only for the final model, with a cutoff chosen on train.

We don't resample the minority class, because the model's outputs would stop being probabilities of default. Class weights are tried as a hyperparameter instead.

## 6. Dataset partition and evaluation protocol

Notebook: `02_feature_engineering.ipynb`, sections 2 to 4. Code: `src/modeling.py`.

20% of the data is held out as a test set and used once, in notebook 04. The other 80% is used for feature engineering, model comparison, hyperparameters and the threshold, always with the same stratified 5-fold cross-validation. With several models and many hyperparameters to compare, five estimates per model are more reliable than a single validation set. The split is stratified to keep the 6.7% default rate in both parts, and random because the data has no dates or customer IDs.

About 2% of the test rows have an identical copy in train. They are near-empty profiles that no model can tell apart, so they come from the data and are not a leak. We keep them and also report the final result without them.

The preprocessing decided in the EDA (caps at the 99th percentile, median imputation, log of income) is done by the class `Preprocessor`, placed in a `make_pipeline` with the model as in the course notebooks. It learns its values in `fit`, so inside cross-validation they come only from the training folds. We wrote the class because scikit-learn has no step that caps at a percentile learned from train.

`evaluate` returns PR-AUC and ROC-AUC on the validation folds and on the training folds, to spot overfitting. A model that always predicts the default rate scores 0.067 and 0.5, the floor every candidate has to beat.

## 7. Feature engineering

### 7.1 Transformations

Notebook: `02_feature_engineering.ipynb`, section 6. Code: `src/features.py`.

We tested 13 new variables built from the clean data: logarithms of the late-payment counters and of the utilization, thresholds of utilization (above 75% and above 100%), a weighted sum of late payments, indicators of any late payment, ratios of debt, income and age, and an interaction between utilization and late payments. They are fixed formulas that learn nothing from the data, so they are created inside the pipeline (`features_step` of `make_model`) and cannot leak information from the test set. They are in `src/features.py` so that notebooks 03 and 04 can reuse them.

Each variable is compared with the same model without it, fold by fold, on the training set. We use two reference models, because a variable can help one type of model and not the other: a logistic regression, which only learns linear effects, and gradient boosting, which finds non-linear effects and interactions by itself. A variable is kept if, for at least one of them, PR-AUC improves by at least 0.001 on average and in at least 4 of the 5 folds, and ROC-AUC does not fall by more than 0.003.

Four variables are kept:

| Variable | What it does | Model it helps |
|---|---|---|
| `log_late` | log of the three late-payment counters | Logistic regression (PR-AUC +0.002) |
| `log_util` | log of the utilization of revolving credit | Logistic regression (PR-AUC +0.005) |
| `util_bins` | utilization above 75% and above 100% | Logistic regression (PR-AUC +0.002) |
| `late_severity` | 1 × late 30-59 + 2 × late 60-89 + 3 × late 90 or more | Gradient boosting (PR-AUC +0.003) |

The other nine are dropped, because they repeat information that the models already have (indicators of any late payment, the log of the debt ratio), because the gain is below 0.001 or is not consistent across folds (debt payment, income per person, lines per year of age, age and dependents), or because they worsen the model (the interaction of utilization and late payments).

With the four variables together, the cross-validated PR-AUC rises from 0.378 to 0.387 in the logistic regression and from 0.397 to 0.400 in gradient boosting. ROC-AUC does not change and the gap between the training and the validation score does not grow. The gain is modest: the original variables already carry most of the information, so we expect the choice of the model and its hyperparameters to matter more. Whether the final model uses these variables is decided in section 7.2.

### 7.2 Feature selection

Notebook: `04_final_evaluation.ipynb`, section 1.

We tested three changes to the 19 features (the 15 of the EDA and the 4 of section 7.1) with the same folds, fold by fold. Removing `dependents_missing` does not change the logistic regression and lowers gradient boosting by 0.0006, so it stays. PCA before the logistic regression lowers its PR-AUC by 0.003 with 15 components and by 0.011 with 5, and its components would hide which variable drives each decision. Distances to eight k-means clusters do not help the logistic regression and lower gradient boosting by 0.003. t-SNE has no `transform` for new borrowers, so it can only be used to plot. The final model uses the 19 features.

## 8. Base model and candidate algorithms

Notebook: `03_modeling.ipynb`.

The base model is a logistic regression with standardised features and capped counts. It is the method behind the scorecards banks already use, so any other algorithm has to beat it to justify the loss of interpretability. The candidates are a decision tree, a random forest, gradient boosting (`GradientBoostingClassifier` and its faster version `HistGradientBoostingClassifier`) and Naive Bayes. We left kNN out of the comparison: it compares every borrower with 96,000 others, so its cross-validation takes minutes instead of seconds, and a separate test with k = 500 gave a PR-AUC of 0.386, the same as the logistic regression. All models use the same pipeline, with the four variables of section 7.1, and the same 5-fold cross-validation on train.

| Model | PR-AUC | ROC-AUC | PR-AUC on train folds | Fit time per fold (s) |
|---|---|---|---|---|
| No-skill | 0.067 | 0.500 | 0.067 | 0.1 |
| Logistic regression (base) | 0.387 | 0.856 | 0.388 | 1.9 |
| Decision tree (default) | 0.119 | 0.610 | 1.000 | 3.0 |
| Decision tree (min leaf 100) | 0.370 | 0.836 | 0.428 | 0.6 |
| Random forest (default) | 0.346 | 0.835 | 0.999 | 17 |
| Random forest (min leaf 20) | 0.396 | 0.862 | 0.504 | 9 |
| Gradient boosting | 0.397 | 0.864 | 0.432 | 17 |
| Hist gradient boosting | 0.401 | 0.864 | 0.458 | 1.0 |
| Naive Bayes | 0.342 | 0.850 | 0.342 | 0.2 |

With default parameters the decision tree and the random forest grow until each leaf holds one borrower and memorise the training data. A minimum leaf size fixes most of it, so we report both versions; the rest of the tuning is in section 9.

Gradient boosting comes first. `HistGradientBoostingClassifier` beats the logistic regression in all five folds, by 0.007 to 0.021 in PR-AUC, and the random forest in four of five. Its gain is in the riskiest borrowers, where a bank rejects applications. Naive Bayes gives a probability of practically 1 to more than 10,000 borrowers with repeated late payments, of whom only 38% default, because it treats the counters, their logarithms and `late_severity` as independent evidence of the same behaviour.

We choose `HistGradientBoostingClassifier` for tuning, with the random forest as the alternative. It has the best score and fits several times faster than the other two ensembles, so the hyperparameter search can be wider. Its gain over the logistic regression is modest (0.014 in PR-AUC), so the logistic regression stays as the interpretable reference. The single tree and Naive Bayes are discarded.

## 9. Hyperparameter selection

Notebook: `04_final_evaluation.ipynb`, section 2.

The searches of unit 5 run on train with the same 5 folds and PR-AUC as the score. The logistic regression gets a full grid over C and the class weights (8 combinations). Gradient boosting gets a random search of 40 combinations over the learning rate, the number of leaves, the minimum leaf size, the L2 penalty, the share of features per split and the class weights, because with six hyperparameters a random search covers the space better than a coarse grid of the same cost. The random forest, the slowest model, gets a small grid over the leaf size and the class weights.

| Model | Best combination | PR-AUC (CV) | PR-AUC on train folds |
|---|---|---|---|
| Logistic regression | C = 0.1, balanced class weights | 0.388 | 0.388 |
| Random forest | min leaf 50, no class weights | 0.397 | 0.443 |
| Gradient boosting | learning rate 0.024, 15 leaves, min leaf 20, no class weights | 0.401 | 0.433 |

Tuning changes each score by less than 0.002, so the default values were already close to the best for these data. In gradient boosting it reduces overfitting: the gap between training and validation folds falls from 0.06 to 0.03. Gradient boosting beats the other two models in all five folds and is the final model. Its score is the best of 40 tries on the same folds, so it is slightly optimistic; section 10 gives the test result.

## 10. Final training and evaluation

Notebook: `04_final_evaluation.ipynb`, sections 3 to 6.

The search refits the chosen gradient boosting on the whole training set (120,000 borrowers). The test set (30,000) is used once, after every decision was taken. The tuned logistic regression is scored next to it as the interpretable reference, and nothing is chosen from its test score.

| | PR-AUC | ROC-AUC |
|---|---|---|
| Gradient boosting, cross-validation on train | 0.401 | |
| Gradient boosting, test | 0.406 | 0.869 |
| Gradient boosting, test without the 520 rows copied in train | 0.405 | 0.868 |
| Logistic regression, test | 0.399 | 0.864 |

The test score matches the cross-validation estimate, so the search did not overfit the folds, and the rows with a copy in train do not inflate it. Public solutions of the Kaggle competition report a ROC-AUC of 0.866 and 0.867 on its private leaderboard [15][16]; that test set is different from ours, so the comparison is only a reference. The logistic regression stays 0.007 below in PR-AUC, half of the gap measured in cross-validation.

Decision threshold. The cutoff is the one with the highest F1 on the out-of-fold probabilities of train: 0.21. On test it flags 8.7% of the borrowers and catches 51% of the defaulters (recall), and 40% of the flagged borrowers default (precision), for an F1 of 0.45. Train gave almost the same values. This cutoff weighs a missed default and a rejected good customer equally; with the bank's loss per default and margin per loan it would be set from those costs.

Calibration. In ten bins of predicted probability the observed default rate matches the prediction, up to the riskiest tenth (about 37% predicted and observed). The log-loss, which the course uses to judge probabilities (notebook 2.6b), is 0.176, against 0.245 for always predicting the default rate. The probabilities can be used as the PD of the provisions.

Interpretability. With the methods of unit 6, the three late-payment counters and utilization carry most of the model: shuffling the 90-day counter lowers the test PR-AUC by 0.12. Age comes next; income, dependents and the EDA indicators add little. The partial dependence plots agree with the EDA: the probability rises from about 5% with no payment 90 days late to about 35% with two, grows with utilization, is highest under 30, and real estate loans keep a mild U. SHAP explains single decisions: a flagged test borrower gets a probability of 0.76, against a mean of 0.07, mostly because of three payments 90 days late and a utilization above 100%.

## 11. Conclusions

A gradient boosting model estimates the probability of serious delinquency in the next two years with a PR-AUC of 0.406 on unseen borrowers, six times the 0.067 of a model without information, and a ROC-AUC of 0.869. Its probabilities are calibrated, so the bank can use them for IFRS 9 provisions. With a cutoff of 0.21 it flags 9% of the applicants and catches half of the defaults.

Most of the signal comes from past behaviour: the three late-payment counters and the utilization of revolving credit. Age adds some; income, dependents and the EDA indicators add little. From the logistic regression with the 15 variables (0.378 in cross-validation) to the tuned gradient boosting (0.401), the four new features, the algorithm and the tuning add about 0.02 of PR-AUC. With ten variables and no payment history beyond the counters, the data sets the ceiling.

The gain of gradient boosting over the logistic regression is small (0.007 on test). The bank has two defensible options: the logistic regression, the method behind the scorecards that regulators already know, or gradient boosting with a SHAP explanation of every rejection, which gives the principal reasons that ECOA requires (section 1). We recommend gradient boosting for its better ranking of the riskiest borrowers, on condition that the bank documents and validates those explanations, as the AI Act requires for a high-risk system.

The limitations of section 2 remain. The model learns from accepted borrowers only, so it is valid for a population like that one. There are no dates, so its stability over time could not be tested. The data is from around 2011 and its origin is unknown. Before using it, the bank would have to validate it on its own recent applications and set the cutoff from its real costs.

## 12. Notebooks and code

Notebooks are numbered in the order they have to be run.

| File | Content |
|---|---|
| `notebooks/01_EDA.ipynb` | Exploratory data analysis: inspection, distributions, missing values, errors, outliers, distributions after cleaning, relationship with the target, final feature vector |
| `notebooks/02_feature_engineering.ipynb` | Approach and metrics, partition, preprocessing pipeline, evaluation protocol, transformations |
| `notebooks/03_modeling.ipynb` | Base model, candidate algorithms, comparison with cross-validation on train, PR and ROC curves, F1 at the default and at the best cutoff |
| `notebooks/04_final_evaluation.ipynb` | Feature selection, hyperparameter search, final training, single evaluation on test, decision threshold, calibration, permutation importance, partial dependence and SHAP |
| `src/cleaning.py` | `clean_data` and `load_clean_data`: the fixed-rule cleaning and the five indicators decided in `01_EDA` |
| `src/modeling.py` | `split_data`, `Preprocessor`, `make_model`, `evaluate`, `oof_proba`, `threshold_metrics`, `best_f1_threshold`: the partition, preprocessing, evaluation and decision cutoff shared by notebooks 02 to 04 |
| `src/features.py` | `make_features_step` and the 13 candidate variables of section 6 of notebook 02, with the 4 kept in `KEPT` |

Every notebook from 02 on starts with:

```python
import sys
sys.path.append("..")
from src.cleaning import load_clean_data
from src.modeling import split_data, make_model, evaluate

df = load_clean_data()
X_train, X_test, y_train, y_test = split_data(df)
```

## 13. Repository structure and reproduction

```
├── README.md
├── requirements.txt
├── .gitignore
├── data/            # empty in the repo: place cs-training.csv here
├── notebooks/
│   ├── 01_EDA.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_modeling.ipynb
│   └── 04_final_evaluation.ipynb
└── src/
    ├── __init__.py
    ├── cleaning.py
    ├── features.py
    └── modeling.py
```

To reproduce the analysis:

1. Download `cs-training.csv` from the Kaggle competition (you need to accept its rules) and save it in `data/`. The contents of that folder are excluded in `.gitignore`.
2. Create an environment with Python 3.11 or later and install the pinned versions: `pip install -r requirements.txt`. The notebooks were run end to end with Python 3.11.
3. Run the notebooks in order from the `notebooks/` folder (Restart & Run All). Notebook 04 runs the hyperparameter searches and takes about 20 minutes on a laptop.

## Sources

1. EBA, Q4 2025 Risk Dashboard, press release: https://eba.europa.eu/publications-and-media/press-releases/european-banking-sector-enters-period-geopolitical-uncertainty-position-strength
2. EBA, Q3 2025 Risk Dashboard, press release: https://www.eba.europa.eu/node/19124
3. Banco de España NPL statistics for May 2026, reported by Europa Press: https://www.diariodeleon.es/economia/260725/2092208/morosidad-banca-cae-minimos-bajon-impagados_amp.html
4. Board of Governors of the Federal Reserve System, Charge-Off Rate on Credit Card Loans, All Commercial Banks (CORCCACBS), via FRED: https://fred.stlouisfed.org/series/CORCCACBS
5. EBA, Q2 2025 Risk Dashboard: https://www.eba.europa.eu/node/18844
6. CFPB, Consumer Financial Protection Circular 2022-03: https://www.consumerfinance.gov/compliance/circulars/circular-2022-03-adverse-action-notification-requirements-in-connection-with-credit-decisions-based-on-complex-algorithms/
7. EU AI Act, Annex III: https://artificialintelligenceact.eu/annex/3/
8. EBA, AI Act implications for the EU banking sector (2025): https://www.eba.europa.eu/sites/default/files/2025-11/d8b999ce-a1d9-4964-9606-971bbc2aaf89/AI%20Act%20implications%20for%20the%20EU%20banking%20sector.pdf
9. Weight of Evidence in scorecard modelling: https://scorecardmodel.readthedocs.io/en/latest/woe_in_depth/
10. Raymaekers et al., Weight-of-evidence through shrinkage and spline binning for interpretable nonlinear classification: https://arxiv.org/abs/2101.01494
11. Banasik and Crook, Reject inference, augmentation and sample selection, European Journal of Operational Research 183 (2007): https://www.pure.ed.ac.uk/ws/files/11893363/BANASIK_J_Reject_Inference_Augmentation_and_Sample_Selection.pdf
12. Kozodoi et al., Shallow self-learning for reject inference in credit scoring (2019): https://arxiv.org/abs/1909.06108
13. Kaggle, Give Me Some Credit, data and rules: https://www.kaggle.com/competitions/GiveMeSomeCredit
14. CFPB, Withdrawn guidance (Circular 2022-03 withdrawn on 12 May 2025): https://www.consumerfinance.gov/compliance/guidance/withdrawn-guidance/
15. adelra, Codes for Kaggle competition "Give me some credit" (private leaderboard AUC 0.866): https://github.com/adelra/kaggle_credit
16. keithqu, Credit Risk Predictions (private leaderboard AUC 0.866752): https://nbviewer.jupyter.org/format/script/github/keithqu/dsp/blob/master/credit%20risk/Credit%20Risk%20Predictions.ipynb
