# Credit default prediction (Give Me Some Credit)

Machine Learning [P375] project, CUNEF Universidad.

Repository: https://github.com/CarlosCUNEF/machine_learning_assignment

## Authors

| Full name | CUNEF email |
|---|---|
| Alejandro Alcázar | alejandro.alcazar@cunef.edu |
| Gregorio Atares | gregoriopedro.atares@cunef.edu |
| Carlos Rodrigo | carlos.rodrigo@cunef.edu |

## Summary

We estimate the probability that a borrower has a serious delinquency in the next two years, with the 150,000 labelled borrowers of the Kaggle competition *Give Me Some Credit*. The final model is a gradient boosting classifier (`HistGradientBoostingClassifier`) with 19 features. On a test set of 30,000 borrowers, used once at the end, it reaches a PR-AUC of 0.406 and a ROC-AUC of 0.869. A model without information scores 0.067 and 0.5. Its probabilities are calibrated, and SHAP gives the reasons behind each decision. It beats the logistic regression by only 0.007 of PR-AUC, which leaves the bank two defensible options (section 10).

## 1. Business problem

### Why it matters

Lending is the core business of a bank and its main risk. A loan that is not repaid is a direct loss, and before that the bank has to set aside provisions for it. A permissive policy raises defaults. A strict one turns away customers who would have paid.

The size of the problem:

- EU/EEA banks held about EUR 370 billion of non-performing loans (NPLs) at the end of 2025, 1.8% of their loans [1]. Consumer credit and SME loans have the highest NPL ratios [2].
- In Spain the NPL ratio of credit institutions was 2.59% in May 2026, and 5.28% in consumer-finance companies [3]. Unsecured consumer lending, the kind of credit in this dataset, defaults about twice as often as the average loan.
- In the United States, where the data most likely comes from (the variables use US terms such as home equity lines), the annualised charge-off rate on credit card loans at commercial banks was 4.11% in Q4 2025 [4].
- Under IFRS 9 a bank provisions the expected loss of the next 12 months for a performing loan, and the lifetime expected loss once its credit risk has increased significantly (stage 2). The expected loss is PD × LGD × EAD, and our model estimates the PD. In Q2 2025 EU/EEA banks reported a cost of risk of 48 basis points and 9.4% of their loans in stage 2 [5].

A good scoring system also has a social side: it can lend to people with a short credit history and a good repayment profile, whom rigid criteria would exclude.

The model supports one business decision: whom to grant credit and on what terms.

### What a credit model must satisfy

A credit score cannot be a black box. Regulators require lenders to explain their decisions:

- United States: the Equal Credit Opportunity Act and Regulation B require the lender to give a rejected applicant the specific, principal reasons for the decision. In Circular 2022-03 the CFPB applied this to complex algorithms: a lender may not use a model that cannot give accurate reasons [6]. The CFPB withdrew the circular in May 2025 with other guidance [14], but the obligation in the law and in Regulation B did not change.
- European Union: the AI Act classifies AI systems that assess the creditworthiness of natural persons or set their credit score as high-risk (Annex III, point 5(b)) [7]. These systems carry requirements on data quality, documentation, transparency and human oversight, which the EBA has mapped against the existing banking rules [8]. In the SCHUFA judgment (case C-634/21, 7 December 2023) the Court of Justice of the EU held that a credit score that plays a decisive role in a credit decision is an automated individual decision under article 22 of the GDPR.

Our model therefore has to explain the result of each applicant, by itself or through a method that produces the explanation.

### Shortcomings of current solutions

Fixed rules, such as "reject if debt is more than X times income", are easy to explain. They look at each variable separately, their thresholds are set by hand, and they age badly when the population changes.

Traditional scorecards are the industry standard. They split each variable into bins, replace each bin by its weight of evidence (WoE) and fit a logistic regression on those values. The bins already handle non-linear shapes, missing values (a bin of their own) and extreme values (the last bin) [9]. Their limits are others:

- Each variable adds to the log-odds on its own. Interactions, such as high utilization being riskier when income is low, have to be found and built by hand.
- Risk is constant inside a bin. The score jumps at the bin edges, and the variation within a bin is lost.
- An analyst designs the bins, usually with ad hoc or expert-driven procedures [10], and often forces them to be monotonic so that they are easy to explain. A monotonic binning would hide the U-shaped relationship between real estate loans and default that we find in the EDA (notebook 01, section 6.1).
- Rebuilding a manual design when the population changes is slow.

Gradient boosting and similar models learn interactions and non-linear shapes from the data, without manual bins. Their weakness is the one regulators care about: they are harder to explain. We therefore use a logistic regression as the base model, and prefer a more complex model only if its gain justifies the loss of interpretability (sections 7 to 10).

## 2. Data

The dataset is *Give Me Some Credit*, a Kaggle featured competition sponsored by Credit Fusion that ran from 19 September to 15 December 2011: https://www.kaggle.com/competitions/GiveMeSomeCredit. It has four files: `cs-training.csv` (150,000 labelled rows), `cs-test.csv` (no labels), `sampleEntry.csv` and `Data Dictionary.xls`. We use only `cs-training.csv`. The test file has no labels, so we make our own train/test split.

### License and terms of use

The Kaggle page gives the license as "Subject to Competition Rules". To download the files you have to join the competition and accept its rules, which forbid sharing the data outside the team and grant no open license. We use the data only for this course project and do not redistribute it: `.gitignore` excludes the contents of `data/`, and the folder is empty in the ZIP. Anyone reproducing the project has to download the file from Kaggle.

### Data dictionary

The descriptions come from `Data Dictionary.xls`, and the last two columns from our EDA (`notebooks/01_EDA.ipynb`).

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

The CSV also has a first column with the row number, which we drop.

### Advantages

- The data is real, with real errors, missing values and extreme values, which gives the EDA substance.
- The size is manageable.
- All variables are numeric, and every algorithm of the course applies directly.
- The business problem is clear and fits the profile of CUNEF.
- The class imbalance (6.68% positives) makes the choice of metric a real decision.

### Disadvantages

- There are only 10 variables, which limits feature engineering (section 6).
- There are no categorical variables and no dates. Without dates, a temporal validation is not possible.
- The origin is opaque: the institution, country, currency and observation dates are unknown.
- The data is from around 2011, after the financial crisis. Behaviour and default rates may have changed since.
- The dataset has been heavily worked on in Kaggle, which leaves little novelty.
- The test file has no labels.
- Selection bias, explained next.

### Selection bias

The file contains only borrowers who were granted credit. Rejected applicants are missing, because their repayment was never observed. A model trained on accepted borrowers learns how they default. Research on credit scoring shows that applying it to all applicants can degrade its performance and bias its estimates [11][12]. Correcting this (reject inference) needs the rejected applications, which we do not have. Our results are therefore valid for a population like the one in the file, and using the model on a wider population would need new data.

## 3. Problem formulation and approach

We treat credit scoring as supervised binary classification. Each row is a borrower, and the model estimates whether that borrower will have a serious delinquency in the next two years. The output we need is a probability, the PD, because the bank uses it to set terms and provisions.

### Target

`SeriousDlqin2yrs` is 1 if the borrower was 90 days or more past due within two years, and 0 otherwise. 10,026 of the 150,000 borrowers (6.68%) are positive: the classes are strongly imbalanced.

### Evaluation metrics

Notebook: `02_feature_engineering.ipynb`, section 1.

Accuracy is useless here: predicting "no default" for everybody gives 93%. The main metric is PR-AUC (average precision). It measures how many of the borrowers that the model ranks as risky actually default, and a random model scores the default rate, 0.067.

ROC-AUC is the secondary metric. With so few defaulters it looks too optimistic. Its false positive rate is divided by a very large number of good customers, and thousands of them flagged by mistake barely move it. We keep it because it is the standard in credit scoring and the metric of the Kaggle competition.

F1 needs a cutoff, and a cutoff mixes two questions: how well the model ranks borrowers and where the line is drawn. At the default cutoff of 0.5, F1 would put Naive Bayes first among the candidates, only because that model pushes its probabilities to 0 or 1 (`03_modeling.ipynb`, section 4). We compare models with PR-AUC, and compute F1, precision and recall only for the final model, with a cutoff chosen on train.

We do not resample the minority class, because the outputs would stop being probabilities of default. Class weights are tried as a hyperparameter instead.

## 4. Exploratory data analysis

Notebook: `01_EDA.ipynb`. Each section of the notebook ends with its conclusions and the action we take. Every default rate behind a decision comes with its 95% confidence interval (Wilson), and the claims about missing values are tested.

### Main findings

- Duplicates: 609 duplicated rows (0.41%). We keep them: with no customer ID they look like different people with very simple profiles.
- Missing values: `MonthlyIncome` is missing in 19.82% of the rows and `NumberOfDependents` in 2.62%, always inside the missing incomes. Borrowers without income default 5.61% (95% interval 5.36% to 5.88%), against 6.95% (6.81% to 7.09%) with income. The chi-square test rejects independence (p ≈ 2e-16): income is not missing completely at random. Both variables are imputed with the training median and marked with an indicator.
- Errors: there is one age of 0. The codes 96 and 98 in the three late-payment counters (269 rows, default rate 54.7%, interval 48.7% to 60.5%) are replaced by missing values and marked with `late_code_flag`. `DebtRatio` holds a debt amount instead of a ratio when the income is missing or below 100 (32,008 rows), so it is set to missing there.
- Outliers: the IQR rule flags every late payment and every family with three dependents, and we do not use it alone. Utilization above 10 is treated as an error (241 rows) and marked with `util_error_flag`. With a median imputation, those rows would fall where the default rate is 2.7%, while theirs is 7.05%. Incomes below 100 default 3.69% (2.99% to 4.54%) against 7.01%, and are marked with `low_income_flag`. The extreme values of `DebtRatio` and `MonthlyIncome` are real: they are capped at the 99th percentile after the split, and income also gets a logarithm. Counts and ages over 100 are kept.
- After cleaning: the maximum of the late-payment counters drops from 98 to 13, 11 and 17, the maximum utilization from 50,708 to 8.85, and the 99th percentile of `DebtRatio` from 4,979 to 2.02, which leaves a single population. Income keeps its skewness (114) until the cap and the logarithm.
- Relationship with the target: the late-payment counters, utilization and age are the strongest variables. One late payment of 90 days or more raises the default rate from 4.6% to 33.7%. Real estate loans have a U-shaped relationship with default, with intervals that do not overlap: 8.3% with none, 5.3% with one and 17.9% with six or more. Open credit lines have a decreasing relationship that flattens: 25.6% with none, 5.6% at the minimum and below 7.5% after it. The initial submission called it a U, and finer groups show it is not.
- Collinearity: the three late-payment counters correlate at 0.98 to 0.99 because of the codes 96 and 98, and at 0.22 to 0.31 without them, so the three stay. The highest correlation between other variables is 0.61 (`DebtRatio` and real estate loans).

### Before and after the split

Rules with a fixed threshold (an age below 18, the codes 96 and 98, utilization above 10, an income below 100) and the five indicators are applied in the EDA and saved in `src/cleaning.py`. Transformations that learn a value from the data (median imputation, capping at the 99th percentile, the logarithm of income after capping) are fitted on the training set only, inside the modelling pipeline (section 5).

### Feature vector after the EDA

The EDA leaves 15 features: the 10 original variables and 5 indicators. Each indicator marks rows whose value is replaced, because the replacement (a median) would otherwise hide that those rows behave differently. `clean_data` in `src/cleaning.py` produces the indicators and the fixed-rule corrections.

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

Section 6.1 adds four engineered variables, and section 6.2 tests removing `dependents_missing`, which adds little beyond `income_missing`. The final model uses 19 features.

## 5. Dataset partition and evaluation protocol

Notebook: `02_feature_engineering.ipynb`, sections 2 to 4. Code: `src/modeling.py`.

20% of the data is held out as a test set and used once, in notebook 04. The other 80% serves for feature engineering, model comparison, hyperparameters and the decision cutoff, always with the same stratified 5-fold cross-validation. With many models and hyperparameters to compare, five estimates per model are more reliable than a single validation set. The split is stratified to keep the 6.7% default rate in both parts. It is random because the data has no dates or customer IDs.

520 test rows (1.7%) have an identical copy in train. They are near-empty profiles that no model can tell apart. They come from the data and are not a leak. We keep them and also report the final result without them.

The class `Preprocessor` applies the preprocessing decided in the EDA: caps at the 99th percentile, median imputation and the logarithm of income. It goes into a `make_pipeline` with the model and learns its values in `fit`. Inside cross-validation, those values come only from the training folds. We wrote the class because scikit-learn has no step that caps at a percentile learned from train.

`evaluate` returns PR-AUC and ROC-AUC on the validation folds and on the training folds, and the gap between them shows overfitting. A model that always predicts the default rate scores 0.067 and 0.5, the floor that every candidate has to beat.

## 6. Feature engineering

### 6.1 Transformations

Notebook: `02_feature_engineering.ipynb`, section 6. Code: `src/features.py`.

We tested 13 new variables built from the clean data: logarithms of the late-payment counters and of utilization, utilization thresholds (above 75% and above 100%), a weighted sum of late payments, indicators of any late payment, ratios of debt, income and age, and an interaction between utilization and late payments. They are fixed formulas that learn nothing from the data. They are created inside the pipeline (`features_step` of `make_model`) and cannot leak information from the test set. `src/features.py` holds them for notebooks 03 and 04.

Each variable is compared fold by fold, on train, with the same model without it. There are two reference models, because a variable can help one type of model and not the other: a logistic regression, which only learns linear effects, and gradient boosting, which finds non-linear effects and interactions by itself. A variable is kept if, for at least one of them, PR-AUC improves by 0.001 or more on average and in at least 4 of the 5 folds, and ROC-AUC does not fall by more than 0.003.

Four variables are kept:

| Variable | What it does | Model it helps |
|---|---|---|
| `log_late` | log of the three late-payment counters | Logistic regression (PR-AUC +0.002) |
| `log_util` | log of the utilization of revolving credit | Logistic regression (PR-AUC +0.005) |
| `util_bins` | utilization above 75% and above 100% | Logistic regression (PR-AUC +0.002) |
| `late_severity` | 1 × late 30-59 + 2 × late 60-89 + 3 × late 90 or more | Gradient boosting (PR-AUC +0.003) |

The other nine are dropped. Some repeat information that the models already have (indicators of any late payment, the log of the debt ratio). Others gain less than 0.001, or not in enough folds (debt payment, income per person, lines per year of age, age and dependents). The interaction of utilization and late payments makes the models worse.

With the four variables together, the cross-validated PR-AUC rises from 0.378 to 0.387 in the logistic regression and from 0.397 to 0.400 in gradient boosting. ROC-AUC does not change, and the gap between training and validation does not grow. The original variables already carry most of the information.

### 6.2 Feature selection

Notebook: `04_final_evaluation.ipynb`, section 1.

We tested three changes to the 19 features, with the same folds and fold by fold. Removing `dependents_missing` leaves the logistic regression unchanged and lowers gradient boosting by 0.0006, so the variable stays. PCA before the logistic regression lowers its PR-AUC by 0.003 with 15 components and by 0.011 with 5. Its components would also hide which variable drives each decision. Distances to eight k-means clusters do not help the logistic regression and lower gradient boosting by 0.003. t-SNE has no `transform` for new borrowers and can only be used for plots. The final model keeps the 19 features.

## 7. Base model and candidate algorithms

Notebook: `03_modeling.ipynb`.

The base model is a logistic regression with standardised features and capped counts. Bank scorecards rest on the same method. Any other algorithm has to beat it to justify losing interpretability. The candidates are a decision tree, a random forest, gradient boosting (`GradientBoostingClassifier` and its faster version `HistGradientBoostingClassifier`) and Naive Bayes. All of them use the same pipeline, the four variables of section 6.1 and the same 5-fold cross-validation on train.

We left kNN out of the comparison. It compares every borrower with 96,000 others, and its cross-validation takes minutes instead of seconds. A separate test with k = 500 gave a PR-AUC of 0.386, the same as the logistic regression.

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

With default parameters, the decision tree and the random forest grow until each leaf holds one borrower and memorise the training data. A minimum leaf size fixes most of it. The table shows both versions.

Gradient boosting comes first. `HistGradientBoostingClassifier` beats the logistic regression in all five folds, by 0.007 to 0.021 of PR-AUC, and the random forest in four of five. Its gain is in the riskiest borrowers, where a bank rejects applications. Naive Bayes gives a probability of practically 1 to more than 10,000 borrowers with repeated late payments, of whom only 38% default. It treats the counters, their logarithms and `late_severity` as independent evidence of the same behaviour.

`HistGradientBoostingClassifier` goes on to tuning, with the random forest as the alternative. It has the best score and fits several times faster than the other two ensembles, which allows a wider search. Its gain over the logistic regression is modest (0.014 of PR-AUC), so the logistic regression stays as the interpretable reference. The single tree and Naive Bayes are dropped.

## 8. Hyperparameter selection

Notebook: `04_final_evaluation.ipynb`, section 2.

The searches run on train, with the same 5 folds and PR-AUC as the score. The logistic regression gets a full grid over C and the class weights (8 combinations). Gradient boosting has six hyperparameters to tune: the learning rate, the number of leaves, the minimum leaf size, the L2 penalty, the share of features per split and the class weights. A random search of 40 combinations covers that space better than a coarse grid of the same cost. The random forest is the slowest of the three, so it gets a small grid over the leaf size and the class weights.

| Model | Best combination | PR-AUC (CV) | PR-AUC on train folds |
|---|---|---|---|
| Logistic regression | C = 0.1, balanced class weights | 0.388 | 0.388 |
| Random forest | min leaf 50, no class weights | 0.397 | 0.443 |
| Gradient boosting | learning rate 0.024, 15 leaves, min leaf 20, no class weights | 0.401 | 0.433 |

Tuning changes each score by less than 0.002: the default values were already close to the best for these data. In gradient boosting it reduces overfitting: the gap between training and validation falls from 0.06 to 0.03. Gradient boosting beats the other two models in all five folds and is the final model. Its score is the best of 40 tries on the same folds, which makes it slightly optimistic. Section 9 gives the unbiased estimate.

## 9. Final training and evaluation

Notebook: `04_final_evaluation.ipynb`, sections 3 to 6.

### 9.1 Results on the test set

The search refits the chosen model on the whole training set (120,000 borrowers). The test set (30,000) is used once, after every decision was taken. The tuned logistic regression is scored next to it as the interpretable reference, and nothing is chosen from its test score.

| | PR-AUC | ROC-AUC |
|---|---|---|
| Gradient boosting, cross-validation on train | 0.401 | |
| Gradient boosting, test | 0.406 | 0.869 |
| Gradient boosting, test without the 520 rows copied in train | 0.405 | 0.868 |
| Logistic regression, test | 0.399 | 0.864 |

The test score matches the cross-validation estimate, and the search did not overfit the folds. The rows with a copy in train do not inflate the result. The logistic regression stays 0.007 below in PR-AUC, half of the gap in cross-validation. Public solutions of the Kaggle competition report a ROC-AUC of 0.866 and 0.867 on its private leaderboard [15][16]. That test set is not ours, and the comparison is only a reference.

### 9.2 Decision threshold

The cutoff is the one with the highest F1 on the out-of-fold probabilities of train: 0.21. On test it flags 8.7% of the borrowers and catches 51% of the defaulters (recall). 40% of the flagged borrowers default (precision), for an F1 of 0.45. Train gave almost the same values. This cutoff weighs a missed default and a rejected good customer equally. A bank would set it from its own loss per default and margin per loan.

### 9.3 Calibration

In ten bins of predicted probability, the observed default rate matches the prediction up to the riskiest tenth, where both are about 37%. The log-loss is 0.176, against 0.245 for always predicting the default rate. The probabilities can be used as the PD for provisions.

### 9.4 Interpretability

Permutation importance shows that the three late-payment counters and utilization carry most of the model: shuffling the 90-day counter alone lowers the test PR-AUC by 0.12. Age comes next. Income, dependents and the EDA indicators add little.

The partial dependence plots agree with the EDA. The probability rises from about 5% with no payment 90 days late to about 35% with two. It grows with utilization and is highest for borrowers under 30. Real estate loans keep a mild U.

SHAP explains single decisions. One flagged test borrower gets a probability of 0.76, against a mean of 0.07, mostly because of three payments 90 days late and a utilization above 100%. These are the principal reasons that a bank has to give a rejected applicant (section 1).

## 10. Conclusions and limitations

The model estimates the probability of serious delinquency with a PR-AUC of 0.406 on unseen borrowers, six times the score of a model without information. Its probabilities are calibrated, so the bank can use them for IFRS 9 provisions. With the chosen cutoff it flags 9% of the applicants and catches half of the defaults.

Most of the signal comes from past behaviour: late payments and the use of revolving credit. Age adds some, and income, dependents and the EDA indicators add little. From the logistic regression with the 15 features of the EDA (0.378) to the tuned gradient boosting (0.401), feature engineering, the algorithm and the tuning add about 0.02 of PR-AUC. The ceiling comes from the data: ten variables, with no payment history beyond three counters.

Gradient boosting beats the logistic regression by little, and the bank has two defensible options. The logistic regression is the method behind the scorecards that regulators already know. Gradient boosting ranks the riskiest borrowers better, and SHAP gives the principal reasons for each rejection that ECOA requires. We recommend gradient boosting, provided that the bank documents and validates those explanations, as the AI Act requires for a high-risk system.

The model learns from accepted borrowers only, so it is valid for a population like that one. The data has no dates, and its stability over time could not be tested. It comes from around 2011, and its origin is unknown. Before using the model, a bank would have to validate it on its own recent applications and set the cutoff from its real costs.

## 11. Notebooks, code and reproduction

The notebooks are numbered in the order they run.

| File | Content |
|---|---|
| `notebooks/01_EDA.ipynb` | Exploratory data analysis: inspection, distributions, missing values, errors, outliers, distributions after cleaning, relationship with the target, feature vector |
| `notebooks/02_feature_engineering.ipynb` | Metrics, partition, preprocessing pipeline, evaluation protocol, transformations |
| `notebooks/03_modeling.ipynb` | Base model, candidate algorithms, comparison with cross-validation on train, PR and ROC curves, F1 at the default and at the best cutoff |
| `notebooks/04_final_evaluation.ipynb` | Feature selection, hyperparameter search, final training, single evaluation on test, decision threshold, calibration, permutation importance, partial dependence and SHAP |
| `src/cleaning.py` | `clean_data` and `load_clean_data`: the fixed-rule cleaning and the five indicators decided in the EDA |
| `src/modeling.py` | `split_data`, `Preprocessor`, `make_model`, `evaluate`, `oof_proba`, `threshold_metrics`, `best_f1_threshold`: the partition, preprocessing, evaluation and decision cutoff shared by notebooks 02 to 04 |
| `src/features.py` | `make_features_step` and the 13 candidate variables of section 6.1, with the 4 kept in `KEPT` |

Every notebook from 02 on starts with:

```python
import sys
sys.path.append("..")
from src.cleaning import load_clean_data
from src.modeling import split_data, make_model, evaluate

df = load_clean_data()
X_train, X_test, y_train, y_test = split_data(df)
```

Repository structure:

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

1. Download `cs-training.csv` from the Kaggle competition (you need to accept its rules) and save it in `data/`. `.gitignore` excludes the contents of that folder.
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
