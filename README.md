# Credit default prediction (Give Me Some Credit)

Continuous assessment project for Machine Learning [P375], CUNEF Universidad. Initial submission (corrected): business problem, data source, scientific formulation and exploratory data analysis (EDA).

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

Machine learning models such as gradient boosting learn interactions and non-linear shapes directly from the data, without manual binning. Their weakness is the one regulators care about: they are harder to explain. For that reason the final submission will keep a logistic regression as the base model and will only prefer a more complex model if its gain justifies the loss of interpretability.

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

- There are only 10 variables, which limits feature engineering in the final submission.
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

The feature selection of the final submission may drop some of them. In particular `dependents_missing` adds little beyond `income_missing`.

### Metrics

Accuracy is a poor metric here. A model that predicts "no default" for every borrower would be right 93.3% of the time and would detect no defaulter. We will compare models with PR-AUC (average precision), which focuses on the minority class, and ROC-AUC, which is the usual ranking metric in credit scoring and the one used in the Kaggle competition. We will also report recall at a fixed precision, because missing a defaulter costs the bank more than reviewing a good borrower by hand. The final submission will justify the choice of the main metric in detail.

### Validation strategy

- Stratified train/test split, 80/20, with a fixed seed. Stratification keeps the 6.68% default rate in both parts. The test set is used once, for the final evaluation.
- Model comparison and hyperparameter search with stratified 5-fold cross-validation on the training set only.
- Every step that learns a value from the data (median imputation, caps, logarithm, scaling) goes inside a scikit-learn `Pipeline`. It is refitted on the training folds of each split, so it never sees the validation fold or the test set.
- The fixed-rule cleaning of `src/cleaning.py` learns nothing from the data, so it is applied to the whole file before the split.
- The 609 duplicated rows (0.41%) are kept. A copy can fall in train and another in test; with 0.41% of the rows the effect on the metrics is negligible.
- The data has no dates, so a temporal split is not possible. The test set measures performance on borrowers of the same period, not on future ones.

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

Rules with a fixed threshold (an age below 18, the codes 96 and 98, utilization above 10, an income below 100) and the five indicators are applied in the EDA and saved in `src/cleaning.py`. Transformations that learn a value from the data (median imputation, capping at the 99th percentile, the logarithm of income after capping) will be fitted on the training set only in the final submission and then applied to the test set.

## 5. Notebooks and code

Notebooks are numbered in the order they have to be run.

| File | Content |
|---|---|
| `notebooks/01_EDA.ipynb` | Exploratory data analysis: inspection, distributions, missing values, errors, outliers, distributions after cleaning, relationship with the target, final feature vector |
| `src/cleaning.py` | `clean_data` and `load_clean_data`: the fixed-rule cleaning and the five indicators decided in `01_EDA`, reused by the later notebooks |

The final submission will add one notebook per stage with the same naming format (for example `02_feature_engineering.ipynb` and `03_modeling.ipynb`). Each of them starts with:

```python
import sys
sys.path.append("..")
from src.cleaning import load_clean_data

df = load_clean_data()
```

## 6. Repository structure and reproduction

```
├── README.md
├── requirements.txt
├── .gitignore
├── data/            # empty in the repo: place cs-training.csv here
├── notebooks/
│   └── 01_EDA.ipynb
└── src/
    ├── __init__.py
    └── cleaning.py
```

To reproduce the analysis:

1. Download `cs-training.csv` from the Kaggle competition (you need to accept its rules) and save it in `data/`. The contents of that folder are excluded in `.gitignore`.
2. Create an environment with Python 3.11 or later and install the pinned versions: `pip install -r requirements.txt`. The notebook was run end to end with Python 3.13 and these versions.
3. Run `notebooks/01_EDA.ipynb` from its own folder (Restart & Run All).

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
