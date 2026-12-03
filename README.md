Tata Play Subscriber Retention & Support Copilot
Project Overview
This project focuses on building a subscriber retention and support copilot for Tata Play using synthetic subscriber, recharge, plan, and support data.
Part 1: Data Foundation, Audit, Clean, Store, Query
Objectives
Generate synthetic Tata Play subscriber data.
Audit and clean raw data using Python and Pandas.
Store cleaned data in CSV files.
Create a SQLite database.
Execute SQL queries to analyze subscriber and recharge information.
Technologies Used
Python
Pandas
NumPy
SQLite
SQL
Scikit-learn
Data Storage
Cleaned subscriber data
Cleaned recharge data
Plan data
SQLite database
## SQL Query Results
- Total Subscribers: 2,400
- Total Recharges: 12,985
- Total Plans: 6
### Q1 – Revenue by Plan

| Plan Name | Total Revenue (INR) | Average Recharge (INR) | Subscribers |
|---|---:|---:|---:|
| Premium | 1471199 | 860.35 | 339 |
| Standard | 1323622 | 492.60 | 559 |
| Standard HD | 1283471 | 645.61 | 407 |
| Premium Plus | 1262398 | 1075.30 | 228 |
| Basic | 782554 | 326.61 | 493 |
| Basic Lite | 334329 | 224.83 | 298 |
### Q2 – Subscribers Who Never Recharged

| Metric | Count |
|---|---:|
| Never Recharged Subscribers | 76 |
### Q3 – City-wise Subscriber Ranking

| Metric | Count |
|---|---:|
| Total Subscribers Ranked | 2400 |
| Rows Displayed in Terminal | First 10 |


### Q4 – Running Recharge Total

| Subscriber ID | Recharge Date | Amount (INR) | Running Total (INR) |
|---|---|---:|---:|
| TP00010 | 2025-10-15 | 498 | 498 |
| TP00010 | 2025-12-15 | 498 | 996 |
| TP00010 | 2026-01-15 | 498 | 1494 |
| TP00010 | 2026-02-15 | 498 | 1992 |
| TP00010 | 2026-03-13 | 498 | 2490 |
### SQL Query Execution
- SQL queries executed successfully using SQLite.
- Database contains 3 tables: subscribers, recharges, plans.
- Query output generated successfully.

## Raw Data Audit
### Additional Subscriber Audit Results
Audit Check
#### Result
Age values failing the 10–100 validity check (including missing ages)
105
Missing Age Values
99
Age values outside 10–100 (excluding missing values)
6
Distinct City Spellings
22
Distinct Auto-Renew Spellings
6
#### Observations:
99 subscriber records have missing age values.
6 non-missing age values are outside the valid range of 10–100.
City values contain 22 distinct spellings that require standardisation.
Auto-renew values contain 6 distinct spellings that require standardisation.

### Subscribers Audit

- Shape: 2415 rows × 17 columns
- Exact duplicate rows: 15
- Distinct subscriber IDs: 2400

| Column | Missing Count | Missing Percentage |
|---|---:|---:|
| subscriber_id | 0 | 0.00% |
| city | 0 | 0.00% |
| plan_id | 0 | 0.00% |
| tenure_months | 0 | 0.00% |
| age | 99 | 4.10% |
| payment_mode | 116 | 4.80% |
| auto_renew | 0 | 0.00% |
| add_on_count | 0 | 0.00% |
| monthly_recharge_inr | 0 | 0.00% |
| hours_watched_per_week | 0 | 0.00% |
| hd_hours_per_week | 0 | 0.00% |
| sports_hours_per_week | 0 | 0.00% |
| channels_watched | 0 | 0.00% |
| support_calls_90d | 0 | 0.00% |
| closure_request_logged | 0 | 0.00% |
| next_cycle_recharge_inr | 516 | 21.37% |
| churned | 0 | 0.00% |

### Recharges Audit

- Shape: 13055 rows × 6 columns
- Exact duplicate rows: 60
- Distinct recharge IDs: 12995

| Column | Data Type | Missing Count | Missing Percentage |
|---|---|---:|---:|
| recharge_id | str | 0 | 0.0% |
| subscriber_id | str | 0 | 0.0% |
| recharge_date | str | 0 | 0.0% |
| amount_inr | str | 0 | 0.0% |
| status | str | 0 | 0.0% |
| channel | str | 0 | 0.0% |

### Recharges Additional Audit

- Non-numeric amounts: 366
- Distinct raw status values: 6
- Unknown subscriber IDs: 10

## Data Cleaning Rules and Results

### Subscribers Data Cleaning
- Removed 15 exact duplicate rows.
- Retained 2400 unique subscribers.
- Standardized city names.
- Standardized auto-renew values into Yes/No.
- Kept missing values unchanged; no imputation was performed in Part A.
- Cleaned subscriber data saved to data/clean/subscribers.csv.

### Recharges Data Cleaning
- Removed 60 exact duplicate rows.
- Removed 10 records with unknown subscriber IDs.
- Cleaned recharge data contains 12985 rows.
- Rebuilt 364 non-numeric recharge amounts.
- Standardized recharge status values to lowercase.
- Cleaned recharge data saved to data/clean/recharges.csv.

### Plans Data
- 6 plans stored in data/clean/plans.csv.

### SQLite Database
- Database saved as data/tataplay.db.
- Tables: subscribers, recharges, plans.

### City-wise Subscriber Count

| City | Subscribers |
|---|---:|
| Mumbai | 524 |
| Delhi | 436 |
| Chennai | 391 |
| Bengaluru | 386 |
| Hyderabad | 262 |
| Pune | 245 |
| Kolkata | 156 |
| *Total* | *2400* |


## Part 2: Churn Modelling
### Objectives
Build a machine learning model to predict subscriber churn.
Prepare numerical and categorical features.
Exclude data leakage columns.
Split data into training, validation, and test sets.
Compare models and select the best model.
Select an appropriate prediction threshold.
Evaluate model performance and business cost.
Model Results
Metric
Result
Total Rows
2,400
Churners
514
Churn Rate
21.4167%
Training Rows
1,440
Validation Rows
480
Test Rows
480
Selected Model
Random Forest
Selected Threshold
0.30
Test Precision
0.5248
Test Recall
0.7184
Test F1 Score
0.6066
Test Cost (INR)
54,900
No-action Cost (INR)
123,600
Offer-everyone Cost (INR)
113,100
Data Leakage Prevention
The following columns were excluded from the final model:
closure_request_logged
next_cycle_recharge_inr
The test set was kept separate before preprocessing, tuning, and threshold selection.
Output Files
outputs/churn_model.joblib
outputs/test_scores.csv
outputs/part_b_report.txt
Model reload predictions were identical.
The test_scores.csv file contains predictions for all 480 held-out test subscribers.
### Problem Framing
Framing Question
Answer
What decision will the prediction drive?
Identify subscribers likely to churn in April 2026.
Who acts, and what changes?
The retention team contacts high-risk subscribers and offers suitable retention support or deals.
What is the exact target column?
churned
What type of target is it?
Binary classification (0 = stayed, 1 = churned).
What is the cost of wrong predictions?
False negative: ₹1,200. False positive: ₹300.
The dataset contains 2,400 subscribers, including 514 churners (21.42%) and 1,886 non-churners (78.58%).
### model results
Metric
Result
#### data summary
Total Rows
2,400
Churners
514
Churn Rate
21.4167%
Training Rows
1,440
Validation Rows
480
Test Rows
480
#### model selection
Selected Model :
Random Forest
Selected Threshold
0.30

#### test set performance
Test Precision
0.5248
Test Recall
0.7184
Test F1 Score
0.6066
#### business cost comparision
Test Cost (INR)
54,900
No-action Cost (INR)
123,600
Offer-everyone Cost (INR)
144,000
Strategy
Test Cost (INR)
No Action
₹123,600
Offer Everyone
₹113,100
Random Forest Model
₹54,900
Logistic Regression
₹51,000

### 2. Data Preparation and Train-Test Split
The clean subscriber and recharge datasets were used for churn modelling. Three recharge-related features were calculated using recharge records up to 31 March 2026:
n_success_6m: Number of successful recharges in the previous six months.
n_failed_6m: Number of failed recharges in the previous six months.
recency_days: Number of days since the last successful recharge as of 31 March 2026.
The recency_days feature was missing for 76 subscribers who had no successful recharge during the observation window.
The model used 16 features before one-hot encoding:

Numeric features (12):
tenure_months, age, add_on_count, monthly_recharge_inr,
hours_watched_per_week, hd_hours_per_week, sports_hours_per_week,
channels_watched, support_calls_90d, n_success_6m,
n_failed_6m, recency_days.

Categorical features (4):
city, plan_id, payment_mode, auto_renew.
Subscribers without recharge records were assigned zero for both recharge counts. Missing values in other features were retained for preprocessing.
The dataset was split using stratified sampling with random_state=42:
Dataset	Rows	Churners
Training	1,440	308
Validation	480	103
Test	480	103
The test set was held out until final evaluation. The training set was used for model fitting and cross-validation, while the validation set was used for model comparison and threshold selection.
The preprocessing pipeline (imputation, scaling, and one-hot encoding) was fitted only on the training set. The validation and test sets were transformed using the fitted training pipeline. No test row was used for imputation, scaling, encoding, model tuning, or threshold selection.
### 3. Preprocessing and Leakage Prevention
A single ColumnTransformer was used for preprocessing.
Numeric features: Missing values were filled using the median, followed by StandardScaler.
Categorical features: Missing values" were filled using the most frequent value, followed by OneHotEncoder(handle_unknown="ignore).
The preprocessing steps were fitted only on the training data to prevent data leakage.
The transformed dataset contained 31 features after one-hot encoding.
The columns closure_request_logged and next_cycle_recharge_inr were excluded from model training because they could reveal information related to the churn outcome. Including them caused unrealistically high validation performance.
Leakage demonstration using Random Forest on validation data:

With leakage: Accuracy = 0.983, Churn F1 = 0.961.
Without leakage: Accuracy = 0.823, Churn F1 = 0.514.
The median age used for imputation was 38.0. The training-set mean tenure was 22.65 months, compared with 22.46 months for the full dataset.
### 4.Baseline and Model comparision
The majority-class baseline always predicted that subscribers would stay. It achieved 0.785 accuracy but a churn F1-score of 0.000.
Logistic Regression achieved the following validation results:
Accuracy: 0.833
Precision: 0.646
Recall: 0.495
Churn F1-score: 0.560
The unrestricted Decision Tree and Random Forest both achieved 1.000 training accuracy, but their validation F1-scores were lower (0.459 and 0.514). This indicates overfitting.
A Decision Tree depth comparison showed that max_depth=6 achieved the best validation churn F1-score of 0.545. Increasing tree depth beyond this point generally reduced validation performance.
The Decision Tree training accuracy was 0.815 at maximum depth 1 and increased to 0.957 at maximum depth 10. The best validation churn F1 score of 0.545 was achieved at maximum depth 6.
### 5.Cross-validation and Hyperparameter Tuning
Stratified 5-fold cross-validation was used with shuffle=True and random_state=42 to tune the models. Hyperparameter tuning was performed only on the training dataset using churn F1-score.
Logistic Regression:
C values tested: 0.01, 0.1, 1, 10, 100.
Best parameter: C = 100.
Best mean CV F1-score: 0.507 (standard deviation: 0.035).
Random Forest:
Number of estimators: 50, 100, 150.
Maximum depth: 3, 4, 5, 6, 8.
Maximum features: 3, 4, 5.
Total combinations: 45 (225 fits).
Best parameters: n_estimators=100, max_depth=8, max_features=5.
Best mean CV F1-score: 0.439 (standard deviation: 0.061).
The standard deviation indicates how much the model's performance varies across cross-validation folds. 
A lower value indicates more consistent performance.
Logistic Regression was more consistent across folds because its standard deviation (0.035) was lower than Random Forest (0.061).


 ### 6.Threshold selection and cost Evaluation
 The classification threshold was selected using validation data by comparing expected business costs.
False negative cost (missed churner): ₹1,200.
False positive cost (unnecessary retention offer): ₹300.
Logistic Regression selected threshold: 0.20, with validation cost of ₹56,400.
Random Forest selected threshold: 0.30, with validation cost of ₹53,100.
Random Forest was selected because it achieved the lower validation cost. The test set was not used for model selection or threshold tuning.
On the held-out test set, Random Forest achieved:
Metric
Result
True Negatives (TN)
310
False Positives (FP)
67
False Negatives (FN)
29
True Positives (TP)
74
Precision
0.525
Recall
0.718
Churn F1-score
0.607
Accuracy
0.800
Total business cost
₹54,900
The no-action cost was ₹1,23,600. The selected model reduced the cost to 44.4% of the no-action cost, demonstrating a substantial improvement in retention decision-making.
### 7.Model Explainability and Saved Output
The Random Forest model's top five important features were:
Feature
Importance
support_calls_90d
0.196
recency_days
0.091
tenure_months
0.082
n_success_6m
0.079
hd_hours_per_week
0.067
The Logistic Regression coefficients provided additional insights:
Feature
Coefficient
support_calls_90d
+1.075
tenure_months
-0.511
n_failed_6m
+0.211
A positive coefficient indicates a higher predicted likelihood of churn, while a negative coefficient indicates a lower predicted likelihood of churn.
The selected Random Forest pipeline was saved using Joblib. The model was reloaded and its test predictions were verified to be identical.
Generated output files:
outputs/churn_model.joblib – saved churn prediction pipeline.
outputs/test_scores.csv – test subscriber IDs, churn probabilities, and actual churn labels (480 rows).
outputs/part_b_report.txt – Part B modelling report.
### 8.Business Impact and Conclusion
The selected Random Forest model identified 74 actual churners out of 103 churners in the held-out test set, achieving a recall of 0.718.
The model's total test cost was ₹54,900 compared with the no-action cost of ₹1,23,600. This represents a 55.6% reduction in expected business cost.
The model and test scores are saved for use in Part C revenue-at-risk analysis and Part D retention support briefs. The saved preprocessing pipeline ensures that new subscriber data receives the same transformations during prediction.
 
## Part C - Segments, Spend Model and Revenue at Risk
### 1. Customer Segmentation
#### Objective
The objective of Part C is to segment Tata Play subscribers into meaningful customer groups based on their usage patterns and subscription behaviour. This helps identify at-risk customers and develop targeted retention strategies.
#### Method
Used K-Means clustering.
Selected three features: tenure_months, hours_watched_per_week, and monthly_recharge_inr.
Standardized the features using StandardScaler.
Tested K values from 2 to 8.
Selected K=3 based on the elbow method, silhouette scores, and business interpretation.
#### K-Means Results
K
Inertia
Silhouette Score
2
3728.22
0.420
3
2812.96
0.346
4
2193.93
0.340
5
1781.10
0.343
6
1502.48
0.344
7
1292.83
0.364
8
1191.42
0.336
K=3 was selected because it provides a useful balance between clustering quality and meaningful business segments.
#### Segment Profiles
Segment
Size
Mean Tenure
Mean Hours
Mean Recharge (INR)
Churn Rate
Premium
651
34.187
31.729
872.598
11.1%
At-Risk
717
32.416
13.362
404.237
16.0%
New & Growing
1032
8.145
13.397
464.752
31.7%
The segments were named based on their average recharge, churn rate, and tenure.
#### Business Actions
Premium: Offer loyalty rewards and premium upgrades.
At-Risk: Provide retention offers and proactive support.
New & Growing: Encourage engagement and auto-renewal.
Total subscribers segmented: 2,400
Number of segments: 3
Output file: outputs/segments.csv
#### New Subscriber Assignment
A new subscriber with tenure of 4 months, 15 weekly viewing hours, and monthly recharge of INR 520 was assigned to a segment using the nearest cluster centroid method.
Nearest segment: At-Risk
Nearest centroid distance: 0.3766
K-Means prediction: At-Risk
Agreement between both methods: Yes
Both methods assigned the subscriber to the At-Risk segment.
### 2. Correlation Analysis
#### Objective
Identify highly correlated features to understand relationships between subscriber viewing behaviour variables.
#### Method
Calculated the correlation matrix for hours watched, HD hours, sports hours, and channels watched. Identified feature pairs with an absolute correlation greater than 0.9.
#### Results
Feature Pair
Correlation
Hours Watched – HD Hours
0.979
Hours Watched – Sports Hours
0.947
Hours Watched – Channels Watched
0.938
HD Hours – Sports Hours
0.927
HD Hours – Channels Watched
0.921
The analysis identified strong positive correlations among viewing behaviour features. These relationships indicate that some features contain overlapping information.
### 3. Spend Prediction Model
#### Objective
Predict the next-cycle recharge amount for non-churned subscribers to estimate their future spending.
#### Method
Used non-churned subscribers for model training.
Selected monthly recharge, tenure, viewing hours, HD hours, sports hours, channels watched, and support calls as input features.
Used next_cycle_recharge_inr as the target variable.
Split the data into 80% training and 20% testing.
Training rows: 1,508
Testing rows: 378
Built Linear Regression, Ridge Regression, and Lasso Regression models.
Used 5-fold cross-validation to tune Ridge and Lasso regularization parameters.
#### Model Results
Model
Test R²
MAE
RMSE
Linear Regression
0.993
20.16
24.70
Ridge Regression
0.993
20.16
24.70
Lasso Regression
0.993
20.11
24.65
#### Best Hyperparameters
Linear Regression: No alpha parameter.
Ridge Regression: Best alpha = 0.01.
Lasso Regression: Best alpha = 0.1.
#### Lasso Feature Selection
Best alpha: 0.1
Best cross-validation R²: 0.9941
Features with zero coefficients:
tenure_months
hours_watched_per_week
channels_watched
Lasso uses an L1 regularization penalty that can reduce some feature coefficients to zero. The removed features may contain information overlapping with other correlated features. This does not necessarily mean those features are individually useless.
All three models achieved high predictive performance. Lasso produced a slightly lower MAE and RMSE.
### 4. Stability Experiment
#### Objective
Evaluate how consistently Linear Regression and Ridge Regression estimate the coefficient of hours_watched_per_week when the training data changes.
#### Method
Used the training dataset from the spend prediction experiment.
Created five different samples, each containing 80% of the training rows.
Used different random states for each sample.
Trained Linear Regression and Ridge Regression on each sample.
Recorded the coefficient of hours_watched_per_week.
Compared the population standard deviation of the coefficients.
#### Results
Run
Linear Coefficient
Ridge Coefficient
1
-5.0483
-5.0337
2
-6.4153
-6.3996
3
-3.9448
-3.9306
4
-4.1476
-4.1323
5
-5.5334
-5.5181
Population Standard Deviation
0.9087
0.9083
Ridge Regression showed slightly lower coefficient variation than Linear Regression in this experiment. This suggests that Ridge provides marginally more stable coefficient estimates for this feature under the tested samples.
The results were saved as outputs/stability_experiment.csv.
### 5. Revenue at Risk and Retention Priority
#### Objective
Identify subscribers who are likely to churn and estimate the revenue that could be lost if they leave.
#### Method
Used churn probabilities from outputs/test_scores.csv.
Combined churn probabilities with customer segments and spend-related features.
Used the best Ridge Regression model to predict next-cycle recharge.
Avoided negative recharge predictions by setting the minimum predicted value to zero.
Calculated Revenue at Risk using:
Revenue at Risk = Churn Probability × Predicted Next-Cycle Recharge
Ranked subscribers by Revenue at Risk and selected the top 15 for retention priority.
#### Results
Total Revenue at Risk: INR 63,005.13
Top 15 priority subscribers included 12 actual churners.
Actual churner rate in the top 15: 80%
Output file: outputs/retention_priority.csv
The top 15 list is based on test subscribers whose actual churn outcomes are already known. It is used for evaluation and analysis, not presented as a prospective list of subscribers whose future outcomes are unknown.

## part D - LLM Engineering, RAG & Retention Copilot

### Task 1 - reliable LLM client
#### Implementation
Implemented llm_client.py with mock and live API modes.
#### Features:
Uses the OpenRouter chat completions API format.
Supports mock mode and live mode using environment variables.
Handles HTTP 400, 401 and 404 errors without retrying.
Retries HTTP 429 errors up to 3 times using exponential backoff.
Detects responses truncated because of max_tokens.
Tracks recovered rate-limit responses.
#### Test Results:
Test
Result
Missing Authorization
HTTP 401
Incorrect URL
HTTP 404
max_tokens=3
finish_reason: length
Memory without prior context
I  don't know your name.
Memory with prior context
Your name is Asha.
30 logical requests
33 total API requests
Rate-limit recovery
3 recovered responses
All Task 1 tests passed successfully.

### Task 2 - Prompt design & Few-shot classification
#### Implementation
Implemented ticket classification using weak, zero-shot, and few-shot prompting with LangChain prompt templates and the shared LLM client in ticket_classifier.py.
#### Features
Used LangChain ChatPromptTemplate to design structured prompts.
Implemented weak, strong zero-shot, and few-shot classification.
Used 13 examples from few_shot_examples.csv for few-shot prompting.
Processed 146 readable support tickets.
Used the shared LLM client for all classification requests.
Compared classification accuracy across the three prompting strategies.
#### Test Results
Prompting Strategy
Valid Labels
Correct Predictions
Accuracy
Weak Prompt
0/146
0
0%
Zero-Shot Prompt
146/146
123/146
84.25%
Few-Shot Prompt
146/146
142/146
97.26%
Rate-limit recoveries: 18 per run.
Few-shot prompting achieved the highest classification accuracy.
Four incorrectly classified tickets contained two intents, showing the difficulty of handling multi-intent support requests.
Observations
Few-shot prompting improved classification accuracy by providing relevant examples of ticket categories. Multi-intent tickets remain challenging and could be improved by allowing multiple labels or adding clearer examples.
Output
Generated outputs/ticket_classification.csv with ticket IDs, true categories, zero-shot predictions, and few-shot predictions.

### Task 3 - Structured Ticket Extraction

#### Implementation
Implemented structured ticket extraction using Pydantic validation, LangChain output parsers, and the shared LLM client.
#### Features
Defined a TicketRecord Pydantic model.
Validated subscriber ID, category, urgency, and refund intent.
Used PydanticOutputParser to enforce structured output.
Retried validation failures up to two times.
Sent tickets that failed validation to manual review.
Saved extracted records in outputs/ticket_extractions.jsonl.
#### Test Results
Metric
Result
Total tickets
150
Valid on first try
118
Valid after one retry
28
Manual review
4
Total valid records
146
Wants refund
31
Null subscriber ID
75
Recovered rate limits
23
Validation Demonstration
Urgency value "3" was successfully converted to integer 3.
Urgency value 9 produced a less_than_equal validation error.
Invalid category "refund" produced a literal_error.
Observations
The validation and retry mechanism successfully recovered 28 tickets. Four tickets remained invalid and required manual review instead of being accepted as unreliable records.

### Task 4 — RAG Policy Assistant

#### Implementation
Implemented a Retrieval-Augmented Generation (RAG) policy assistant using ChromaDB, sentence-transformer embeddings, and the shared LLM client.
#### Features
Loaded and processed five Tata Play policy documents.
Split policy documents into chunks of 400 characters with 60-character overlap.
Generated 13 policy chunks.
Used ChromaDB with cosine similarity for vector search.
Retrieved the top 3 relevant chunks for each question.
Applied a similarity threshold to avoid answering unsupported questions.
Returned a fallback response when policy information was insufficient.
Saved evaluation results in outputs/rag_eval.csv.
#### Retrieval Evaluation
Metric
Result
Total evaluation questions
16
Answerable questions
12
Top-3 retrieval hits
12/12
Top-1 correct policy file
12/12
Keyword baseline top-1 accuracy
9/12 (75%)
### Grounded Answer Evaluation

- Grounded test: After 90 days the account is archived and a new connection with a new subscriber ID is needed.
- Ungrounded test: I don't have enough information to answer that.
- Ungrounded prompt test: The assistant generated unsupported information, showing that grounding limitations remain.
#### Chunk Size Comparison
Chunk Configuration
Total Chunks
Top-3 Retrieval
Correct Grounded Answers
400 characters, 60 overlap
13
12/12
12/12
200 characters, 30 overlap
25
12/12
12/12
### Observations

- Semantic retrieval performed better than the keyword baseline, achieving 12/12 correct Top-1 policy matches compared with 9/12 for keyword search.
- The similarity threshold was set to 0.32. Answerable questions had similarity scores between 0.334 and 0.637, while unanswerable questions had scores of 0.069, -0.047, 0.295 and 0.304.
- The threshold helps prevent unsupported answers by returning the fallback response when retrieved context is below the threshold.
- The small gap between the highest unanswerable score (0.304) and the lowest answerable score (0.334) remains a limitation.

### Task 5 — Retention Copilot

#### Implementation
Implemented a retention copilot to generate personalized retention briefs for high-risk and medium-risk subscribers using churn predictions, subscriber segments, and retrieved policy context.
#### Features
Loaded the saved churn prediction model from outputs/churn_model.joblib.
Re-scored the 15 subscribers listed in outputs/retention_priority.csv.
Calculated churn probabilities using the saved model and used the saved Part C priority probabilities for final risk-band assignment.
Assigned High, Medium, and Low risk bands.
Retrieved subscriber segments from outputs/segments.csv.
Retrieved relevant retention policy chunks using the RAG policy assistant.
Used Pydantic validation to validate generated retention briefs.
Applied retry handling for invalid responses, with up to three attempts.
Saved the final briefs in outputs/retention_briefs.jsonl.
Retention Offer Rules
Condition
Recommended Action
High risk and at least 3 failed recharges
Auto-renew setup call and 7-day grace extension
High risk and tenure at least 12 months
15% loyalty discount for the next 3 recharges
Other High-risk subscribers
Free add-on pack for 2 months
Medium or Low risk
No retention offer
#### Test Results
Metric
Result
Priority subscribers processed
15
Valid retention briefs
15
Invalid briefs
0
Manual review
0
High-risk subscribers
14
Medium-risk subscribers
1
Low-risk subscribers
0
#### Recommended Action Distribution
Recommended Action
Subscribers
Auto-renew setup call and 7-day grace extension
4
15% loyalty discount for the next 3 recharges
4
Free add-on pack for 2 months
6
No retention offer
1
Total
15
All 15 retention briefs passed validation successfully. No subscriber required manual review.
#### Observations
The retention copilot successfully generated valid, personalized retention briefs for all 15 priority subscribers. It combined churn risk, subscriber tenure, recharge history, customer segments, and retrieved policy context to recommend appropriate retention actions.
The system assigned 14 subscribers to the High-risk band and 1 subscriber to the Medium-risk band. All generated briefs passed Pydantic validation, demonstrating successful integration of churn prediction, RAG-based policy retrieval, and structured LLM output.

## Limitations and Next Steps
### Limitations
#### Synthetic Data:
 All subscriber, recharge, plan, and support ticket data used in this project is synthetically generated and does not represent actual Tata Play customer records.
#### One Time Window:
 The analysis uses a single observation window ending on 31 March 2026, with churn measured for April 2026. Model performance across different time periods has not been evaluated.
#### Deterministic Mock LLM:
 The project uses the supplied mock LLM rather than a real language model. Therefore, the results may not represent the behaviour or performance of a real-world LLM.
#### Test-Set Priority List: 
The top 15 retention-priority subscribers were selected from the test dataset, where actual churn outcomes are already known. This list is intended for evaluation and analysis, not direct future deployment.
#### Thin Retrieval Margin:
 The difference between the highest unanswerable similarity score (0.304) and the lowest answerable similarity score (0.334) is only 0.030. This small margin may affect retrieval reliability.
### Next Steps
Evaluate the churn model using real customer data and multiple time periods.
Test the model on new, unseen subscriber data before production use.
Evaluate the copilot with a real language model and compare its responses with the mock LLM.
Improve RAG retrieval by testing different chunk sizes, similarity thresholds, and embedding models.
Validate retention recommendations through controlled business experiments.
### Overall Conclusion
This project successfully developed a Tata Play Subscriber Retention and Support Copilot using synthetic subscriber, recharge, plan, and support ticket data.
The project covered data generation, data cleaning, SQL analysis, churn prediction, customer segmentation, spend prediction, revenue-at-risk analysis, LLM-based ticket classification, structured ticket extraction, and RAG-based policy retrieval.
The Random Forest churn model achieved a test recall of 0.7184 and reduced the test business cost to ₹54,900 compared with the no-action cost of ₹1,23,600.
The retention copilot generated 15 valid retention briefs, with no invalid records or manual reviews. It combined churn risk, subscriber information, customer segments, and policy context to recommend retention actions.
Overall, the project demonstrates how data analytics, machine learning, and LLM-based systems can support subscriber retention and customer service decision-making.