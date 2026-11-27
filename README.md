# Capstone-mortality-climate
End-to-end machine learning project predicting whether a death is climate-sensitive, using mortality records from eastern Uganda (2007-2022) and climate features. Includes EDA, feature engineering, model comparison and findings.
Goal: Build an end-to-end machine learning solution that predicts whether a death is climate-sensitive, using mortality records from eastern Uganda (2007-2022). We will explore the data, clean and engineer features, compare models, and report our findings and recommendations.
me: lead and integrator	1 person	Plan, daily check-ins, merging the notebook, final submission, and the "approach and decisions" write-up
EDA and visualisation	1–2 people	Distributions, target balance, trends over time, location and zone patterns, age vs target, correlations
Cleaning and preprocessing	1 person	Data types, duplicates, outliers (for example age, and temperature consistency across min, avg and max), encoding, scaling, and a reusable preprocessing pipeline
Feature engineering	1–2 people	Date features (month, season, year), age groups, location-level features, temperature range, and the downloaded climate features if you go that route
Modelling	2	people Baseline, then tree-based models and tuning. Split the models between the two (see Days 5 to 8)
Evaluation, interpretation and report	1	person Metrics, confusion matrix, ROC curve, feature importance or SHAP, the findings and recommendations.
10-day timeline (Thu 26 Nov to Sat 5 Dec)
	Thu 26 Nov	Kickoff: read the brief together, assign roles, confirm the metric and the climate-features question with your lecturer, set up the repo and the notebook skeleton	Roles list and notebook skeleton with section headings
	Fri 27 Nov	Everyone loads the data and does first-look checks. Start EDA and cleaning	Data-quality notes and a first batch of plots
	Sat 28 Nov	Finish EDA. Cleaning pipeline done. Start climate-feature download if needed	Cleaned dataset, EDA insights list
	Sun 29 Nov	Feature engineering. Agree one validation scheme (stratified k-fold on train)	Final feature set v1, a documented CV setup
	Mon 30 Nov	Baseline models (logistic regression, plus a simple tree)	A baseline score everyone can beat
	Tue 1 Dec	Stronger models: random forest, gradient boosting (XGBoost, LightGBM). One modeller takes each family	Comparison table v1
	Wed 2 Dec	Hyperparameter tuning and handling class imbalance	Tuned models
	Thu 3 Dec	Pick the final model. Full evaluation, interpretation, and predictions on the test set	Final metrics, feature importance, test predictions file
	Fri 4 Dec	Write-up: findings, conclusions, recommendations, clean the notebook so it runs top to bottom, polish the plots	Complete draft notebook and summary
	Sat 5 Dec	Review the whole thing, rerun the notebook from scratch, fix any errors, submit	Submitted project
