# Research Log

## 27 Nov 2026: Climate features (task 2)

**What we did:** Extracted climate features from Google Earth Engine for every record in Train and Test, using each record's latitude, longitude and death date. Each window covers the days before the death date (the death date itself is excluded). Features were merged back onto Train and Test using ID. Notebook: notebooks/02_climate_features_extraction.ipynb

**Features built (16):**
- Rainfall (CHIRPS daily): rain_sum_7d, rain_sum_30d, rain_sum_90d, rain_days_30d (days with more than 1 mm), max_daily_rain_30d
- Temperature (ERA5-Land daily): tavg_7d, tavg_30d, tavg_90d, tmax_30d, tmin_30d, hot_days_30d (days above 35 C), temp_range_mean_30d
- Vegetation (MODIS NDVI): ndvi_30d, ndvi_90d
- Terrain (SRTM): elevation, slope

**Checks after merging:**
- Row counts unchanged (Train 3,146, Test 1,030), so no duplicated IDs.
- No missing values in any of the 16 features.
- Value ranges look realistic (average temperature about 22 C, elevation about 1,090 to 1,310 m, NDVI within -1 to 1).

**Decision: dropped hot_days_30d.** It is 0 for every record. The highest 30-day maximum temperature in the data is about 34.7 C, so the 35 C threshold is never crossed. A column with no variation cannot help a model. 15 climate features remain.

**Note:** Temperature, elevation and slope vary very little across records (for example, tavg_30d has a standard deviation under 1 C), so they may not be strong predictors. The three average-temperature columns are also likely to be highly correlated with each other.

## Open questions

1. **The original precipitation column.** It correlates only weakly with our new rainfall totals (0.29 with rain_sum_7d, 0.23 with rain_sum_30d). The dataset does not document its time window, units or source. Possible explanation: it covers a different window or comes from a different source. To confirm with the tutor or the data source documentation. Decide later whether to keep it, drop it, or use both.
2. **Zero-rain records.** The minimum of rain_sum_30d and rain_days_30d is exactly 0, which is unusual for this area. To check whether these rows cluster in one year or month (possible data gap) or are spread out (real dry spells).
3. **Meaning of the label.** What counts as a climate-sensitive death is not defined in the data files. Research in progress.
## 1 Dec 2026: Lagged climate features (task 2, extension)

**Why:** Kiragga et al. (2025, BMC Public Health 25:2825) found that malaria death risk in the Iganga-Mayuge area rose 4 to 8 weeks after higher maximum temperatures in children (and 5 to 11 weeks across all ages), and 11 to 12 weeks after very high weekly rainfall. Our first features averaged over the 7, 30 and 90 days before death, which blur these lags together, so we built features for the specific lagged windows.

**Features built (11), using the same Earth Engine method as before (ERA5-Land temperature, CHIRPS rainfall, point values at each record's coordinates):**
- tavg_d28_56: mean temperature, days 28 to 56 before death
- tmax_d28_56: mean daily maximum temperature, days 28 to 56 before death
- rain_sum_d77_84: total rainfall, days 77 to 84 before death
- tmax_wk_lag0, tmax_wk_lag4, tmax_wk_lag8, tmax_wk_lag12: mean daily maximum temperature in the single week that many weeks before death
- rain_wk_lag0, rain_wk_lag4, rain_wk_lag8, rain_wk_lag12: total rainfall in the single week that many weeks before death

**Files:** climate_lag_features.csv (features only); train_merged_v2.csv and test_merged_v2.csv (original columns, first climate features and lagged features merged by ID).

**Correlation check:** All correlations with is_climate_sensitive were very weak (absolute value below 0.05). The strongest was rain_sum_30d at -0.045, an older 30-day feature. Among the new lagged features the strongest was tmax_wk_lag0 at -0.029, followed by tmax_d28_56 at -0.024. The temperature lags the paper highlights (tmax_wk_lag4 at -0.016 and tmax_wk_lag8 at -0.013) were weaker than the older tmax_30d (-0.018), and the rainfall lag features were close to zero (rain_sum_d77_84 at 0.010 and rain_wk_lag12 at 0.005). So simple correlations do not show the paper's 4 to 8 week temperature pattern in our data. The slightly negative sign at lag 0 is in the same direction as the paper's lag-0 finding, but the values are too small to read much into. Pairwise correlation with a yes/no label can miss non-linear or age-dependent effects, so the model comparison is the real test.

**Note:** The paper models weekly population counts, while we classify individual deaths, so its effects may not transfer directly. The real test is whether these features improve model scores over age, gender and zone alone (see baseline_results.csv).
## 1 Dec 2026: Baseline models and feature-set comparison

**Setup:** Stratified 5-fold cross-validation (seed 42) on the training data (3,146 rows). Four model types (dummy, logistic regression, random forest, gradient boosting) on five feature sets: A (age, gender, zone), B (A plus the original temperature, precipitation and month columns), C (B plus 15 climate features), D (C plus 11 lagged features), E (climate and month only, no age). All models use default settings; no tuning yet. Files: outputs/baseline_results.csv, outputs/repeated_cv_results.csv. Notebook: notebooks/03_baseline_models.ipynb.

**Metrics note:** About 65% of records are class 1, so accuracy and F1 look high for every model (the dummy model scores accuracy 0.651 and F1 0.788). We judge models mainly by ROC-AUC and balanced accuracy.

**Findings:**
1. **Age, gender and zone do most of the work.** Set A reaches ROC-AUC 0.75 to 0.77 and balanced accuracy about 0.68, against 0.50 and 0.50 for the dummy model.
2. **Climate features give a small, consistent gain.** From B to C, ROC-AUC rose for all three models (logistic regression 0.748 to 0.761, random forest 0.774 to 0.789, gradient boosting 0.755 to 0.771). Repeated 5-fold CV (3 repeats, random forest) confirmed it: 0.771 (+/- 0.017) for B against 0.788 (+/- 0.017) for C. The gain is about one standard deviation, so it is modest. Balanced accuracy did not improve (0.704 to 0.699), so the benefit is in ranking, not at the default 0.5 threshold.
3. **The gain comes from time-varying climate, not location.** Adding only elevation and slope (fixed per location) gave 0.765, no better than B. Adding the time-varying climate features alone gave 0.788, the same as the full set. Caveat: time-varying features can also reflect year, season or long-term trend, so this does not show a causal weather effect.
4. **The lagged features add nothing.** D scored 0.784 against 0.788 for C in repeated CV, and the three models moved by -0.003, -0.001 and +0.001 in the single run. This agrees with the weak correlations (all below 0.05 in absolute value) and means we do not see the paper's 4 to 8 week temperature lag in our data.
5. **Climate alone is close to chance.** Set E (no age) gave ROC-AUC 0.53 to 0.575 and balanced accuracy about 0.50 to 0.51.
6. **Feature importance: age dominates; climate features each contribute very little.** Permutation importance (random forest, feature set D, single 25% hold-out split, 5 repeats, scored by ROC-AUC) put age far ahead: scrambling age cut ROC-AUC by 0.247, against 0.0039 for the next feature, rain_sum_90d, about 60 times less. The next climate features were tmin_30d (0.0031), tmax_30d (0.0020), rain_days_30d (0.0020), ndvi_90d (0.0014) and rain_sum_30d (0.0013); gender scored 0.0011. The lagged features ranked low (tmax_wk_lag12 0.0012, rain_sum_d77_84 0.0003), consistent with finding 4. Caveats: values below about 0.003 are probably within noise on one split, and correlated features (for example the three average-temperature columns) share importance, so each looks smaller than the group does. The longer-window features (90-day rainfall and NDVI) rank highest among the climate group, which may reflect slowly changing seasonal or long-term trend signals rather than short-term weather.
**Conclusion so far:** Age is by far the strongest predictor. Time-varying climate features add a small improvement in ROC-AUC, and lagged windows do not improve on them. Consistent with the literature that climate acts as an indirect cause of death.

**Next:** hyperparameter tuning of the best model, performance within children under 5, a check on how much of the climate gain comes from year or season trends, and a stacked ensemble.
## 1 Dec 2026: Hyperparameter tuning (random forest, feature set C)

**Setup:** Random search (25 combinations, 5-fold CV, ROC-AUC) over number of trees, depth, minimum leaf size, features per split, class weighting and rows per tree. Honest check with nested cross-validation: the search was repeated inside each of 5 outer folds (10 combinations, 3 inner folds) and compared with the default random forest on the same outer folds. Files: outputs/tuning_top5.csv, outputs/nested_cv_results.csv.

**Search results:** The five best settings scored 0.793 to 0.797 ROC-AUC, a spread smaller than the fold-to-fold variation (about 0.015), so many settings perform equally well. All five used 30 to 50% of the features per split, and four of five used class_weight='balanced'.

**Nested CV result (unbiased):** Tuned forest ROC-AUC 0.795 vs 0.790 for the default; higher in all 5 folds (differences from +0.0005 to +0.0125). Balanced accuracy 0.710 vs 0.696; higher in 4 of 5 folds. The best search score (0.797) is slightly optimistic because those settings were chosen on the same data.

**Conclusion:** Tuning gives a small but consistent improvement, mostly from class weighting and stronger regularisation. Chosen settings: n_estimators=200, min_samples_leaf=20, max_samples=0.7, max_features=0.5, max_depth=16, class_weight='balanced'.

**Next:** performance within children under 5, a stacked ensemble, final model and test predictions.
## 1 Dec 2026: Performance by age group and stacked ensemble

**Does climate help within age groups?** Using out-of-fold predictions from the tuned random forest (5-fold CV), we compared ROC-AUC without climate features (set B) and with them (set C) in each age group, with 95% bootstrap intervals for the difference (500 resamples). Files: outputs/under5_results.csv.
- Under 5 (n=1,733): 0.632 to 0.702, change +0.070 (95% interval 0.037 to 0.101). Clear improvement.
- 5 to 14 (n=117): change -0.004 (interval -0.063 to 0.060). Inconclusive; the group is too small.
- 15 and over (n=1,296): change +0.020 (interval 0.000 to 0.040). Borderline.
- All ages (n=3,146): 0.777 to 0.795, change +0.018 (interval 0.010 to 0.025).
The overall climate gain therefore comes mainly from children under 5, the group the literature identifies as most climate-vulnerable (Kiragga et al., 2025). Caveat: time-varying climate features may partly reflect year or season rather than weather itself.

**Stacked ensemble:** Random forest, gradient boosting and logistic regression combined with a logistic regression meta-model (5-fold CV, same folds). Stack ROC-AUC 0.775 (std 0.014), balanced accuracy 0.680; tuned random forest ROC-AUC 0.797 (std 0.015), balanced accuracy 0.731. The stack did not help, probably because all models see the same features and age dominates them, and the weaker base models add noise. The comparison slightly favours the forest because its settings were tuned on the same data, but the gap is larger than that bias (nested CV showed about 0.005). Files: outputs/stacking_results.csv.

**Decision:** Final model is the tuned random forest on feature set C (settings in the tuning entry).

**Next:** fit the final model on all training data, generate test predictions, make report figures, write findings and recommendations.
