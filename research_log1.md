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
