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
