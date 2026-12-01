Label and Domain Research: What "Climate-Sensitive Death" Probably Means and Which Features Should Matter
Mortality and climate project | 27 Nov 2026
Sources read
• Kiragga A, Otieno F, Nabukeera B, Ng'etich M, Tozan Y, Kajungu D. Climate-driven malaria mortality among children in malaria-endemic areas of Uganda. BMC Public Health 2025;25:2825. doi:10.1186/s12889-025-23678-0
• Kajungu D, et al. Cohort Profile: The Iganga-Mayuge Health and Demographic Surveillance Site, Uganda (IMHDSS). International Journal of Epidemiology 2020;49(4):1082-1082g. doi:10.1093/ije/dyaa064
• Dataset record: Kiragga et al. (2024), Exploring Climate and Health Pathways in the INSPIRE Network, Harvard Dataverse, doi:10.7910/DVN/DHDNIC
Where the data comes from
The records come from the Iganga-Mayuge Health and Demographic Surveillance Site (IMHDSS) in eastern Uganda: 65 villages over 155 km2, about 60% rural, with 94,568 residents in 2017. Every death is followed up with a verbal autopsy, an interview with relatives using WHO tools for neonates (0 to 28 days), children (29 days to 14 years) and adults (15 and over). The cohort profile says two physicians independently review each form to assign the cause of death. The malaria paper and the dataset record say causes were assigned with the InterVA algorithm. Either way, the cause behind any label is an estimate made from reported symptoms, not a medical certificate.
What the label probably means
Neither paper defines is_climate_sensitive, and the dataset has no cause-of-death column. The working assumption for this project is that the label groups deaths whose cause is sensitive to temperature, rainfall or related conditions, with malaria as the clearest case. The papers support this reading:
• The 2025 paper states that malaria is climate-sensitive, because temperature, rainfall and humidity affect mosquito habitats and parasite development.
• In 2016, malaria caused 59% of deaths in children beyond the neonatal period, and malnutrition was second at 15%. In adults, hypertension was the leading cause, followed by malaria, diabetes and AIDS. Birth injury, asphyxia and prematurity dominate neonatal deaths.
• Of 858 malaria deaths (2008 to 2022): 72.7% were children under 5, 8.5% were aged 5 to 14, 4.4% were aged 15 to 49 and 14.3% were 50 and over.
This matches the training data, where the label rate is 92% at ages 1 to 4, 79% under 1, and 30% at 65 and over. It is a hypothesis: the exact list of causes counted as climate-sensitive remains unknown, and this should be stated as an assumption in the final report.
What the literature says about which features should matter
Feature
Evidence
Expectation for our model
Age
73% of malaria deaths are under 5; children are the most climate-vulnerable group
Strongest predictor
Temperature
Weekly average maximum temperature of 25.2 to 29.9 C raised malaria death risk at lags of 5 to 11 weeks; under-5s were affected at about 8 weeks (RR 1.17), ages 5 to 14 at 4 to 8 weeks (RR 2.12 and 1.86). Children were more sensitive to temperature than to rainfall
Moderate, but only if the lag is captured
Rainfall
Raised risk only at lags of 11 to 12 weeks and very high weekly totals (above 646 mm); no significant association in children
Weak
Sex
Boys aged 5 to 14 were more vulnerable to temperature-related malaria death than girls
Test an age-by-sex interaction
Season and trend
The authors adjusted for seasonality and long-term trend; the area has two rainy seasons (March to May, September to November)
Include month and year, and watch for year acting as a shortcut
Implications for our feature set
• Add lagged windows. Our features cover 7, 30 and 90 days before death. The paper's effects sit at about 4 to 8 weeks (days 28 to 56) for temperature and 11 to 12 weeks (days 77 to 84) for rainfall, which our windows blur together. New features should average temperature over days 28 to 56 and total rainfall over days 77 to 84 before death.
• Use one temperature measure. The authors dropped models with more than one temperature variable because the three are highly correlated. We should expect the same among our tavg, tmax and tmin columns and keep the best one or two.
• Do not copy the thresholds. The paper reports weekly rainfall averaging 265.7 mm, while our CHIRPS 7-day totals average about 28 mm. The sources or units differ, so their cut-offs (such as 646 mm) cannot be reused. Our average temperature (22.1 C in the 30 days before death) does match theirs (22.1 C), which supports our extraction.
• Expect modest climate effects. The paper models weekly population counts, while we classify individual deaths, so its findings guide feature choice but will not transfer directly. Temperature, elevation and slope also vary little across our records.
Limitations and open questions
• InterVA can misclassify malaria because its symptoms overlap with other infections; the authors say malaria deaths may be over- or under-counted.
• Results come from a single site and may not generalise.
• Only 10% of the full dataset is public (per the paper), so our file is likely a subset.
• The exact causes included in the label are still unconfirmed.
