# ⚡ Energy Dashboard

A Streamlit dashboard that groups 20,000 city energy records with KMeans and predicts consumption from the generation mix with a small neural network.

![Energy Dashboard](figures/screenshot.png)

*The running app: the selected city's cluster, its generation mix, and the consumption predictor.*

## What it does and why

City energy data is reported month by month, so it is hard to see which cities behave alike or how a city's generation mix relates to what it consumes. The dashboard does three things:

- **Clusters** every record by consumption against total generation, so cities with a similar balance of demand and supply fall into the same group.
- **Shows** one city at a time: all of its rows as a table, its cluster, and a bar chart of where its electricity comes from (gas, coal, renewables). The badge and the chart are read from the first record for that city.
- **Predicts** consumption from the generation mix you type in, and flags a deficit when the prediction is higher than the generation you entered.

It is a small, readable demo of the full loop: clustering, regression, and a check that turns the model output into a decision.

## Dataset

`your_file_modified.csv`, 20,000 rows and 20 columns. Each row is one record for a city in a month between 2018 and 2022, across 50 city names and 5 states. No missing values, no duplicate rows.

The city names repeat across states and there are several records for the same city and month (up to 17), so each row is best treated as an independent record, not a clean monthly series. That is worth knowing before reading the city view: the app shows one record per city in its chart and badge. The columns used by the app:

| Column | Meaning |
| --- | --- |
| `City`, `State` | Location of the record |
| `Year`, `Month` | Month the record covers |
| `Population`, `Households`, `Businesses` | Size of the city |
| `Gen_Gas_MWh`, `Gen_Coal_MWh`, `Gen_Renew_MWh` | Generation by source, MWh |
| `Gen_Total_MWh` | Total generation, MWh |
| `Cons_Household_MWh`, `Cons_Commercial_MWh`, `Cons_Industrial_MWh` | Consumption by sector, MWh |
| `Cons_Total_MWh` | Total consumption, MWh |
| `Energy_Wasted_MWh`, `Renewable_Share_pct`, `Avg_Income_USD`, `Energy_per_capita_kWh` | Extra descriptive columns, not used by the model |
| `Deficit_Flag` | 1 if the record is in deficit |

The CSV is committed to the repo (2.8 MB) because the app reads it at startup.

## How it works

**Clustering.** KMeans with `n_clusters=3` and `random_state=42` on two features, `Cons_Total_MWh` and `Gen_Total_MWh`. It splits the 20,000 records into three groups of 8,979, 7,655 and 3,366, with centroids at about 85k, 256k and 473k MWh of consumption: small, medium and large systems.

**The regressor.** An `MLPRegressor` with hidden layers `(64, 32)` and `max_iter=500`, trained to predict `Cons_Total_MWh` from the three generation columns (`Gen_Gas_MWh`, `Gen_Coal_MWh`, `Gen_Renew_MWh`). Only generation goes in, so the model never sees the consumption columns it is predicting.

**The deficit check.** When you press the button, the prediction is compared with the sum of the three numbers you typed. If the prediction is larger, the app shows a deficit warning; otherwise it shows that generation covers demand.

**Caching.** The data load is cached with `st.cache_data` and the fitted KMeans and network with `st.cache_resource`, so training happens once per session instead of on every widget interaction. In a test run that took a rerun from about 2 seconds down to about 0.1 seconds.

## How to run

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Then open the URL Streamlit prints (usually http://localhost:8501).

To deploy for free on Streamlit Community Cloud: push the repo, go to share.streamlit.io, choose **New app**, pick the repo, branch `main`, and set the main file path to `streamlit_app.py`. The repo must be public on the free tier.

## Results

**The three clusters.** KMeans on consumption against total generation, all 20,000 records. Red crosses are the centroids.

![KMeans clusters](figures/clusters.png)

**Generation mix by city.** Total generation by source for ten of the fifty cities. Gas dominates everywhere, and the renewable band is the thinnest in all of them.

![Generation by city](figures/generation-by-city.png)

**Predicted against actual consumption.** The `(64, 32)` network on a held-out 20% of the data, R² ≈ 0.73. The trend is right; the spread at high consumption is wide.

![Neural network predictions](figures/nn-predictions.png)

These three figures come from the analysis notebook behind the app; the screenshot at the top is the app itself.

## What I'd do next

- **Train and evaluate properly inside the app.** The app fits on all 20,000 rows with no train/test split, so the number it prints comes from a model that has already seen similar rows. It is a demonstration, not a validated forecast. The held-out R² of about 0.73 in the notebook is the honest figure.
- **Cluster cities, not records.** Clusters are computed per record, and a city has hundreds of records that land in different clusters, so the badge shows the first record's cluster. Grouping by city first (mean, or latest month) would make the badge and the bar chart describe the city rather than one of its rows.
- **Make the deficit check use real data.** Right now it compares the prediction with the three values typed in the box, not with the city's actual generation for that month.
- **Try a baseline.** Gradient boosting on the same three features would show whether the network is earning its keep.
- **Add time.** `Year` and `Month` are in the data and ignored. A model that knows the month can follow seasonal demand.
- **Treat the data as a stand-in.** The states are named `StateA` to `StateE` and no source is given, so every result here describes this file, not a real grid.

## Files

```
streamlit_app.py            the app
your_file_modified.csv      the data the app reads at startup
requirements.txt            dependencies
README.md                   this file
.gitignore                  Python, Streamlit secrets and notebook checkpoints
figures/                    screenshot placeholder and result figures
```
