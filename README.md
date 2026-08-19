# nsa_map_technology_centers_summer2022

**National Security Agency Cybersecurity Collaboration Center: Identifying Centers of Technology Sectors Across the Globe**

Ryan Ripper — Summer 2022, Georgetown University

An interactive Streamlit dashboard that geocodes every U.S. federal contract subaward from calendar year 2021 and applies density-based clustering to reveal where development in a given technology sector physically concentrates around the world.

## Motivation

The NSA Cybersecurity Collaboration Center works with the Defense Industrial Base, but the DIB is large and geographically diffuse. If federal subaward money is a proxy for where work in a sector actually happens, then clustering subawardee locations should surface the real centers of gravity for that sector — useful both for outreach and for reasoning about concentration risk.

## Data

- **[USAspending](https://www.usaspending.gov/)** — all federal contract subawards for CY 2021 (the official open data source for federal spending). The raw export (`All_Contracts_Subawards_2022-04-12_H19M40S39_1.csv`) is intentionally **not** committed; see Setup.
- **[U.S. Census Bureau NAICS](https://www.census.gov/naics/?48967)** — the 2–6 digit 2022 NAICS code list, used to label each award's industry at every level of the hierarchy.
- **[Census cartographic boundary files](https://www.census.gov/geographies/mapping-files/time-series/geo/carto-boundary-file.html)** — `cb_2018_us_state_500k` state shapefile, used in the preliminary static maps. Only `.shp` and `.shx` are committed; the companion `.dbf` and `.prj` are not, so `prelim_analysis_1.py` will fail on `geopandas.read_file` until you re-download the full shapefile bundle from the Census link above.
- **[OpenStreetMap Nominatim](https://nominatim.org/)** (via `geopy`) — geocodes each distinct subawardee address to latitude/longitude.

Geocoding results are cached to `final/subawardee_locations.csv` so the Nominatim pass only has to run once.

## Method

Each subawardee is placed on the map by its geocoded address, and the dashboard clusters those coordinates using one of two density-based algorithms from scikit-learn. Both use **Haversine** distance, so clusters are formed on true great-circle distance rather than raw degrees.

**DBSCAN** (Density-Based Spatial Clustering of Applications with Noise) requires a distance hyperparameter, `epsilon` — the maximum distance between two samples for one to count as in the other's neighborhood. The dashboard helps you pick it: it computes each point's nearest-neighbor distance, sorts them, converts to kilometers, and plots the curve. `kneed`'s `KneeLocator` finds the point of maximum curvature and pre-fills that value, which you can accept or override. `min_samples` is fixed at 3.

**OPTICS** (Ordering Points To Identify the Clustering Structure) needs no distance hyperparameter — it maintains a cluster hierarchy over a variable neighborhood radius and identifies clusters automatically.

Cluster `-1` is the noise/outlier label and is excluded from the reported cluster count and from the cluster-centroid markers.

## Features

- NAICS dropdown that subsets all CY 2021 subawards by industry at any level from 2-digit sector down to 6-digit national industry (or "All")
- DBSCAN vs. OPTICS toggle
- Elbow plot with automated optimal-epsilon detection and manual override (DBSCAN path)
- Interactive Folium world map: every subawardee colored by cluster assignment, with a black centroid marker per cluster whose tooltip reports cluster label, average subaward amount, and number of subawardees
- Data loading and the expensive nearest-neighbor pass are cached with `@st.cache_data`

## Requirements

Python 3, plus `requirements.txt`:

```
streamlit          streamlit_folium   pandas
numpy              geopandas          scikit-learn
plotly             folium             mapclassify
kneed              matplotlib
```

> **Note:** `requirements.txt` covers the dashboard. The data-processing and preliminary-analysis scripts additionally import `geopy`, `missingno`, and `plotnine` — install those too if you plan to rebuild the dataset from raw:
> ```bash
> pip install geopy missingno plotnine
> ```

## Setup

```bash
git clone https://github.com/ryanripper/nsa_map_technology_centers_summer2022.git
cd nsa_map_technology_centers_summer2022
pip install -r requirements.txt
```

This repository uses **Git LFS** for its `.zip` archives (`raw/raw.zip`, `final/final.zip`). Install `git-lfs` and run `git lfs pull` if you need them.

## Usage

### Run the dashboard

The processed datasets are committed, so the dashboard runs out of the box:

```bash
streamlit run dashboard_map_technology_centers.py
```

Run it **from the repository root** — it loads `./final/final_naics.csv` and `./final/final_subawards.csv` by relative path.

Then: pick a NAICS code, pick DBSCAN or OPTICS, and (for DBSCAN) accept or adjust the suggested epsilon.

### Rebuild the data from raw

Only needed if you want to refresh with a newer USAspending export.

1. Download the CY 2021 "All Contracts Subawards" export from USAspending and place it in `raw/`.
2. Open `data_processing.py` and replace the hardcoded absolute paths (they currently point at `/Users/ryanripper/Desktop/NSA/...`) with paths valid on your machine.
3. Uncomment the `get_locations_results(...).to_csv(...)` call to run the Nominatim geocoding pass, and the two `to_csv` calls at the end that write `final/final_subawards.csv` and `final/final_naics.csv`.
4. Run `python data_processing.py`.

Geocoding thousands of distinct addresses against the public Nominatim endpoint takes a long time and is rate-limited — this is why the results are cached to CSV.

## Project structure

```
.
├── dashboard_map_technology_centers.py   # The Streamlit dashboard (main entry point)
├── data_processing.py                    # Raw USAspending → NAICS join → geocode → final CSVs
├── prelim_analysis/
│   ├── prelim_analysis_1.py              # Static matplotlib/geopandas map of subawardee locations
│   ├── prelim_analysis_2.py              # Interactive Folium map, subset by NAICS
│   ├── prelim_analysis_3.py              # DBSCAN clustering experiments
│   └── interactive_map.html              # Map output — written by BOTH _2 and _3, last run wins
├── raw/
│   ├── 2-6 digit_2022_Codes.xlsx         # Census NAICS code list
│   ├── cb_2018_us_state_500k.shp/.shx    # Census state boundaries (.dbf/.prj not committed)
│   └── raw.zip                           # (Git LFS)
├── final/
│   ├── final_subawards.csv               # Geocoded subawards with NAICS labels + WKT geometry
│   ├── final_naics.csv                   # Distinct NAICS code/title pairs present in the data
│   ├── subawardee_locations.csv          # Cached geocoding results
│   └── final.zip                         # (Git LFS)
├── requirements.txt
└── README.md
```

The raw USAspending CSV is listed in `.gitignore` and is not part of the repository.

## Tech stack

Streamlit + streamlit-folium (UI), GeoPandas and Folium (spatial data and mapping), scikit-learn (DBSCAN, OPTICS, NearestNeighbors), kneed (elbow detection), geopy/Nominatim (geocoding), Plotly (charts), pandas/NumPy.

## Author

Ryan Ripper — Georgetown University, Summer 2022
