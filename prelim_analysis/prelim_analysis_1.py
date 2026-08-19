# Import necessary Python modules.
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import MinMaxScaler
import missingno as miss
from plotnine import *
import matplotlib.pyplot as plt
import geopandas
import folium
import mapclassify
import numpy as np
from geopy.geocoders import Nominatim
import warnings
from sklearn.cluster import DBSCAN
from sklearn import metrics
from sklearn.neighbors import NearestNeighbors
import plotly.express as px
from pathlib import Path

# Add additional settings to notebook.
warnings.filterwarnings("ignore")

# Resolve paths relative to the repository root so this runs from any directory.
REPO_ROOT = Path(__file__).resolve().parent.parent

##### PLOT RESULTS - EXAMPLE 1 - NON-INTERACTIVE

# Load final data.
data_final = \
(pd
 .read_csv(REPO_ROOT / "final" / "final_subawards.csv")
)

# Load map of the world.
# geopandas.datasets was removed in geopandas 1.0, so fall back to reading the
# Natural Earth low-resolution countries layer straight from the Natural Earth CDN.
NATURALEARTH_LOWRES = "https://naciscdn.org/naturalearth/110m/cultural/ne_110m_admin_0_countries.zip"

try:
    world = geopandas.read_file(geopandas.datasets.get_path("naturalearth_lowres"))
except AttributeError:
    world = geopandas.read_file(NATURALEARTH_LOWRES)

# Plot the outline of the world.
world.boundary.plot(figsize = (50, 50))

# Plot the points for each subaward.
plt.scatter(data_final["Longitude"], data_final["Latitude"])

# Render the figure.
plt.show()
