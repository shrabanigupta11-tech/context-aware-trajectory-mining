# Context-Aware Trajectory Mining for Predictive Urban Analytics

Assignment project — Spatio-Temporal Data Mining

## Problem Statement
Standard data mining techniques fail to capture dynamic dependencies in spatio-temporal data.
This project proposes a Graph-Based Temporal Attention Model (GTAM) that fuses GPS trajectory
data with weather variables to predict urban demand recurrence.

## Proposed Model: GTAM
- Spatial graph construction over city grid zones
- Graph convolution for spatial dependency
- Temporal attention mechanism for recurrence learning
- Weather data fusion (temperature, precipitation, wind)

## Dataset
- NYC Taxi Trip Records (simulated for reproducibility)
- NOAA Weather Data — New York region (simulated)
- Original source: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page

## How to Run
```bash
pip install -r requirements.txt
python src/gtam_urban_analytics.py
```

## References
See report in /report folder.