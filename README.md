# NYC Taxi Trip Duration Prediction

A machine learning project to predict taxi trip duration in New York City using Ridge Regression with polynomial features.

## Overview

This project implements a baseline model for predicting NYC taxi trip durations. The model uses feature engineering to extract meaningful patterns from trip data and applies Ridge Regression with polynomial features for prediction.

## Features

### Feature Engineering
- **Distance Metrics**: 
  - Euclidean distance
  - Manhattan distance
  - Haversine distance (great-circle distance)
- **Direction Features**:
  - Bearing angle calculation
  - Sin and cosine of direction
- **Temporal Features**:
  - Hour, day of week, day of year, month
  - Time buckets (morning, midday, evening, late night)
  - Weekend indicator
  - Friday evening indicator
- **Data Cleaning**:
  - Passenger count clipping (0-6)
  - Trip duration outlier removal (5th-99th percentile)
  - Geographic boundary filtering (NYC area)

### Model Architecture
- **Preprocessing**: 
  - One-Hot Encoding for categorical features
  - Standard Scaling for numeric features
- **Polynomial Features**: Degree 2 polynomial transformation
- **Model**: Ridge Regression with alpha=1

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd NYCTTripDuration
```

2. Install required packages:
```bash
pip install -r requirements.txt
```

## Usage

1. Ensure your data files are in the `data/` directory:
   - `train.csv`
   - `val.csv`
   - `test.csv`

2. Run the baseline model:
```bash
python BaselineModel.py
```

## Data Format

The CSV files should contain the following columns:
- `id`: Trip identifier
- `pickup_datetime`: Timestamp of pickup
- `pickup_latitude`: Pickup latitude
- `pickup_longitude`: Pickup longitude
- `dropoff_latitude`: Dropoff latitude
- `dropoff_longitude`: Dropoff longitude
- `passenger_count`: Number of passengers
- `store_and_fwd_flag`: Store and forward flag
- `trip_duration`: Target variable (trip duration in seconds)

## Model Performance

Based on the baseline model results:

- **Train RMSE**: 315.18 seconds
- **Train R² Score**: 0.7360
- **Validation R² Score**: 0.7349
- **Test RMSE**: 316.74 seconds
- **Test R² Score**: 0.7371

## Project Structure

```
NYCTTripDuration/
├── BaselineModel.py      # Main model implementation
├── data/                 # Data directory
│   ├── train.csv
│   ├── val.csv
│   └── test.csv
├── requirements.txt      # Python dependencies
├── .gitignore           # Git ignore rules
└── README.md            # This file
```

## Dependencies

- numpy
- pandas
- scikit-learn


## Author

[ Maher Mohamed / Mail: mahermohamed800@gmail.com ]
