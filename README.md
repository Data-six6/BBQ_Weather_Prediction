# European Weather Prediction — Data Analytics & ML Project

Classification pipeline predicting BBQ-suitable weather (Basel) using the
European Climate Assessment & Dataset (2000–2010).

## Project Structure

```
weather-project/
├── data/
│   ├── weather_prediction_dataset.csv       # raw features (18 cities)
│   ├── weather_prediction_bbq_labels.csv    # raw BBQ_weather labels
│   └── weather_clean.csv                    # (added in cleaning step)
│
├── preprocessing/
│   ├── eda.ipynb                # exploratory data analysis
│   └── cleaning.ipynb           # (next step)
│
├── analysis/
│   └── business_logic.ipynb     # (next step)
│
├── model/
│   ├── logistic_regression.ipynb  # (next step)
│   └── random_forest.ipynb        # (next step)
│
└── README.md
```

## Workflow

```
CSV → Merge (DATE) → EDA → Cleaning → Analysis → ML Models
```

## Target

`BASEL_BBQ_weather` (True/False) — binary classification.
