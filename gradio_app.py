"""
Gradio demo — Basel BBQ Weather Predictor (Random Forest)

Loads weather_clean.csv, trains the same Random Forest model from
model/random_forest.ipynb, and serves a live prediction UI.
"""

import os
import pandas as pd
import gradio as gr
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# ---------- 1. Load & prep data (same steps as random_forest.ipynb) ----------
# Works whether this script is run from the project root or from model/
_here = os.path.dirname(os.path.abspath(__file__))
_csv_path = os.path.join(_here, "data", "weather_clean.csv")
data = pd.read_csv(_csv_path)
data["DATE"] = pd.to_datetime(data["DATE"])

df = data.drop(columns=["DATE"])
df = pd.get_dummies(df, columns=["season"], drop_first=True)

X = df.drop(columns=["BASEL_BBQ_weather"])
y = df["BASEL_BBQ_weather"]

FEATURE_COLUMNS = list(X.columns)  # includes season_* dummy columns

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------- 2. Train the model ----------
model = RandomForestClassifier(
    n_estimators=200, max_depth=8, class_weight="balanced",
    random_state=42, n_jobs=-1
)
model.fit(X_train, y_train)


def month_to_season(m):
    if m in [12, 1, 2]:
        return "winter"
    elif m in [3, 4, 5]:
        return "spring"
    elif m in [6, 7, 8]:
        return "summer"
    else:
        return "autumn"


# ---------- 3. Prediction function ----------
def predict_bbq(month, cloud_cover, humidity, pressure, global_radiation,
                 precipitation, sunshine, temp_mean):
    season = month_to_season(int(month))

    row = {
        "MONTH": int(month),
        "BASEL_cloud_cover": cloud_cover,
        "BASEL_humidity": humidity,
        "BASEL_pressure": pressure,
        "BASEL_global_radiation": global_radiation,
        "BASEL_precipitation": precipitation,
        "BASEL_sunshine": sunshine,
        "BASEL_temp_mean": temp_mean,
    }

    # add season dummy columns, matching training-time encoding
    for col in FEATURE_COLUMNS:
        if col.startswith("season_"):
            row[col] = 1 if col == f"season_{season}" else 0

    input_df = pd.DataFrame([row])[FEATURE_COLUMNS]  # keep exact column order

    pred = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0][1]

    if pred == 1:
        label = f"✅ BBQ Weather! ({proba*100:.1f}% confidence)"
    else:
        label = f"❌ Not BBQ Weather ({(1-proba)*100:.1f}% confidence)"

    return label


# ---------- 4. Gradio UI ----------
with gr.Blocks(title="Basel BBQ Weather Predictor") as demo:
    gr.Markdown(
        """
        # 🍖 Basel BBQ Weather Predictor
        Enter weather conditions and the Random Forest model will predict
        whether it's good BBQ weather. Trained on 2000–2010 Basel weather data
        (98.2% accuracy, 99.9% ROC AUC on held-out test data).
        """
    )

    with gr.Row():
        with gr.Column():
            month = gr.Slider(1, 12, value=7, step=1, label="Month")
            temp_mean = gr.Slider(-10, 30, value=22, step=0.5, label="Mean Temperature (°C)")
            sunshine = gr.Slider(0, 15.5, value=10, step=0.1, label="Sunshine (hours)")
            cloud_cover = gr.Slider(0, 8, value=2, step=1, label="Cloud Cover (0=clear, 8=overcast)")
        with gr.Column():
            humidity = gr.Slider(0.3, 1.0, value=0.6, step=0.01, label="Humidity (fraction)")
            precipitation = gr.Slider(0, 8, value=0, step=0.1, label="Precipitation (mm)")
            pressure = gr.Slider(0.98, 1.05, value=1.02, step=0.001, label="Pressure (atm)")
            global_radiation = gr.Slider(0, 3.6, value=2.0, step=0.05, label="Global Radiation")

    predict_btn = gr.Button("Predict BBQ Weather", variant="primary")
    output = gr.Textbox(label="Prediction", interactive=False)

    predict_btn.click(
        fn=predict_bbq,
        inputs=[month, cloud_cover, humidity, pressure, global_radiation,
                precipitation, sunshine, temp_mean],
        outputs=output,
    )

    gr.Examples(
        examples=[
            [7, 1, 0.55, 1.02, 2.8, 0.0, 12.0, 26.0],   # sunny summer day
            [1, 7, 0.85, 1.00, 0.3, 4.0, 1.0, -2.0],    # cold rainy winter day
            [4, 4, 0.70, 1.01, 1.5, 0.5, 6.0, 15.0],    # mild spring day
        ],
        inputs=[month, cloud_cover, humidity, pressure, global_radiation,
                precipitation, sunshine, temp_mean],
    )

if __name__ == "__main__":
    demo.launch()