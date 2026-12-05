# AirCast AI — Streamlit project

This folder contains a starter application for the AirCast AI Mumbai PM2.5 forecasting project.

## What the app currently does

- Accepts the XKDR historical wide-format CSV (`AirCastAI_wide_data.csv`).
- Shows a daily PM2.5 overview and lets the user select a historical forecast origin.
- Builds a 24-hour input window using the seven model features: `PM2.5`, `PM10`, `NO2`, `CO`, `Ozone`, `RH`, `AT`.
- Connects to OpenAQ location `6956` (Powai, Mumbai) using the sensor IDs checked during setup.
- Displays each OpenAQ feature's latest value, unit, timestamp, age and count of hourly readings in the forecast input window.
- Shows a best-effort five-horizon forecast (+1, +3, +6, +12 and +24 hours).
- Warns when OpenAQ readings are stale, partial or unavailable.

## Important: neural model versus fallback

The app is designed to load a trained multi-horizon GRU or MLP from the `models/` folder. Those final trained files have not been included in this starter package because the final training/export step must be completed first.

Until the model files are added, the app deliberately uses a **persistence baseline**: it repeats the latest PM2.5 observation for all forecast horizons. The app labels this as a baseline; it does not pretend it is a trained neural-network prediction.

## 1. Run the app on your computer (optional)

Install Python 3.11 or 3.12 if possible. The easiest Windows option is to double-click `RUN_APP_WINDOWS.bat`. It creates a virtual environment, installs the required packages and launches the app. The first install may take longer because PyTorch is included.

Alternatively, open Command Prompt in this project folder and run:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Install packages:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Start Streamlit:

```bash
streamlit run app.py
```

A browser tab should open with the AirCast AI dashboard.

## 2. Create a GitHub repository

1. Sign in at https://github.com/.
2. Click **New repository**.
3. Name it `AirCast-AI` (or another name you prefer).
4. Choose Public or Private. A private repository is fine if you grant Streamlit Community Cloud access to it.
5. Click **Create repository**.
6. On the new repository page, choose **Add file → Upload files**.
7. Upload the contents of this project folder. Upload `app.py`, `requirements.txt`, `.gitignore`, `README.md`, the `.streamlit` folder and the `models` folder. Do not upload your OpenAQ key, raw data CSV, virtual environment or other private files.
8. Click **Commit changes**.

The repository's main page should show `app.py` and `requirements.txt` at the top level. Do not put `app.py` inside another nested folder unless you also change the app path during deployment. The `.gitignore` file prevents local CSV datasets and backups from being uploaded, while allowing you to add the final model artefacts to `models/` later.

## 3. Connect GitHub to Streamlit Community Cloud

1. Open https://share.streamlit.io/.
2. Choose **Continue with GitHub**.
3. Authorise Streamlit to access your GitHub account/repository.
4. In Streamlit Community Cloud, select **Create app** → **Yup, I have an app**.
5. Choose the `AirCast-AI` repository, the `main` branch and `app.py` as the main file path.
6. Select **Deploy**.

Streamlit Community Cloud installs the packages from `requirements.txt` and starts `app.py`.

## 4. Add your OpenAQ API key securely

After the app is created:

1. Open the app's **Settings** menu in Streamlit Community Cloud.
2. Open **Secrets**.
3. Paste the following, replacing the value with your own key:

```toml
OPENAQ_API_KEY = "your_actual_openaq_api_key"
```

4. Save the secrets and reboot/restart the app if needed.

When running locally, you can enter the API key in the password field shown on the OpenAQ tab. You can also create `.streamlit/secrets.toml` locally with the same TOML content; that file is ignored by Git.

**Never paste your API key into `app.py`, `README.md`, or a public GitHub repository.**

## 5. How to use the app

### Historical CSV

1. Open **Historical CSV**.
2. Upload `AirCastAI_wide_data.csv`.
3. Select the date and forecast-origin hour.
4. Review the 24-hour input window and missing-value audit.
5. Review the five forecast horizons.

### OpenAQ live data

1. Open **OpenAQ live data**.
2. The app reads `OPENAQ_API_KEY` from Streamlit Secrets.
3. Review each sensor's latest reading, age, unit and number of actual readings in the 24-hour input window.
4. Review the forecast and any data-quality warning.

The live forecast is labelled best-effort. When a sensor has a stale value, the app can carry that latest known value forward. When no value exists, the feature is marked unavailable or is filled from the trained feature scaler's median when that model artefact exists.

## 6. Add the final trained model later

Create this folder structure in the GitHub repository:

```text
models/
    model_state_dict.pth
    feature_scaler.pkl
    target_scaler.pkl
    metadata.json
```

The `metadata.json` file must look like this for the GRU architecture used by the app:

```json
{
  "model_type": "gru",
  "sequence_length": 24,
  "features": ["PM2.5", "PM10", "NO2", "CO", "Ozone", "RH", "AT"],
  "horizons": [1, 3, 6, 12, 24],
  "hidden_size": 64,
  "num_layers": 1,
  "dropout": 0.2
}
```

The model state dictionary must come from the `MultiHorizonGRU` architecture in `app.py` (`self.gru` followed by `self.fc` containing Linear(64,32), ReLU, Dropout, Linear(32,5)). The training notebook's architecture must match exactly when saving `model_state_dict.pth`. See `MODEL_EXPORT_GUIDE.md` for the Colab export cell.

The scalers must be the fitted seven-feature `feature_scaler` and one-target `target_scaler` used to train the model. Do not use the older single-horizon scalers with this five-horizon model.

The current OpenAQ sensors report CO and NO2 in ppb while the XKDR training source may use different units. The model's cross-source forecast should therefore be treated as experimental until you validate and harmonise the units and station differences. The app keeps this warning visible.

## 7. Updating the app

When you change `app.py` or `requirements.txt`, upload/commit the changed files to GitHub. Streamlit Community Cloud watches the connected repository and updates the deployed app after a commit. If packages changed, Community Cloud reinstalls dependencies.

## Official setup documentation

- Streamlit Community Cloud quickstart: https://docs.streamlit.io/deploy/streamlit-community-cloud/get-started/quickstart
- Deploy an app: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy
- Streamlit secrets: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management
- OpenAQ hourly sensor data: https://docs.openaq.org/api/operations/sensor_hourly_measurements_get_v3_sensors__sensors_id__hours_get
