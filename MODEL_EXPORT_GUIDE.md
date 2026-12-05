# Export the trained multi-horizon model for AirCast AI

Do this after the final training notebook has trained and evaluated the chosen model. Do not export the older single-horizon model for this application.

## Expected model

The app's default neural architecture is a one-layer GRU:

- Input shape: `(batch, 24, 7)`
- GRU hidden size: `64`
- One GRU layer
- Forecast head: `Linear(64, 32) -> ReLU -> Dropout(0.2) -> Linear(32, 5)`
- Output shape: `(batch, 5)`
- Horizons: `[1, 3, 6, 12, 24]`

The final training notebook must use the exact same architecture/state-dictionary key names as `MultiHorizonGRU` in `app.py` (`self.gru` and `self.fc`). If your trained class differs, do not simply rename the files; adapt the app's model class to the notebook's exact architecture.

## Export cell for Google Colab

In the final training notebook, after the final model is trained and you have the fitted `feature_scaler` and `target_scaler`, run the following cell. Change `final_model` to the variable name of your trained PyTorch model if needed.

```python
from pathlib import Path
import json
import joblib
import torch

MODEL_DIR = Path("/content/drive/MyDrive/AirCastAI/final_model_export")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

final_model.eval()
torch.save(
    final_model.state_dict(),
    MODEL_DIR / "model_state_dict.pth"
)

joblib.dump(
    feature_scaler,
    MODEL_DIR / "feature_scaler.pkl"
)
joblib.dump(
    target_scaler,
    MODEL_DIR / "target_scaler.pkl"
)

metadata = {
    "model_type": "gru",
    "sequence_length": 24,
    "features": ["PM2.5", "PM10", "NO2", "CO", "Ozone", "RH", "AT"],
    "horizons": [1, 3, 6, 12, 24],
    "hidden_size": 64,
    "num_layers": 1,
    "dropout": 0.2
}

with open(MODEL_DIR / "metadata.json", "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2)

print("Saved model artefacts to:", MODEL_DIR)
```

Download these four files from Google Drive and put them in the app's `models/` folder:

- `model_state_dict.pth`
- `feature_scaler.pkl`
- `target_scaler.pkl`
- `metadata.json`

Then upload/commit the four files to the GitHub repository. The `.gitignore` file is configured to allow these four model artefacts inside `models/` while ignoring raw datasets and local backups.

**Do not upload the previous single-horizon scaler files.** They were fitted for a different output/task and will not match the five-horizon model.
