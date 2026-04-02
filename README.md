# CNN Image Classification - CIFAR-10

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![Task](https://img.shields.io/badge/Task-CNN%20Image%20Classification-blue)

CIFAR-10 CNN project with Grad-CAM explainability.

## Clone and Setup

```bash
git clone <your-repo-url>
cd Deep-learning/CNN\ Image\ Classification
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run Order

1. `notebooks/01_eda.ipynb`
2. `notebooks/02_model_train.ipynb`
3. `notebooks/03_evaluation_gradcam.ipynb`
4. `streamlit run app.py`

## Deployment Rule

- `app.py` does **inference only**.
- Training happens in notebooks and saved artifacts are loaded at runtime.

## Saved Artifacts

- `models/model.pkl`
- `data/processed/training_history.json`
- `data/processed/class_names.json`
- `data/processed/metrics.json`
- charts in `charts/`
