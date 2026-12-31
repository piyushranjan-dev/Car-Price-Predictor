# Car Price Predictor

A full-stack machine learning web application built with **Flask**, **scikit-learn**, and a modern responsive UI to estimate the resale value of used cars in Indian Rupees (`₹`).

**Author:** `piyushranjan-dev` (`piyushranjan2905@gmail.com`)  
**Live Deployment:** [car-price-predictor-two-fawn.vercel.app](https://car-price-predictor-two-fawn.vercel.app/)

---

## Features

- **Resale Price Prediction (`POST /predict`)**: Predicts used-car resale value from brand, model, purchase year, fuel type, and kilometres driven using a `scikit-learn` `ColumnTransformer` + `LinearRegression` pipeline.
- **Cascading Brand & Model Selection**: Dynamically filters valid models per brand and displays fuel-type hints from the dataset.
- **Comparable Market Listings**: Returns up to 4 closest historical listings from `Cleaned_Car_data.csv` alongside each valuation.
- **Validation & Safety Guards**: Validates all inputs (returning structured `400` JSON errors), formats values in Indian numbering (`₹4,16,109`), and floors negative extrapolations at `₹0`.
- **Session Comparison History**: Saves recent estimates in `sessionStorage` so you can reload and compare configurations.
- **REST Endpoints**:
  - `GET /` — Interactive web UI
  - `POST /predict` — JSON or form-data price prediction + comparable listings
  - `GET /api/models?company=<Brand>` — Model list for a brand (or full mapping)
  - `GET /health` — Health check and dataset summary

---

## Project Structure

```text
car_price_predictor/
├── app.py                     # Flask backend & validation API
├── train.py                   # Reproducible model training script
├── LinearRegressionModel.pkl  # Serialized scikit-learn pipeline
├── Cleaned_Car_data.csv       # Cleaned training & comparable listings dataset
├── requirements.txt           # Production & local Python dependencies
├── Procfile                   # WSGI entry point for deployment (gunicorn app:app)
├── static/css/style.css       # Custom dark-slate responsive UI styles
├── templates/index.html       # Frontend interface
└── tests/test_app.py          # Automated endpoint & validation unit tests
```

---

## Running Locally (VS Code / Terminal)

1. **Create & activate a virtual environment** (if not already active):
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```
3. **Start the server:**
   ```powershell
   python app.py
   ```
   Open **http://127.0.0.1:5001** in your browser. (You can override the port with `$env:PORT="5002"`.)
4. **(Optional) Retrain the model:**
   ```powershell
   python train.py
   ```
5. **Run unit tests:**
   ```powershell
   python -m unittest discover -s tests -v
   ```

---

## Deployment (Vercel)

**Live URL:** https://car-price-predictor-two-fawn.vercel.app/

The repository includes [vercel.json](vercel.json), [.vercelignore](.vercelignore), and [.python-version](.python-version) (`3.14`) for deploying directly from GitHub on **Vercel**:

1. Push your repository to GitHub (`git push -u origin main`).
2. In **Vercel → Add New... → Project**, import your GitHub repository.
3. Leave the default **Flask** settings and click **Deploy**.


