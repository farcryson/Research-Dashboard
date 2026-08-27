# Research Experiment Dashboard

A small Streamlit + FastAPI app for exploring CSV datasets, running simple machine learning experiments, and saving experiment results.

## Features

* Upload CSV files
* Basic EDA and summary statistics
* Classification and regression
* Logistic Regression
* Linear Regression
* Random Forest models
* Common evaluation metrics
* Feature importance for Random Forest
* Experiment history stored in SQLite
* Docker Compose setup

## Tech Stack

* Python
* Pandas
* Scikit-learn
* FastAPI
* Streamlit
* SQLite
* Docker

## Project Structure

```text
research-experiment-dashboard/
├── backend/
│   ├── main.py
│   ├── database.py
│   └── services/
├── frontend/
│   └── app.py
├── data/
├── tests/
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Run Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the backend:

```bash
uvicorn backend.main:app --reload
```

Start the frontend in another terminal:

```bash
streamlit run frontend/app.py
```

Open:

```text
http://localhost:8501
```

FastAPI docs:

```text
http://localhost:8000/docs
```

## Run with Docker

```bash
docker compose up --build
```

Then open:

```text
Dashboard:
http://localhost:8501

API docs:
http://localhost:8000/docs
```

The project is intentionally kept small and focused on basic tabular ML experimentation.