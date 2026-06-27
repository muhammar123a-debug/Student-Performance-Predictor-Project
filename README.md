# Student Performance Predictor

A machine learning web app that predicts student exam scores based on study habits and lifestyle factors.

## Features

- 📊 Interactive Streamlit interface
- 🎯 Real-time exam score predictions
- 📉 Visual impact analysis showing how each factor affects performance
- 🤖 Pre-trained RandomForest model

## Model Features

The model predicts exam scores based on:
- Study hours per day
- Attendance percentage
- Mental health rating
- Sleep hours
- Part-time job status

## Installation

```bash
pip install -r requirements.txt
```

## Running Locally

```bash
streamlit run app_streamlit.py
```

Then open your browser to `http://localhost:8501`

## Deployment

### Streamlit Cloud
1. Push code to GitHub
2. Connect repo to [Streamlit Cloud](https://streamlit.io/cloud)
3. Deploy with one click

### Heroku
```bash
git push heroku main
```

### Docker
```bash
docker build -t student-predictor .
docker run -p 8501:8501 student-predictor
```

## Files

- `app_streamlit.py` - Main Streamlit application
- `best_models.pkl` - Pre-trained RandomForest model
- `requirements.txt` - Python dependencies
- `README.md` - This file
