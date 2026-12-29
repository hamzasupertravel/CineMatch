# CineMatch — Simple AI Movie Recommendation System

## Structure (2 Parts)
1. **Flask Frontend (`app.py`, `templates/`, `static/`)**: Displays movies and forwards Like/Dislike clicks.
2. **AI Engine (`recommender.py`)**: Uses 3 simple algorithms:
   - **Linear Regression** (Supervised ML) — predicts a rating out of 10 from movie details.
   - **K-Means Clustering** (Unsupervised ML) — automatically sorts movies into 4 similar groups.
   - **Simple Neural Network** (Deep Learning, PyTorch) — predicts a match percentage from your likes/dislikes.

## Run Locally
```bash
pip install -r requirements.txt
python app.py
```
Open `http://localhost:5000`
