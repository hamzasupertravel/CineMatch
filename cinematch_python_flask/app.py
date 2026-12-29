"""
Simple Flask Web App (app.py)
Shows the movie dashboard, handles Like/Dislike buttons, and calls recommender.py.
"""
from flask import Flask, redirect, render_template, request, url_for
from recommender import SimpleMovieRecommender

app = Flask(__name__)
ai = SimpleMovieRecommender("data/movies.csv")


@app.route("/")
def home():
    q = request.args.get("q", "").strip().lower()
    region = request.args.get("region", "").strip()

    movies = ai.df.to_dict(orient="records")
    if q:
        movies = [m for m in movies if q in str(m["title"]).lower() or q in str(m["genres"]).lower()]
    if region in ("Bollywood", "Hollywood"):
        movies = [m for m in movies if m["region"] == region]

    recommendations = ai.recommend(top_k=8)
    return render_template(
        "index.html",
        movies=movies,
        recommendations=recommendations,
        liked_ids=ai.liked_ids,
        disliked_ids=ai.disliked_ids,
        q=q,
        region=region,
    )


@app.route("/movie/<int:movie_id>")
def movie_detail(movie_id: int):
    row = ai.df[ai.df["id"] == movie_id]
    if row.empty:
        return redirect(url_for("home"))
    movie = row.iloc[0].to_dict()
    similar = ai.similar_to(movie_id, top_k=6)
    return render_template("movie.html", movie=movie, similar=similar)


@app.route("/like/<int:movie_id>", methods=["POST"])
def like_movie(movie_id: int):
    ai.disliked_ids.discard(movie_id)
    ai.liked_ids.add(movie_id)
    return redirect(request.referrer or url_for("home"))


@app.route("/dislike/<int:movie_id>", methods=["POST"])
def dislike_movie(movie_id: int):
    ai.liked_ids.discard(movie_id)
    ai.disliked_ids.add(movie_id)
    return redirect(request.referrer or url_for("home"))


@app.route("/how-it-works")
def how_it_works():
    recommendations = ai.recommend(top_k=6)
    return render_template("how_it_works.html", recommendations=recommendations)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
