# from fastapi import FastAPI
# import pickle

# app = FastAPI()

# movies = pickle.load(open('movies.pkl','rb'))
# similarity = pickle.load(open('similarity.pkl','rb'))
# model = pickle.load(open('model.pkl','rb'))
# vectors = pickle.load(open('vectors.pkl','rb'))

# def recommend(movie):
#     movie = movie.lower()

#     matches = movies[movies['title'].str.lower() == movie]

#     if matches.empty:
#         return []

#     index = matches.index[0]

#     distances = list(enumerate(similarity[index]))
#     movies_list = sorted(distances, reverse=True, key=lambda x: x[1])[1:10]

#     results = []

#     for i in movies_list[:5]:
#         idx = i[0]

#         results.append({
#             "title": movies.iloc[idx]['title'],
#             "rating": float(movies.iloc[idx]['vote_average']),
#             "movie_id": int(movies.iloc[idx]['movie_id'])
#         })

#     return results


# @app.get("/")
# def home():
#     return {"message": "API Running 🚀"}


# @app.get("/recommend/{movie}")
# def get_recommend(movie: str):
#     results = recommend(movie)

#     if not results:
#         return {"error": "Movie not found"}

#     return {"results": results}


from fastapi import FastAPI
import pickle

app = FastAPI()

movies = pickle.load(open('movies.pkl','rb'))
similarity = pickle.load(open('similarity.pkl','rb'))
model = pickle.load(open('model.pkl','rb'))
vectors = pickle.load(open('vectors.pkl','rb'))

def recommend(movie):
    movie = movie.lower()
    matches = movies[movies['title'].str.lower() == movie]

    if matches.empty:
        return []

    index = matches.index[0]

    distances = list(enumerate(similarity[index]))

    scored_movies = []

    for i in distances:
        idx = i[0]
        sim_score = i[1]

        # ML probability (not just 0/1)
        ml_score = model.predict_proba([vectors[idx]])[0][1]

        final_score = (sim_score * 0.8) + (ml_score * 0.2)

        scored_movies.append((idx, final_score))

    # sort by final score
    scored_movies = sorted(scored_movies, key=lambda x: x[1], reverse=True)[1:10]

    results = []

    for i in scored_movies[:5]:
        idx = i[0]

        results.append({
            "title": movies.iloc[idx]['title'],
            "rating": float(movies.iloc[idx]['vote_average']),
            "movie_id": int(movies.iloc[idx]['movie_id'])
        })

    return results


@app.get("/recommend/{movie}")
def get_recommend(movie: str):
    results = recommend(movie)

    if not results:
        return {"error": "Movie not found"}

    return {"results": results}