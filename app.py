import streamlit as st
import requests
import pickle

st.title("🎬 Movie Recommendation System")

API_URL = "http://127.0.0.1:8000"

# Load movie list
movies = pickle.load(open('movies.pkl','rb'))
movie_list = movies['title'].values

selected_movie = st.selectbox("Select a movie", movie_list)

def fetch_poster(movie_id):
    api_key = "ba7e043e9671a13e5e8ebff47a77e47b"
    url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={api_key}"

    try:
        data = requests.get(url).json()
        poster = data.get("poster_path")
        if poster:
            return "https://image.tmdb.org/t/p/w500/" + poster
    except:
        pass

    return "https://via.placeholder.com/300x450"


if st.button("Recommend"):

    try:
        res = requests.get(f"{API_URL}/recommend/{selected_movie}").json()

        if "results" in res:
            cols = st.columns(5)

            for i, item in enumerate(res["results"]):
                with cols[i]:
                    st.image(fetch_poster(item["movie_id"]))
                    st.write(item["title"])
                    st.write(f"⭐ {item['rating']}")
        else:
            st.error("Movie not found")

    except:
        st.error("API not running! Start FastAPI first.")