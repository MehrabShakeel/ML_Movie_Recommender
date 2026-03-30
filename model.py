
import numpy as np
import pandas as pd
import ast
import pickle

# =========================
# LOAD DATA
# =========================
credits = pd.read_csv('tmdb_5000_credits.csv')
movies = pd.read_csv('tmdb_5000_movies.csv')

movies = movies.merge(credits, on='title')
movies = movies[['movie_id','title','overview','genres','keywords','cast','crew','vote_average']]
movies.dropna(inplace=True)

# =========================
# PREPROCESSING
# =========================
def convert(text):
    L = []
    for i in ast.literal_eval(text):
        L.append(i['name'])
    return L

movies['genres'] = movies['genres'].apply(convert)
movies['keywords'] = movies['keywords'].apply(convert)

movies['cast'] = movies['cast'].apply(convert).apply(lambda x: x[:3])

def fetch_director(text):
    L = []
    for i in ast.literal_eval(text):
        if i['job'] == 'Director':
            L.append(i['name'])
    return L

movies['crew'] = movies['crew'].apply(fetch_director)

movies['overview'] = movies['overview'].apply(lambda x: x.split())

def collapse(L):
    return [i.replace(" ", "") for i in L]

for col in ['genres','keywords','cast','crew']:
    movies[col] = movies[col].apply(collapse)

# =========================
# TAGS (IMPROVED)
# =========================
movies['tags'] = movies['overview'] + movies['genres'] + movies['keywords'] + movies['cast'] + movies['crew']

new_df = movies[['movie_id','title','tags','vote_average']].copy()
new_df['tags'] = new_df['tags'].apply(lambda x: " ".join(x).lower())

# =========================
# TF-IDF VECTORIZATION 🔥
# =========================
from sklearn.feature_extraction.text import TfidfVectorizer

tfidf = TfidfVectorizer(
    max_features=10000,
    stop_words='english',
    ngram_range=(1,2)
)

vectors = tfidf.fit_transform(new_df['tags']).toarray()

# =========================
# SIMILARITY
# =========================
from sklearn.metrics.pairwise import cosine_similarity
similarity = cosine_similarity(vectors)

# =========================
# ML MODEL 
# =========================
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

new_df['like'] = new_df['vote_average'].apply(lambda x: 1 if x >= 6.5 else 0)

X_train, X_test, y_train, y_test = train_test_split(
    vectors, new_df['like'], test_size=0.2, stratify=new_df['like'], random_state=42
)

model = LogisticRegression(max_iter=1000, class_weight='balanced')
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred)*100)

# =========================
# SAVE FILES
# =========================
pickle.dump(new_df, open('movies.pkl','wb'))
pickle.dump(similarity, open('similarity.pkl','wb'))
pickle.dump(model, open('model.pkl','wb'))
pickle.dump(vectors, open('vectors.pkl','wb'))

print(" Model is Ready")