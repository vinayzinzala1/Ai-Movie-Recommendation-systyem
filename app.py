import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

movies = {
    "title": ["Batman", "Joker", "Avengers", "Iron Man"],
    "genres": [
        "action dc hero",
        "crime thriller drama",
        "superhero action marvel",
        "tech action marvel"
    ]
}

df = pd.DataFrame(movies)

vectorizer = TfidfVectorizer()
vectors = vectorizer.fit_transform(df["genres"])

similarity = cosine_similarity(vectors)

def recommend(movie):
    idx = df[df["title"] == movie].index[0]
    scores = list(enumerate(similarity[idx]))
    sorted_scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:4]

    return [df.iloc[i[0]].title for i in sorted_scores]

st.title("Movie Recommendation System")

selected = st.selectbox("Choose a movie", df["title"])

if st.button("Recommend"):
    recommendations = recommend(selected)

    for movie in recommendations:
        st.write(movie)
