id,suggestion
1,Management should improve communication between teams
2,The office cafeteria food
import pandas as pd
import re

df = pd.read_csv("employee_suggestions.csv")

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text

df["clean_suggestion"] = df["suggestion"].apply(clean_text)
print(df.head())
 quality is very poor
3,I really like the flexible working hours
4,Salary increments should be more transparent

from sklearn.feature_extraction.text import CountVectorizer

vectorizer = CountVectorizer(stop_words="english", max_features=10)
X = vectorizer.fit_transform(df["clean_suggestion"])

keywords = vectorizer.get_feature_names_out()
print("Top Keywords:", keywords)

import matplotlib.pyplot as plt

df["sentiment"].value_counts().plot(kind="bar", title="Employee Sentiment Analysis")
plt.show()
