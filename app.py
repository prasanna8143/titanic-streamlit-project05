import os
import joblib
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢")

@st.cache_resource
def load_model():
    model_path = "titanic_model_v2.joblib"
    if not os.path.exists(model_path):
        df = sns.load_dataset("titanic")
        features = ["pclass", "sex", "age", "sibsp", "parch", "fare"]
        df = df[features + ["survived"]].dropna()
        df["sex"] = df["sex"].map({"male": 0, "female": 1})
        X = df[features]
        y = df["survived"]
        X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)
        clf = DecisionTreeClassifier(max_depth=4, random_state=42)
        clf.fit(X_train, y_train)
        joblib.dump(clf, model_path)
    return joblib.load(model_path)

model = load_model()

st.title("🚢 Titanic Survival Predictor")
st.write("Adjust passenger details below to see real-time survival prediction.")

pclass = st.selectbox("Passenger Class (1 = First, 2 = Second, 3 = Third)", [1, 2, 3], index=2)
sex_label = st.radio("Sex", ["Male", "Female"], horizontal=True)
age = st.slider("Age", min_value=1, max_value=80, value=28)
sibsp = st.slider("Siblings / Spouses Aboard (sibsp)", min_value=0, max_value=8, value=0)
parch = st.slider("Parents / Children Aboard (parch)", min_value=0, max_value=6, value=0)
fare = st.slider("Ticket Fare ($)", min_value=0.0, max_value=500.0, value=32.0, step=1.0)

sex = 0 if sex_label == "Male" else 1
input_df = pd.DataFrame(
    [[pclass, sex, age, sibsp, parch, fare]],
    columns=["pclass", "sex", "age", "sibsp", "parch", "fare"]
)

st.subheader("Prediction Result")
prediction = model.predict(input_df)[0]
probability = model.predict_proba(input_df)[0][1]

if prediction == 1:
    st.success(f"**Survived** (Survival Probability: {probability:.1%})")
else:
    st.error(f"**Did Not Survive** (Survival Probability: {probability:.1%})")
