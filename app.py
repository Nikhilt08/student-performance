
from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import pandas as pd

app = FastAPI()

with open("model.pkl", "rb") as f:
    model = pickle.load(f)


from typing import Literal

class PredictionRequest(BaseModel):
    gender: Literal["male", "female"]
    race_ethnicity: Literal["group A","group B","group C","group D","group E"]
    lunch: Literal["standard","free/reduced"]
    test_preparation_course: Literal["completed","none"]
    parental_level_of_education: Literal[
        "some high school",
        "high school",
        "some college",
        "associate's degree",
        "bachelor's degree",
        "master's degree"
    ]
    reading_score: float
    writing_score: float

@app.get("/")
def home():
    return {"message": "Student performence API is Running"}


@app.post("/predict")
def predict_math_score(request: PredictionRequest):

    prep_lunch = request.test_preparation_course + "_" + request.lunch
    parent_edu_rank = {
        "some high school": 1,
        "high school": 2,
        "some college": 3,
        "associate's degree": 4,
        "bachelor's degree": 5,
        "master's degree": 6,
    }[request.parental_level_of_education]

    input_data = pd.DataFrame([{
        "gender": request.gender,
        "race/ethnicity": request.race_ethnicity,
        "parent_edu_rank": parent_edu_rank,
        "lunch": request.lunch,
        "test preparation course": request.test_preparation_course,
        "prep_lunch": prep_lunch,
        "reading score": request.reading_score,
        "writing score": request.writing_score
    }])

    prediction = model.predict(input_data)

    return {"prediction_math_score": float(prediction[0])}
