import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
df=pd.read_csv(r"C:\Users\DELL\Downloads\StudentsPerformance_3_lyst1729690388778 (1).csv")


df["parent_edu_rank"] = df["parental level of education"].map({
    "some high school":1,
    "high school":2,
    "some college":3,
    "associate's degree":4,
    "bachelor's degree":5,
    "master's degree":6
})
df["prep_lunch"] = df["test preparation course"] + "_" + df["lunch"]
X = df.drop(["math score", "parental level of education"], axis=1)
y=df["math score"]
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
categorical_columns = [
    "gender",
    "race/ethnicity",
    "lunch",
    "test preparation course",
    "prep_lunch"
]

numerical_cols = ["reading score",
    "writing score",
    
    "parent_edu_rank"]
preprocessor=ColumnTransformer([("Cat",OneHotEncoder(handle_unknown="ignore"),categorical_columns),("num","passthrough",numerical_cols)])
model_pipeline=Pipeline([("preprocessor",preprocessor),("model",LinearRegression())])

model_pipeline.fit(X_train,y_train)
y_pred=model_pipeline.predict(X_test)
print(r2_score(y_test,y_pred))
import pickle

with open("model.pkl", "wb") as f:
    pickle.dump(model_pipeline, f)
df

