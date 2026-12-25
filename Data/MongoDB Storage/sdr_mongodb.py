import pandas as pd
from pymongo import MongoClient

df = pd.read_csv(r"C:\\Users\\Vijay\\Desktop\\NCI\\PAI - Jaswinder\\PAI_Project\\Backend\\Data\\Datasets\\Dataset3\\SDR-2025.csv", low_memory=False)
print("Loaded:", df.shape)                              
print("NaN before:", df.isna().sum().sum())             
df["DifficultyDate"] = pd.to_datetime(df["DifficultyDate"], format="%m/%d/%Y")
df["SubmissionDate"] = pd.to_datetime(df["SubmissionDate"], format="ISO8601", utc=True)
df = df.astype(object).where(df.notna(), None)
print("NaN after:", df.isna().sum().sum())              
client = MongoClient("mongodb://localhost:27017/")
client_new = client["AviationDB"]["SDR"]
client_new.insert_many(df.to_dict(orient="records")) 
print(f"Saved")