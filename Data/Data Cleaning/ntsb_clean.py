import pandas as pd
from pymongo import MongoClient

client = MongoClient("mongodb://localhost:27017/")
client_old = client["AviationDB"]["NTSB"]
client_new = client["AviationDB_clean"]["NTSB_clean"]
df = pd.DataFrame(list(client_old.find({}, {"_id": 0})))
print("Loaded:", df.shape)

before = len(df)
df = df[df["Mode"] == "Aviation"]
print(f"Removed {before - len(df)} non-Aviation rows, {len(df)} remaining")
df = df.drop(columns=["BoardMeetingDate", "ReportNumber", "DocketOpenDate"], errors="ignore")
print("After dropping columns:", df.shape)
df = df.astype(object).where(df.notna(), None)

client_new.insert_many(df.to_dict(orient="records"))
print(f"Saved")