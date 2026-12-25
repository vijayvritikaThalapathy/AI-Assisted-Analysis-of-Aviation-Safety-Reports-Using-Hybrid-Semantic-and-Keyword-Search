import pandas as pd
from pymongo import MongoClient

client = MongoClient("mongodb://localhost:27017/")
client_old = client["AviationDB"]["SDR"]
client_new = client["AviationDB_clean"]["SDR_clean"]

df = pd.DataFrame(list(client_old.find({}, {"_id": 0})))
print("Loaded:", df.shape)

cols_to_drop = [
    "SubmissionDate", "OperatorDesignator", "SubmitterDesignator",
    "EngineMake", "EngineModel", "EngineSerialNumber", "EngineTotalTime", "EngineTotalCycles",
    "PropellerMake", "PropellerModel", "PropellerSerialNumber", "PropellerTotalTime", "PropellerTotalCycles",
    "ComponentMake", "ComponentModel", "ComponentName", "ComponentPartNumber", "ComponentSerialNumber",
    "ComponentLocation", "ComponentTotalTime", "ComponentTotalCycles", "ComponentTimeSince", "ComponentSinceCode",
    "StructuralOther",
]

missing = [c for c in cols_to_drop if c not in df.columns]
print("Columns not found:", missing)

df = df.drop(columns=cols_to_drop, errors="ignore")
print("After dropping columns:", df.shape)
df = df.astype(object).where(df.notna(), None)
client_new.insert_many(df.to_dict(orient="records"))
print(f"Saved")