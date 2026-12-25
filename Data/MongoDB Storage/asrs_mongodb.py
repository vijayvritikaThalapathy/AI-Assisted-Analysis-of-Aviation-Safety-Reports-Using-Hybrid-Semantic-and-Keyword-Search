import re
import pandas as pd
from pymongo import MongoClient

df = pd.read_parquet(r"C:\\Users\\Vijay\\Desktop\\NCI\\PAI - Jaswinder\\PAI_Project\\Backend\\Data\\Datasets\\Dataset1\\Raw unclean version\\ASRS-raw-dataset-aviation-safety.parquet")
def clean(name):
    name = re.sub(r"[.\s/():\-]", "_", str(name))
    name = re.sub(r"_+", "_", name)
    return name.strip("_")

df.columns = [clean(c) for c in df.columns]
for col in df.columns:
    if isinstance(df[col].dtype, pd.PeriodDtype):
        df[col] = df[col].dt.strftime("%Y-%m")


df = df.astype(object).where(df.notna(), None)
client = MongoClient("mongodb://localhost:27017/")
collection = client["AviationDB"]["ASRS"]
data = df.to_dict(orient="records")
collection.insert_many(data)

print(f"Data inserted successfully!")


