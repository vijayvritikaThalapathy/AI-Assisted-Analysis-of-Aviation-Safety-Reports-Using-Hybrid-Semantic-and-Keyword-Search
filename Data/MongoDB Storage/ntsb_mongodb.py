import json
from pymongo import MongoClient

with open(r"C:\\Users\\Vijay\\Desktop\\NCI\\PAI - Jaswinder\\PAI_Project\\Backend\\Data\\Datasets\\Dataset2\\carol_investigations_data.json", encoding="utf-8") as file:
    data = json.load(file)

client = MongoClient("mongodb://localhost:27017/")
collection = client["AviationDB"]["NTSB"]

collection.insert_many(data)
print(f"Inserted documents")