import pandas as pd
from pymongo import MongoClient

client = MongoClient("mongodb://localhost:27017/")
db = client["AviationDB"]
collection = db["ASRS"]

df = pd.DataFrame(list(collection.find({}, {"_id": 0})))
print("Before:", df.shape)

cols_to_drop = [
    "Place_6_Latitude_Longitude_UAS", "Aircraft_1_22_Airspace_Authorization_Provider_UAS",
    "Aircraft_1_23_Operating_Under_Waivers_Exemptions_Authorizations_UAS", "Aircraft_1_24_Waivers_Exemptions_Authorizations_UAS",
    "Aircraft_1_25_Airworthiness_Certification_UAS", "Aircraft_1_26_Weight_Category_UAS", "Aircraft_1_27_Configuration_UAS",
    "Aircraft_1_28_Flight_Operated_As_UAS", "Aircraft_1_29_Flight_Operated_with_Visual_Observer_UAS",
    "Aircraft_1_30_Control_Mode_UAS", "Aircraft_1_31_Flying_In_Near_Over_UAS",
    "Aircraft_1_32_Passenger_Capable_UAS", "Aircraft_1_33_Type_UAS", "Aircraft_1_34_Number_of_UAS_Being_Controlled_UAS",
    "Aircraft_2_22_Airspace_Authorization_Provider_UAS", "Aircraft_2_23_Operating_Under_Waivers_Exemptions_Authorizations_UAS",
    "Aircraft_2_24_Waivers_Exemptions_Authorizations_UAS", "Aircraft_2_25_Airworthiness_Certification_UAS",
    "Aircraft_2_26_Weight_Category_UAS", "Aircraft_2_27_Configuration_UAS", "Aircraft_2_28_Flight_Operated_As_UAS",
    "Aircraft_2_29_Flight_Operated_with_Visual_Observer_UAS", "Aircraft_2_30_Control_Mode_UAS", "Aircraft_2_31_Flying_In_Near_Over_UAS",
    "Aircraft_2_32_Passenger_Capable_UAS", "Aircraft_2_33_Type_UAS", "Aircraft_2_34_Number_of_UAS_Being_Controlled_UAS",
    "Person_1_9_UAS_Communication_Breakdown", "Person_2_9_UAS_Communication_Breakdown", "Unnamed_125",
    "Aircraft_2_3_Aircraft_Zone", "Aircraft_2_13_Maintenance_Status_Records_Complete",
    "Aircraft_2_19_Number_Of_Seats_Number", "Aircraft_2_21_Crew_Size_Flight_Attendant_Number_Of_Crew",
    "Year", "Month", "YearMonth", "Aircraft_1_3_Aircraft_Zone", "Aircraft_2_12_Maintenance_Status_Maintenance_Deferred",
    "Aircraft_2_14_Maintenance_Status_Released_For_Service", "Aircraft_2_15_Maintenance_Status_Required_Correct_Doc_On_Board",
    "Aircraft_2_16_Maintenance_Status_Maintenance_Type", "Aircraft_2_17_Maintenance_Status_Maintenance_Items_Involved",
    "Aircraft_2_18_Cabin_Lighting", "Aircraft_2_20_Passengers_On_Board_Number", "Person_1_10_ASRS_Report_Number_Accession_Number",
    "Person_2_10_ASRS_Report_Number_Accession_Number", "Place_2_Relative_Position_Angle_Radial",
    "Place_3_Relative_Position_Distance_Nautical_Miles", "Aircraft_1_8_Nav_In_Use", "Aircraft_2_8_Nav_In_Use",
    "Aircraft_1_10_Route_In_Use", "Aircraft_2_10_Route_In_Use", "Aircraft_1_18_Cabin_Lighting", "Aircraft_1_19_Number_Of_Seats_Number",
    "Aircraft_1_20_Passengers_On_Board_Number", "Aircraft_1_21_Crew_Size_Flight_Attendant_Number_Of_Crew",
    "Environment_2_Work_Environment_Factor", "Environment_5_RVR_Single_Value", "Component_1_Manufacturer",
    "Person_2_6_Cabin_Activity",
]

missing = [c for c in cols_to_drop if c not in df.columns]
print("Columns missing:", missing)
df = df.drop(columns=cols_to_drop, errors="ignore")
print("After:", df.shape)
print(df.columns.tolist())
clean_df = df.astype(object).where(df.notna(), None)
clean_collection = client["AviationDB_clean"]["ASRS_clean"]
clean_collection.insert_many(clean_df.to_dict(orient="records"))
print(f"Saved documents to ASRS_clean")