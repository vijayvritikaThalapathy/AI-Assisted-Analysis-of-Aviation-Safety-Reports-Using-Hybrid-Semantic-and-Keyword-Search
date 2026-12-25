# An AI Chatbot for Aviation Safety Reports Using Retrieval-Augmented Generation and Hybrid Search

> **Note:** We are not highlighting any novelty or creating a new method in this project.

---

## Objective of our project:

Our main goal focuses on technical aviation analysts (our end users or customers for this project). Technical analysts face problems associated with generating reports for investigation purposes or any aviation-related usecase. This process is labour-intensive, time-consuming and cannot be used and understood by common people. We tend to solve that problem.

> **Note:** We are focusing on aviation accident and investigation reports centered around Europe and USA and we are only focusing on manned aircraft, not unmanned and drone incidents.

---

## Steps and code explanation.

### Mke sure that you setup your MongoDB connection properly. Use connection_compass.py file to make the appropriate changes

### Step1:

#### Datasets:

**ASRS_Raw_Dataset** - Parquet file (Aviation Safety Reporting System) - centered around Europe aviation accidents

- **Path:** `Data\Datasets\Dataset1\Raw unclean version\ASRS-raw-dataset-aviation-safety.parquet`
- **Source:** https://asrs.arc.nasa.gov/

This dataset contains 111k records pertainaing to aviation data. There are abbreivations in this file that may be difficult to understand.
For reference i have attached a file detailing the abbrievations for this dataset.

- **Path:** `Data\Datasets\Dataset1\Raw unclean version\ASRS abbreviations and important columns.xlsx`

> **Note:** this dataset was NOT TAKEN from Kaggle

**NTSB Dataset** - Json File (National Transportation Safety Board) - centered around USA incidents and authorized by U.S. Federal Aviation Administration (FAA)

- **Path:** `Data\Datasets\Dataset2\carol_investigations_data.json`
- **Source:** https://www.ntsb.gov/

This dataset contains 10k records.

**SDR Datset** - CSV File (Severe Difficulty Report) - centered around USA aviation accidents

- **Path:** `Data\Datasets\Dataset3\SDR-2025.csv`
- **Source:** https://sdrs.faa.gov/

This dataset has 68k records

  Place all raw datasets in a dedicated subfolder within the Data directory
---

### Step2:

#### Data Loading:

- **Souce to refer:** https://www.red-gate.com/simple-talk/databases/nosql/mongodb/connecting-to-mongodb-through-python/

> **Note:** we used AI to add exception handling while setting up and configurating MongoDB through python, incase there were any errors while setting up connection in this step.

We are did not directly import the data into MongoDB Compass

- **MongoDB setup file path :** `Data\MongoDB Storage\Mongodb_setup.py`

**Common problem faced while loading all datasets:**

- **Handling NaN/NaT values** - It causes errors in aggregration pipeline and in json files, it becomes invalid.
- **Soln:** we beforehand, converted the NaN/NaT values to None using Python dataframe.

**For ASRS :** We are loading the raw Parquet data into MongoDB. Errors while loading the data into MongoDB -

- MongoDB doesnt accept parquet files
- There were unwanted symbols like dash,fullstops,forward slashes, brackets and other unneeded symbols
- Problem it will cause -
  - fullstops - MongoDB will split the name at each dot and will build nested objects
  - Other symbols will introduce extra quotes in the column. We dont need that. That is a problem

So, we will load the raw dataset into pandas dataframe and remove these unnecessary things.
We then load the data into MongoDB using pymongo driver through pandas dataframe and insert the data.

- **Path:** `Data\MongoDB Storage\asrs_mongodb.py`

**For NTSB :** we had no issues while loading the raw data to MongoDB
MongoDB accepts json files with no issues,

- **Path:** `Data\MongoDB Storage\ntsb_mongodb.py`

**For SDR :** datetime columns were causing problem. We solved it through pandas dataframe and then loaded the raw data into MongoDB.

- **Path:** `Data\MongoDB Storage\sdr_mongodb.py`

---

### Step3:

#### Data Cleaning:

**For ASRS Data:**
The data was imprted from MongoDB and then stored in pandas dataframe from mongodb and then cleaned

- **Problems:** there were many columns related to Unmanned aircraft - drone ( Columns with "UAS"). We did not want to include them.
- And there were repeated columns like Year, Month - columns related to time and date was frequently occuring. So we removed all of them excpet for 1 column because we need atleast one column to include the timestamp of the incident.

The cleaned data was then exported from pandas dataframe to new database and new collection

- **Path:** `Data\Data Cleaning\asrs_clean.py`

**For NTSB Data:**
The data was imprted from MongoDB and then stored in pandas dataframe from mongodb and then cleaned.

- **Issues :** these columns were unneeded - BoardMeetingDate, ReportNumber,DocketOpenDate

We removed them and then exported them from pandas dataframe to new collection.

- **Path:** `Data\Data Cleaning\ntsb_clean.py`

**For SDR Data:**
The data was imprted from MongoDB and then stored in pandas dataframe from mongodb and then cleaned.
Unwanted columns were removed and columns that were unrelated to aviation data (rows and columns related to other modes of transportation) were removed and then exported them from pandas dataframe to new collection in mongodb

- **Path:** `Data\Data Cleaning\sdr_clean.py`

**Common Note for all datasets:** we added specialize identifiers in the data collections using MongoDB shell -

1. **Report_uid** - unique identifier with unique index
   - a. `ASRS-<ACN>`,
   - b. `NTSB-<NTSBNumber>`,
   - c. `SDR-<OperatorControlNumber>`
2. **Source** field indicating which dataset it was from (easy for searching and filtering)

> **Note (we found out) :** - Mongodb can keep collections with different data and combine them. It will not cause any errors when combining because it doesnt require to have same/common fields.
> Embeddings create its own meaning space.

---

### Step4:

#### Embedding, LLM and text generation from cleaned data
Embeddin Model Source : https://huggingface.co/mixedbread-ai/mxbai-embed-xsmall-v1

**Vector Database :** Milvus (Ziliz Cloud - free-tier version)

#### Embedding process

We used **mxbai-embed-xsmall-v1** model for embedding and stored the generated embeddings in Milvus cluster.
We imported the data through hugging face. It was pretraining embbeding model. Primary reason for this choice was due to small model size, laptop cpu compatible. This process was done using sentence-transformer library.

- **Path :** `Models\Embedding Model\embedding_model.py`

**Embedding pipeline:**

- We take text chunks from the datasets
- We, then tokenze it
- Pooling is done next and then converted to a vector.

> **Note:** Hyperparamerter tuning was not much required because the model was already pre-trained for strongest retrieval. Primary choice was mxbai-embed-large-v1 version but it was too heavy. So, we chose a smaller one and we didnt need to split the data because the whole dataset will be loaded and used.

> **Note:** New thing we tried - **Optimum Intel** - it is a library from Hugging Face and Intel that lets AI models run faster on Intel computers and it uses Intel's OpenVINO engine. It cannot be used on Mac laptops. This is the limitation of our project. U need to have Mac Air or higher if u want to run the code. This was done to make the process little faster.

#### Milvus

- **cluster used:** AviationCluster
- **collection used:** avaition_reports

It has these fields:

1. id, report_uid, source, chunk_no, event_date, aircraft.
2. text, with an English analyzer enabled for BM25.
3. dense: a 384-number vector.
4. sparse: a BM25 vector, filled automatically by a BM25 function on text.

Two indexes were used - AUTOINDEX and cosine on each dense and sparse vector

#### Main Problem we faced:

Our Embedding model took a lot of time to generate embeddings (17 hrs) because it was handling 200k reports/rows of data.

**Shortcut used to solve this problem:**

We used google colab TPU to make the process faster.
We downloaded the colab-vs code extension. So, we exported the remaining data to google drive. Reports that were not embedded were stored in a separate file.
We read and stored the ZILIZ TOKEN and ZILIZ URI were stored in colab secrets and we then, copied the embed_to_milvus.py (PATH: `Models\Embedding Model\embed_to_milvus.py`) to a code snippet - (minor changes were made - we had to install packages) and and ran that whole file in a code snippet using Google TPU. Colab was used here.

**Result :** it took 10 mins for the whole process to finish

> **Note:** we only used Google TPU to generate the embeddings - thats it...nowhere else was it used.

> **Note:** AI was used in embed_to_milvus.py file. Sir, to be frank at this point our minds were gone, beyond saving sir, so sir we used AI in this file only. Sorry sir, we know that we should not use AI but we couldnt resist sir. It was too hard to do it on our own
> AI was used from line 337 in the code.
> Path: `Models\Embedding Model\embed_to_milvus.py`

#### Algorithms used in this project:

- **Cosine similarity** - vector search which how close a chunk's meaning is to the question (0 to 1)
- **BM25** - keyword search which scores chunks by matching words and uses term-frequency to calculate how rare the word is.
- **Hybrid Search** - combines the above both algorithms (top 200 reports used based on prompt to generate the response).
- **Reciprocal Rank Fusion** - merges both the lists obtained from cosine similarity and BM25 and ranks it.

---

### Step5:
Model Source: https://huggingface.co/OpenVINO/Qwen3-1.7B-int4-ov

#### AI-RAG-Chatbot and Streamlit dashboard.

The streamlit dashboard template was taken from a source called Nicholas Renotte ( Youtuber who build LLLMs in 2 minutes). His streamlit UI was taken from his github repository.

- **Source :** https://youtu.be/XctooiH0moI?si=vnIRWAe0vVpU2lqs
- **Github :** https://github.com/nicknochnack/FullStackWatsonx
- **Model used :** Qwen3-1.7B (once we run the chatbot_app.py file, the Qwen Model will be downlaoded automatically within that sun-directory itself)

It was imported from Hugging Face and it was a pre-trained LLM model. Since, it was already trained and we only needed LLM for text summarization (turns the retrieved reports into a readable answer and It doesn't search)

- **Path :** `Models\Chatbot\chatbot_app.py`

> **Note :** AI was used here for caching the resouces in the code file from line 56 to line 100

---

## HOW TO RUN THE CODE

**Create and Activate your virtual environment**

```powershell
python -m venv PAI_Env   # create your own virtual environment 
.\PAI_Env\Scripts\Activate.ps1  # Activate your virtual Environment
```

**Install all the packages:**

```powershell
pip install -r requirements.txt
```

**Setup MongoDB**

```powershell
python Mongodb_setup.py
```

**Load Data to MongoDB**

```powershell
python asrs_mongodb.py
python ntsb_mongodb.py
python sdr_mongodb.py
```

**Export Data from MongoDB, clean using Pandas Dataframe and import it back to MongoDB**

```powershell
python asrs_clean.py
python ntsb_clean.py
python sdr_clean.py
```

**Embedding:** create an account with Milvus vector database and create a cluster.

```powershell
setx ZILLIZ_URI 'set-your-own-ziliz-url'
setx ZILLIZ_TOKEN 'your-api-key-or-username:password'
python embedding_model.py
python test_milvus_connection.py
python embed_to_milvus.py --benchmark
python embed_to_milvus.py
```

- `python embed_to_milvus.py --benchmark`   - measures time taken to  run the code
- `python embed_to_milvus.py` - takes 17 hrs, use google TPU  to fasten the process.

**Chatbot:**

```powershell
python -m streamlit run chatbot_app.py
```

Streamlit Dashboard launched from http://localhost:8501/

---

Thank you
























 

 














