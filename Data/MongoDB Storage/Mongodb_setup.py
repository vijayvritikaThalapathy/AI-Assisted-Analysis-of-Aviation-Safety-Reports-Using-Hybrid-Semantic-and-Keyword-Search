"""
MongoDB setup for the PAI project (local MongoDB, not Atlas).

What it does, without you opening MongoDB Compass:
  1. Connects to the local MongoDB server.
     If the server isn't running, it tries to start the Windows service.
  2. Creates a saved connection called "PAI_Project" in MongoDB Compass
     (using Compass's own --import-connections command).
  3. Creates the databases and collections that your scripts use.
  4. Prints a summary of every collection and its document count.

Your existing scripts don't need any changes.

Run from Command Prompt, in the PAI_Project folder:
    python setup_mongodb.py           full setup
    python setup_mongodb.py --reset   also empty every collection (asks first),
                                      so your scripts can be re-run without duplicates
"""

import json
import os
import subprocess
import sys
from pathlib import Path

from pymongo import MongoClient
from pymongo.errors import ServerSelectionTimeoutError

MONGO_URI = "mongodb://localhost:27017/"     
CONNECTION_NAME = "PAI_Project"              

CONNECTION_ID = "7c1f6a52-3b0e-4d8a-9a51-5a1f2b6c0d11"

LAYOUT = {
    "AviationDB": ["ASRS", "NTSB", "SDR"],                          
    "AviationDB_clean": ["ASRS_clean", "NTSB_clean", "SDR_clean"],  
}


COMPASS_PATHS = [
    Path(os.environ.get("LOCALAPPDATA", "")) / "MongoDBCompass" / "MongoDBCompass.exe",
    Path(r"C:\Program Files\MongoDB Compass\MongoDBCompass.exe"),
    Path(r"C:\Program Files (x86)\MongoDB Compass\MongoDBCompass.exe"),
]

CONNECTION_FILE = Path(__file__).resolve().parent / "compass_connection.json"

def try_connect():
    """Return a connected client, or None if the server can't be reached."""
    client = MongoClient(MONGO_URI, appname=CONNECTION_NAME, serverSelectionTimeoutMS=5000)
    try:
        client.admin.command("ping")
        return client
    except ServerSelectionTimeoutError:
        return None


def connect():
    """Connect to MongoDB, starting the Windows service if it isn't running."""
    client = try_connect()
    if client:
        print(f"[1] Connected to MongoDB at {MONGO_URI}")
        return client

    print("[1] MongoDB server is not running. Trying to start it: net start MongoDB")
    subprocess.run(["net", "start", "MongoDB"], shell=True)

    client = try_connect()
    if client:
        print(f"[1] Connected to MongoDB at {MONGO_URI}")
        return client

    sys.exit(
        "\nCould not start or connect to MongoDB.\n"
        "Open Command Prompt as administrator and run:  net start MongoDB\n"
        "Then run this script again."
    )


def write_connection_file():
    """Write the connection in Compass's import format."""
    data = {
        "type": "Compass Connections",
        "version": {"$numberInt": "1"},
        "connections": [
            {
                "id": CONNECTION_ID,
                "connectionOptions": {"connectionString": MONGO_URI},
                "favorite": {"name": CONNECTION_NAME, "color": "color3"},
            }
        ],
    }
    CONNECTION_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")


def find_compass():
    for path in COMPASS_PATHS:
        if path.is_file():
            return path
    return None


def compass_is_running():
    result = subprocess.run(["tasklist", "/FI", "IMAGENAME eq MongoDBCompass.exe"],
                            capture_output=True, text=True, shell=True)
    return "MongoDBCompass.exe" in result.stdout


def create_compass_connection():
    write_connection_file()
    manual = (f'    "<path to MongoDBCompass.exe>" --import-connections="{CONNECTION_FILE}"')

    compass = find_compass()
    if compass is None:
        print("[2] MongoDB Compass not found in the usual folders - skipped.\n"
              "    To add the connection yourself, run:\n" + manual)
        return

    if compass_is_running():
        print(f"[2] MongoDB Compass is open - close it and run this script again "
              f"to add the '{CONNECTION_NAME}' connection. (Skipped for now.)")
        return

    try:
        result = subprocess.run(
            [str(compass), f"--import-connections={CONNECTION_FILE}"],
            capture_output=True, text=True, timeout=120,
        )
    except subprocess.TimeoutExpired:
        print("[2] Compass took too long to respond - skipped. Try again, or run:\n" + manual)
        return

    if result.returncode == 0:
        print(f"[2] Created Compass connection '{CONNECTION_NAME}' -> {MONGO_URI}")
    else:
        print(f"[2] Compass could not import the connection "
              f"(exit code {result.returncode}). Output:\n{result.stdout}{result.stderr}")


def create_collections(client):
    print("[3] Databases and collections:")
    for db_name, collections in LAYOUT.items():
        db = client[db_name]
        existing = db.list_collection_names()
        for name in collections:
            if name in existing:
                status = "already exists"
            else:
                db.create_collection(name)      # also creates the database if needed
                status = "created"
            print(f"    {db_name + '.' + name:<28} {status}")


def reset_collections(client):
    """Empty every collection (keeps the collections themselves)."""
    answer = input("\nThis deletes ALL documents in every collection listed above. "
                   "Type yes to continue: ")
    if answer.strip().lower() != "yes":
        print("Reset cancelled - nothing was deleted.")
        return
    for db_name, collections in LAYOUT.items():
        for name in collections:
            deleted = client[db_name][name].delete_many({}).deleted_count
            print(f"    Emptied {db_name}.{name} ({deleted} documents deleted)")


def summary(client):
    print("[4] Summary:")
    for db_name, collections in LAYOUT.items():
        for name in collections:
            count = client[db_name][name].count_documents({})
            print(f"    {db_name + '.' + name:<28} {count:>7} documents")


def main():
    client = connect()
    create_compass_connection()
    create_collections(client)
    if "--reset" in sys.argv:
        reset_collections(client)
    summary(client)
    print("\nSetup complete.")


if __name__ == "__main__":
    main()