from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import os
import pandas as pd
import glob
import re

reports = []

xls_files = glob.glob("ccq/*.csv")
for file in xls_files:

    match = re.search(r"\d{2}\.\d{4}", file)
    if match:
        reports.append({
                "date": match.group(),
                "data": pd.read_csv(file)
            })
    else:
        print("missed ", file)

embeddings = OllamaEmbeddings(model="mxbai-embed-large")

db_location = "./chrome_langchain_db"
add_documents = not os.path.exists(db_location)

if add_documents:
    documents = []
    ids = []

    for report in reports:
        for i, row in report["data"].iterrows():
            document = Document(
                page_content=f"{row["Share"]} in quantity {row["Quantity"]} with percent of fund {row["Percent of Fund"]} as of date {report['date']}",
                metadata={
                    "quantity": row["Quantity"],
                    "percent_of_fund": row["Percent of Fund"],
                    "date": report["date"]
                },
                id=f"{report['date']}_{row["Share"]}"
            )
            ids.append(f"{report['date']}_{i}")
            documents.append(document)
        
vector_store = Chroma(
    collection_name="bvfed_reports",
    persist_directory=db_location,
    embedding_function=embeddings
)

if add_documents:
    vector_store.add_documents(documents=documents, ids=ids)
    
retriever = vector_store.as_retriever(
    search_kwargs={"k": 5}
)