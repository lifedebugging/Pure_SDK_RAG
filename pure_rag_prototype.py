
import os 
import re
import uuid
import psycopg
import joblib
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import Normalizer
 
dataset_path = "dataset/nike_2023_annual_report.txt"
db_url = "postgresql://postgres:postgres@localhost:5432/postgres?sslmode=disable"

with open(dataset_path, "r", encoding="utf-8") as my_files:
    my_files.seek(0, os.SEEK_END)
    if my_files.tell():
        my_files.seek(0) 
        content = my_files.read()
    else:
        print("file is empty")
    

#splitting document
lines = content.splitlines()
clean_lines = " ".join(line.strip() for line in lines if line.isprintable())
words = clean_lines.split()

chunk_size = 250
overlap = 50
step = chunk_size - overlap

chunks = []

for idx, start in enumerate(range(0, len(words), step), start = 1):   # 0, 200, 400, ...
    new_chunk = words[start: start + chunk_size]       #0-250, 200-450, ...
    if not new_chunk:
        break
    
    chunks.append({
        "chunk_id" : str(uuid.uuid4()),
        "content" : " ".join(new_chunk),
        "metadata" : {
            "source" : "nike_annual_report.txt",
            "doc_type" : "report",
            "visibility" : "public",
            "status" : "active",
            "chunk_index" : idx,
        },
    })
    
# tfidfvectorizer
vectorizer = TfidfVectorizer()

texts = [chunk['content'] for chunk in chunks]
metadata = [chunk['metadata'] for chunk in chunks]

# Learn vocabulary/weights from texts -> build sparse term matrix (fit + transform)
chunk_matrix = vectorizer.fit_transform(texts)

#describing n_components
n_components = min(50, chunk_matrix.shape[0] - 1, chunk_matrix.shape[1] - 1)
svd = TruncatedSVD(n_components=n_components, random_state=42)
normalizer = Normalizer(norm="l2")


# Learn topic axes (SVD), compress matrix, then scale each row to length 1 (fit + transform)
dense_chunks = normalizer.fit_transform(svd.fit_transform(chunk_matrix))

# Joblib for disk base caching using lsa_artifacts.joblib
joblib.dump(
    {
        "vectorizer": vectorizer,
        "svd" : svd,
        "normalizer" : normalizer
    },
    "lsa_artifacts.joblib"  
)

with psycopg.connect(db_url) as conn:
    register_vector(conn)
    
    with conn.cursor() as cur:
        for t, m ,v in zip(texts, metadata, dense_chunks):
            cur.execute(
                "INSERT INTO rag_chunks(content, metadata, embedding) VALUES(%s, %s, %s)",    # %s is a safe placeholder
                (t, 
                 Jsonb(m),    # Jsonb convert dict to json (psycopg) does not do it automatically
                 v.tolist()), # vec.tolist() converts that NumPy row into a plain Python list of standard floats
                )

       
            
    
        

    
        
             
            
    
    
    