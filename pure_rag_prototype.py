
import os 
import re
import uuid
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import Normalizer

with open("dataset/nike_2023_annual_report.txt", "r", encoding="utf-8") as my_files:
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
        
    
    vectorizer = TfidfVectorizer()
    
    text = [chunk['content'] for chunk in chunks]
    
    chunk_matrix = vectorizer.fit_transform(text)
    print(chunk_matrix.shape[0])
    print(chunk_matrix.shape[1])
    n_components = min(50, chunk_matrix.shape[0] - 1, chunk_matrix.shape[1] - 1)
    
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    normalizer = Normalizer(norm="l2")
    
    dense_chunks = normalizer.fit_transform(svd.fit_transform(chunk_matrix))
    
    query_tfidf = vectorizer.transform(['nike brand factory stores'])
    dense_query = normalizer.transform(svd.transform(query_tfidf))[0]
    
    scores = dense_chunks @ dense_query
    print("Dense shape:", dense_chunks.shape)
    print("Top dot-product scores:", scores.round(3))