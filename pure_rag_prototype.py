
import os 
import re
import uuid
import psycopg
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb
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
    
# tfidfvectorizer
vectorizer = TfidfVectorizer()

# accessing 'content' inside chunks
texts = [chunk['content'] for chunk in chunks]

metadata = [chunk['metadata'] for chunk in chunks]

# performing fit 
chunk_matrix = vectorizer.fit_transform(texts)

#describing n_components
n_components = min(50, chunk_matrix.shape[0] - 1, chunk_matrix.shape[1] - 1)

svd = TruncatedSVD(n_components=n_components, random_state=42)
normalizer = Norm alizer(norm="l2")

#performing transform
dense_chunks = normalizer.fit_transform(svd.fit_transform(chunk_matrix))

query_tfidf = vectorizer.transform(['nike brand factory stores'])
dense_query = normalizer.transform(svd.transform(query_tfidf))[0]


with psycopg.connect("postgresql://postgres:postgres@localhost:5432/postgres?sslmode=disable") as conn:
    register_vector(conn)
    
    with conn.cursor() as cur:
        for t, m ,v in zip(texts, metadata, dense_chunks):
            cur.execute(
                "INSERT INTO rag_chunks(content, metadata, embedding) VALUES(%s, %s, %s)",    # %s is a safe placeholder
                (t, 
                 Jsonb(m),    # Jsonb convert dict to json (psycopg) does not do it automatically
                 v.tolist()), # vec.tolist() converts that NumPy row into a plain Python list of standard floats
                )
            
    
        # dot_product(a,b) = Σ(aᵢ × bᵢ) = a₁b₁ + a₂b₂ + ... + aₙbₙ
        # PSQL sort by ASC only, to get the top results pgvector flips the sign (-dot_product) so last(largest) sort out without needing DESC
        # * - 1 to convert the number back to positive scores.
         
        top_k = 3
        cur.execute(
            """
            SELECT id, content, metadata, (embedding <#> %s::vector) * -1 AS dot_score   
            FROM rag_chunks
            ORDER BY embedding <#> %s::vector
            LIMIT %s
            """,
            (dense_query.tolist(), dense_query.tolist(), top_k)
        )
        
        for row_id, content, metadata, dot_score in cur.fetchall():
            print(f"id = {row_id} || score = {dot_score} || content = {content} || , metadata = {metadata}")

        
    # next i clean up the comments,
    #2. changing the query = input("input here:" ) creating new query file
    #3. i pass that to transform the query though i dont want to transform and re fit everytime i will use joblib because we are saving skit learning models
    #4 now i will print only the content, and the confidecne score below just to show how confidence the score is i can use pretty print method
    #5 finally use a while loop with break to implement unlimited query loop until passed 'quit'
            
    
        
             
            
    
    
    