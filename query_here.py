import joblib
import psycopg
import numpy as np
from pgvector.psycopg import register_vector


db_url = "postgresql://postgres:postgres@localhost:5432/postgres?sslmode=disable"
artifact_path = "lsa.artifacts.joblib"


artifacts = joblib.load(artifact_path)
if isinstance(artifacts, dict):
    vectorizer = artifacts['vectorizer']
    svd = artifacts['svd']
    normalizer = artifacts['normalizer']

with psycopg.connect(db_url) as conn:
    register_vector(conn)
    with conn.cursor as cur:
        while True:
            query = input("\nQuery (or 'quit'): ").strip()
            if query.lower() == 'quit':
                break
            if not query:
                continue
            
            query_tfidf = vectorizer.transform([query])
            print(query_tfidf)
            dense_query = normalizer.transform(svd.transform(query_tfidf))[0]
            print(dense_query)
            
            if np.linealg.norm(dense_query) == 0:
                print("No known vocabulary words in query.")
                continue
            
            top_k = 3
            
            cur.execute(
                """
                SELECT content,(embedding <#> %s::vector) * -1 as vec_score
                FROM rag_chunks
                ORDER BY embedding <#> %s::vector 
                LIMIT %s
                """,
                (dense_query, dense_query, top_k)
            )
            
            for content, score in cur.fetchall():
                print(content)
                print("\n-" * 40)
                print(f"\nscore: {score:.3f}")
                