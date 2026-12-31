import joblib
import psycopg
import numpy as np
from pgvector.psycopg import register_vector


db_url = "postgresql://postgres:postgres@localhost:5432/postgres?sslmode=disable"
artifact_path = "lsa_artifacts.joblib"


artifacts = joblib.load(artifact_path)

if isinstance(artifacts, dict):
    vectorizer = artifacts['vectorizer']
    svd = artifacts['svd']
    normalizer = artifacts['normalizer']

with psycopg.connect(db_url) as conn:
    register_vector(conn)
    
    with conn.cursor() as cur:
        while True:
            query = input("\nQuery (or 'quit'): ").strip()
            if query.lower() == 'quit':
                break
            if not query:
                continue
            
            query_tfidf = vectorizer.transform([query])
            dense_query = normalizer.transform(svd.transform(query_tfidf))[0]
            
            if np.linalg.norm(dense_query) == 0:
                print("No known vocabulary words in query.")
                continue
            
            top_k = 3
            
            # dot_product(a,b) = Σ(aᵢ × bᵢ) = a₁b₁ + a₂b₂ + ... + aₙbₙ
            # PSQL sort by ASC only, to get the top results pgvector flips the sign (-dot_product) so last(largest) sort out without needing DESC
            # * - 1 to convert the number back to positive scores.
                     
            cur.execute(
                """
                SELECT content,(embedding <#> %s::vector) * -1 as vec_score
                FROM rag_chunks
                ORDER BY embedding <#> %s::vector 
                LIMIT %s
                """,
                (dense_query, dense_query, top_k)
            )
            
            rows =  cur.fetchall()

            if rows:
                print(rows[0][0])
                print("-" * 40)
                print(f"\nscore: {rows[0][1]:.3f}")
            else:
                print("no results found")
                