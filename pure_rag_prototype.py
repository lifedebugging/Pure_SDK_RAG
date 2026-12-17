
import os 
import re
import uuid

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
        new_chunk = new_chunk[start: start + chunk_size]       #0-250, 200-450, ...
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
        
    
    print(chunks)
        
    
    
    
    
            
            
        