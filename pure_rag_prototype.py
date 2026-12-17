
import os 
import re

with open("dataset/nike_2023_annual_report.txt", "r", encoding="utf-8") as my_files:
    my_files.seek(0, os.SEEK_END)
    if my_files.tell():
        my_files.seek(0)
        content = my_files.read()
    else:
        print("file is empty")
    
    #splitting documents
    lines = content.splitlines()
    print(lines)
    
    
