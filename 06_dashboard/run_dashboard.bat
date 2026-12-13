@echo off
title Mortgage dashboard
cd /d "%~dp0"
start "" http://localhost:8501
C:\Users\cheta\AppData\Local\Programs\Python\Python311\python.exe -m streamlit run app.py --server.port 8501 --server.headless true
