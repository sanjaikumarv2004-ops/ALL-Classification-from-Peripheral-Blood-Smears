@echo off
cd /d "%~dp0"
"E:\Jupyter_Notebook_Envs\ALLVIT_GPU\python.exe" -m uvicorn main:app --host 127.0.0.1 --port 8000
pause
