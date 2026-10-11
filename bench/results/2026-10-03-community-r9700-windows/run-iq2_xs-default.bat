@echo off
title DACAN IQ2_XS (default)
cd /d "D:\AI\DACAN\DACAN-main\DACAN-main"
"D:\AI\DACAN\DACAN-main\DACAN-main\.venv\Scripts\python.exe" "D:\AI\DACAN\DACAN-main\DACAN-main\serve\server.py" "--engine" "dacan" "--config" "D:\AI\DACAN\DACAN-main\DACAN-main\dacan-iq2_xs.json" "--port" "8080" "--open"
if errorlevel 1 pause
