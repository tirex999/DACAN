@echo off
title DACAN IQ2_XS (DACAN_PF_FUSED=1)
cd /d "D:\AI\DACAN\DACAN-main\DACAN-main"
set DACAN_PF_FUSED=1
echo Starting DACAN with DACAN_PF_FUSED=1
"D:\AI\DACAN\DACAN-main\DACAN-main\.venv\Scripts\python.exe" "D:\AI\DACAN\DACAN-main\DACAN-main\serve\server.py" "--engine" "dacan" "--config" "D:\AI\DACAN\DACAN-main\DACAN-main\dacan-iq2_xs.json" "--port" "8080" "--open"
if errorlevel 1 pause
