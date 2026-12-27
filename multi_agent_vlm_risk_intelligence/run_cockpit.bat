@echo off
title AV-RiskIQ Autonomous Cockpit Launcher
color 0B
echo ======================================================================
echo    AV-RISKIQ: MULTI-AGENT VISION-LANGUAGE AI COCKPIT
echo    Autonomous Transportation Risk Intelligence Platform
echo ======================================================================
echo.
echo Launching Streamlit web server on http://localhost:8501 ...
echo Press Ctrl+C in this window anytime to stop the server.
echo.

"C:\Users\Lenovo\AppData\Local\Programs\Python\Python312\python.exe" -m streamlit run app.py --server.port 8501

pause
