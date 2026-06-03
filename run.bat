@echo off
title Divar Image Classifier
color 0A

echo ================================================
echo        Divar Image Classifier
echo ================================================
echo.

echo Checking Python 3.10 installation...
py -3.10 --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python 3.10 is not installed!
    echo Please install Python 3.10 from python.org
    pause
    exit /b 1
)

echo [OK] Python found

echo.
echo Checking dependencies...

py -3.10 -c "import streamlit" >nul 2>&1
if errorlevel 1 (
    echo [WARNING] Streamlit not found!
    echo Installing streamlit...
    py -3.10 -m pip install streamlit
)

echo [OK] Dependencies ready

echo.
echo Starting Divar Image Classifier...
echo The app will open in your browser
echo.

py -3.10 -m streamlit run ui/app.py --server.headless true

pause