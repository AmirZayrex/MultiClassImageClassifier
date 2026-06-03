@echo off
echo ================================================
echo    Divar Image Classifier - Setup
echo ================================================
echo.

echo Creating virtual environment...
python -m venv venv

echo Activating virtual environment...
call venv\Scripts\activate.bat

echo Installing dependencies...
pip install --upgrade pip
pip install -r requirements.txt

echo.
echo ================================================
echo Setup complete!
echo To run the app, double-click on run.bat
echo ================================================
pause

