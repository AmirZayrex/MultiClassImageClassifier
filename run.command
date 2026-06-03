#!/bin/bash

GREEN='\033[0;32m'
RED='\033[0;31m'
NC='\033[0m'

echo "================================================"
echo "        Divar Image Classifier"
echo "================================================"
echo

# استفاده از python3.10 به جای python3
PYTHON_CMD="python3.10"

echo "Checking Python installation..."
if ! command -v $PYTHON_CMD &> /dev/null; then
    echo -e "${RED}[ERROR] Python 3.10 is not installed!${NC}"
    echo "Please install Python 3.10"
    read -p "Press Enter to exit..."
    exit 1
fi

echo -e "${GREEN}[OK] Python found${NC}"

echo
echo "Checking dependencies..."

if ! $PYTHON_CMD -c "import streamlit" &> /dev/null; then
    echo -e "${RED}[WARNING] Streamlit not found!${NC}"
    echo "Installing streamlit..."
    $PYTHON_CMD -m pip install streamlit --break-system-packages
fi

echo -e "${GREEN}[OK] Dependencies ready${NC}"

echo
echo "Starting Divar Image Classifier..."
echo "The app will open in your browser"
echo

$PYTHON_CMD -m streamlit run ui/app.py --server.headless true

read -p "Press Enter to exit..."