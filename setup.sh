#!/bin/bash

# Install dependencies from requirements.txt
pip install -r requirements.txt

# Install additional dependencies if needed
pip install --upgrade pip
pip install --upgrade numpy scipy pandas matplotlib streamlit
