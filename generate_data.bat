@echo off
REM Script to generate all processed data and train models
REM Run this script from the project root directory

echo ======================================
echo Generating Yelp Sentiment Analysis Data
echo ======================================

cd notebooks

echo.
echo Step 1/4: Preparing dataset (100k train, 20k test)...
python data_preparation.py
if errorlevel 1 (
    echo Error: Data preparation failed
    exit /b 1
)

echo.
echo Step 2/4: Training baseline TF-IDF models...
python baseline_tfidf_models.py
if errorlevel 1 (
    echo Error: Baseline training failed
    exit /b 1
)

echo.
echo Step 3/4: Preparing BiLSTM data (tokenization, embeddings)...
echo Note: This requires GloVe embeddings at data/glove/glove.6B.100d.txt
python bilstm_prepare.py
if errorlevel 1 (
    echo Error: BiLSTM data preparation failed
    exit /b 1
)

echo.
echo Step 4/4: Training BiLSTM model...
python bilstm_train.py
if errorlevel 1 (
    echo Error: BiLSTM training failed
    exit /b 1
)

echo.
echo ======================================
echo Data generation complete!
echo ======================================
echo.
echo Generated files:
echo   - notebooks/data/processed/train_small.csv (100k samples)
echo   - notebooks/data/processed/test_small.csv (20k samples)
echo   - notebooks/data/nn/* (tokenized data, embeddings, vocab)
echo   - notebooks/results/metrics_baseline_80_20.json
echo   - notebooks/results/metrics_bilstm.json
echo   - notebooks/models/bilstm_best.pt
echo.

cd ..
