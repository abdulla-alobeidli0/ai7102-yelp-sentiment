# AI7102 Yelp Sentiment Project

Sentiment analysis on Yelp reviews using traditional ML and deep learning approaches.

## Dataset

- **Training set**: 100,000 samples
- **Test set**: 20,000 samples
- **Classes**: 3 (Negative, Neutral, Positive)
- Mapped from 5-star ratings: 1-2 stars → Negative, 3 stars → Neutral, 4-5 stars → Positive

## Models

### 1. Baseline: TF-IDF + Traditional ML
- **TF-IDF + Logistic Regression**: 73.01% macro F1
- **TF-IDF + Linear SVM**: 72.18% macro F1

### 2. Deep Learning: BiLSTM
- **BiLSTM with GloVe embeddings**: 74.07% macro F1 (best performance)
- Uses pre-trained GloVe 100d embeddings
- Bidirectional LSTM with max pooling
- GPU-accelerated training

## Setup

### Prerequisites
```bash
pip install -r requirements.txt
```

### Generate Data and Train Models

The processed data files are excluded from git. Run the generation script to create them:

**On Windows:**
```bash
generate_data.bat
```

**On Linux/Mac:**
```bash
bash generate_data.sh
```

This script will:
1. Download and prepare the Yelp dataset (100k train, 20k test)
2. Train baseline TF-IDF models
3. Prepare BiLSTM data (tokenization, embeddings)
4. Train BiLSTM model

**Note**: For BiLSTM training, you need GloVe embeddings. Download `glove.6B.100d.txt` from [Stanford NLP](https://nlp.stanford.edu/projects/glove/) and place it in `notebooks/data/glove/`.

## Project Structure

```
├── notebooks/
│   ├── data_preparation.py          # Prepare dataset from HuggingFace
│   ├── baseline_tfidf_models.py     # Train TF-IDF models
│   ├── bilstm_prepare.py            # Prepare BiLSTM data
│   ├── bilstm_train.py              # Train BiLSTM model
│   ├── data/                        # Generated data (gitignored)
│   │   ├── processed/               # CSV files (100k train, 20k test)
│   │   ├── nn/                      # Neural network data
│   │   └── glove/                   # GloVe embeddings (download separately)
│   ├── results/                     # Metrics and plots (gitignored)
│   └── models/                      # Trained models (gitignored)
├── generate_data.bat                # Windows data generation script
├── generate_data.sh                 # Linux/Mac data generation script
├── requirements.txt
└── README.md
```

## Results

Performance comparison with larger dataset (100k training samples):

| Model | Validation F1 | Test F1 | Improvement from 10k |
|-------|--------------|---------|---------------------|
| TF-IDF + LogReg | 0.7324 | **0.7301** | +10.3% |
| TF-IDF + SVM | 0.7189 | **0.7218** | +6.9% |
| BiLSTM | 0.7450 | **0.7407** | +14.8% |

The BiLSTM model achieves the best performance at **74.07% macro F1** on the test set, demonstrating that deep learning approaches benefit significantly from larger training datasets.

## GPU Support

The BiLSTM training automatically uses GPU if CUDA is available. To enable GPU acceleration:

1. Install PyTorch with CUDA support:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

2. Verify GPU is detected:
```bash
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

Training on GPU (e.g., RTX 4080) takes approximately 3-5 minutes for the full 100k dataset.
