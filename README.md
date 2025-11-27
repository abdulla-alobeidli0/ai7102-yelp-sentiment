# AI7102 Yelp Sentiment Project

Sentiment analysis on Yelp reviews using traditional ML and deep learning approaches.

## Dataset

- **Training set**: 200,000 samples
- **Test set**: 20,000 samples
- **Classes**: 3 (Negative, Neutral, Positive)
- Mapped from 5-star ratings: 1-2 stars → Negative, 3 stars → Neutral, 4-5 stars → Positive

## Models

### 1. Baseline: TF-IDF + Traditional ML
- **TF-IDF + Logistic Regression**: 73.03% macro F1
- **TF-IDF + Linear SVM**: 73.11% macro F1

### 2. Deep Learning: BiLSTM with Attention
- **BiLSTM v2 with Attention Mechanism**: 75.19% macro F1 (best performance)
- Uses pre-trained GloVe 100d embeddings
- 2-layer bidirectional LSTM (hidden size: 512)
- Attention-based pooling mechanism for better sequence representation
- GPU-accelerated training (~14 minutes on RTX 4080)

## Setup

### Data Source
```bash
https://huggingface.co/datasets/Yelp/yelp_review_full
```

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
1. Download and prepare the Yelp dataset (200k train, 20k test)
2. Train baseline TF-IDF models
3. Prepare BiLSTM data (tokenization, embeddings)
4. Train BiLSTM model (with attention mechanism)

**Note**: For BiLSTM training, you need GloVe embeddings. Download `glove.6B.100d.txt` from [Stanford NLP](https://nlp.stanford.edu/projects/glove/) and place it in `notebooks/data/glove/`.

### Try the Demo

After generating data and training models, you can test the sentiment prediction on your own reviews using the interactive demo notebook:

```bash
jupyter notebook notebooks/demo.ipynb
```

The demo includes:
- Sample predictions on 6 different review types (positive, negative, neutral, mixed)
- Confidence scores and probability distributions
- Batch prediction examples
- Interactive cells for testing your own reviews

## Project Structure

```
├── notebooks/
│   ├── data_preparation.py          # Prepare dataset from HuggingFace
│   ├── baseline_tfidf_models.py     # Train TF-IDF models
│   ├── bilstm_prepare.py            # Prepare BiLSTM data
│   ├── bilstm_train.py              # Train BiLSTM model with attention
│   ├── demo.ipynb                   # Interactive demo with sample predictions
│   ├── data/                        # Generated data (gitignored)
│   │   ├── processed/               # CSV files (200k train, 20k test)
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

### Baseline Performance (10k training samples)

| Model | Test Macro F1 |
|-------|--------------|
| TF-IDF + LogReg | 0.6621 |
| TF-IDF + SVM | 0.6751 |
| BiLSTM (1-layer, max pooling) | 0.6454 |

### PR #1: 100k Training Samples ([View PR](https://github.com/abdulla-alobeidli0/ai7102-yelp-sentiment/pull/1))

**Changes**: Increased dataset to 100k samples, improved BiLSTM stability with sequence length guards

| Model | Test Macro F1 | Improvement from Baseline |
|-------|--------------|---------------------------|
| TF-IDF + LogReg | 0.7301 | +10.3% |
| TF-IDF + SVM | 0.7218 | +6.9% |
| **BiLSTM v1.5** (1-layer, max pooling) | **0.7407** | **+14.8%** |

### PR #3: 200k Training Samples + Attention ([View PR](https://github.com/abdulla-alobeidli0/ai7102-yelp-sentiment/pull/3))

**Changes**: Increased dataset to 200k samples, added 2-layer BiLSTM with attention mechanism (hidden size: 512)

| Model | Validation F1 | Test Macro F1 | Improvement from Baseline |
|-------|--------------|--------------|---------------------------|
| TF-IDF + LogReg | 0.7315 | 0.7303 | +10.3% |
| TF-IDF + SVM | 0.7282 | 0.7311 | +8.3% |
| **BiLSTM v2** (2-layer, attention) | **0.7537** | **0.7519** | **+16.5%** |

### Key Findings

- **Deep learning scales better**: BiLSTM improved 16.5% from 10k to 200k samples, while TF-IDF models improved ~10%
- **Attention mechanism helps**: Replacing max pooling with attention contributed to performance gains
- **Minimal overfitting**: Only 0.18% gap between validation (75.37%) and test (75.19%) F1 scores
- **Current best**: BiLSTM v2 achieves **75.19% macro F1** on the test set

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

Training on GPU (e.g., RTX 4080) takes approximately 14 minutes for the full 200k dataset with the enhanced BiLSTM v2 architecture.
