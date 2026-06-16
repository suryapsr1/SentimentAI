# SentimentAI

An educational, notebook-first project for **binary sentiment classification** on IMDB movie reviews using PyTorch.

Everything lives in a single Jupyter notebook — load data, build embeddings, train a model, evaluate, and run inference without navigating a multi-file codebase.

## Project Overview

SentimentAI classifies movie reviews as **Positive** or **Negative**. It uses pre-trained **GloVe word embeddings** (frozen) and a trainable neural encoder. Six architectures from classic NLP papers are included:

| Model | Description |
|-------|-------------|
| **LSTM** (default) | Single-layer LSTM, final hidden state → classifier |
| **RNN** | 2-layer bidirectional RNN |
| **LSTM_Attn** | LSTM with attention pooling |
| **selfAttention** | BiLSTM + self-attention (Lin et al., 2017) |
| **CNN** | Multi-kernel convolution (Kim, 2014) |
| **RCNN** | Recurrent CNN (Lai et al., 2015) |

## Dataset

**IMDB Movie Reviews** — 50,000 labeled reviews balanced between positive and negative.

| Split | Samples | Source |
|-------|---------|--------|
| Train | ~17,500 | 70% of official train split |
| Validation | ~7,500 | 30% of official train split |
| Test | 25,000 | Official test split |

**Preprocessing:** whitespace tokenization, lowercasing, fixed length of 200 tokens (pad/truncate).

## Model

```
Review text → GloVe embeddings (300d, frozen) → Sequence encoder → Linear → 2-class logits
```

Default hyperparameters:

| Parameter | Value |
|-----------|-------|
| Model | LSTM |
| Epochs | 10 |
| Learning rate | 2e-5 |
| Batch size | 32 |
| Hidden size | 256 |
| Embedding dim | 300 (GloVe 6B) |
| Gradient clip | 0.1 |

## Results

Results depend on hardware and run time. After training, the notebook reports:

- Train / validation loss and accuracy per epoch
- Test accuracy, precision, recall, and F1
- Confusion matrix and sample misclassifications
- Training curves (loss and accuracy)

The best validation checkpoint is saved to `checkpoints/best_model.pth`.

> **Note:** Full 10-epoch training on CPU takes considerable time. Reduce `EPOCHS` in the notebook for a quick demo run.

## How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Launch the notebook

```bash
jupyter notebook SentimentAI.ipynb
```

Or open `SentimentAI.ipynb` directly in VS Code / Cursor.

### 3. Run all cells

Execute cells top-to-bottom. On first run, IMDB and GloVe vectors are downloaded into `data/` (~850 MB).

### 4. Try a different model

Change `MODEL_NAME` in Section 1 of the notebook:

```python
MODEL_NAME = "CNN"  # RNN | LSTM | LSTM_Attn | selfAttention | CNN | RCNN
```

Re-run from Section 4 onward.

## Project Structure

```
SentimentAI/
├── SentimentAI.ipynb      # Complete workflow (data → train → evaluate → predict)
├── README.md
├── requirements.txt
├── data/                  # Downloaded datasets and embeddings (cached)
└── checkpoints/           # best_model.pth saved after training
```
