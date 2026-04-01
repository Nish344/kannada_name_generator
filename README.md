# Kannada Name Generator 🇮🇳

A character-level deep learning model that generates Kannada names using a GRU-based neural network trained on real-world name datasets.

---

## 🚀 Overview

This project implements a **character-level sequence model** that learns phonetic and structural patterns of Kannada names and generates new, realistic-sounding names.

Unlike word-level models, this approach operates at the **Unicode character level**, enabling it to:

* Learn fine-grained linguistic patterns
* Generate previously unseen names
* Adapt to variations in Kannada script composition

---

## 🧠 Model Architecture

The model is a simple yet effective **GRU-based language model**:

* **Embedding Layer** → Converts character indices into dense vectors
* **GRU (Gated Recurrent Unit)** → Captures sequential dependencies
* **Linear Layer** → Projects hidden state to vocabulary logits

### Key Design Choices:

* Character-level modeling (not word-level)
* Fixed context window (`BLOCK_SIZE = 8`)
* Single-layer GRU (lightweight & efficient)
* End-of-sequence token (`.`) to terminate generation

---

## 📊 Training Details

* **Dataset**: Kannada boy and girl names
* **Loss Function**: CrossEntropy Loss
* **Optimizer**: Adam
* **Epochs**: 10,000
* **Batch Size**: 256

### Training Behavior (sample logs):

```
Epoch 500/10000 | Loss: 2.0823
Epoch 5000/10000 | Loss: 1.6220
Epoch 10000/10000 | Loss: 1.4086
```

The steady decrease in loss indicates the model successfully learns character transitions and name structures.

---

## 🔤 Data Processing Pipeline

1. Load raw Kannada names
2. Build character vocabulary
3. Encode characters → integers
4. Generate `(context → next character)` pairs

### Example:

Given a name:

```
ರಾಮ
```

The model learns:

```
[0,0,0,0,0,0,0,0] → ರ  
[0,0,0,0,0,0,0,ರ] → ಾ  
...
```

---

## 🎲 Name Generation

Names are generated using **probabilistic sampling**:

* Softmax converts logits → probabilities
* `torch.multinomial()` samples next character
* Continues until end token (`.`)

### Output Filtering:

To improve quality, generated names are validated:

* No invalid Kannada modifier sequences
* Minimum length constraint
* No duplicates

---

## ✨ Sample Outputs

### High-Quality Samples

```
ಸುಭದ್ರಾ
ಶ್ರೀಪ್ರಿಯ
ರೂಪಶ್ರೀ
ಹೇಮಂತ
ಚಿರಂಜೀವೇ
```

### Mixed / Creative Outputs

```
ಸಿಂಹಿಣಿ
ಶಾಂನು
ಯೋಷಿಕ
ಹಾರಿಕ
ಸುವರ್ಣಚಿ
```

### ⚠️ Note

The model may occasionally generate:

* Incomplete names
* Phonetically incorrect sequences
* Rare Unicode combinations

This is expected in **character-level generative models**, especially with limited datasets.

---

## ⚙️ Configuration

All hyperparameters are defined in `src/config.py`:

| Parameter     | Value | Description             |
| ------------- | ----- | ----------------------- |
| BLOCK_SIZE    | 8     | Context window size     |
| EMB_DIM       | 64    | Embedding dimension     |
| HIDDEN_SIZE   | 256   | GRU hidden size         |
| BATCH_SIZE    | 256   | Training batch size     |
| EPOCHS        | 10000 | Training iterations     |
| LEARNING_RATE | 0.001 | Optimizer learning rate |

---

## 🛠️ How to Run

### 1. Install dependencies

```
pip install -r requirements.txt
```

### 2. Train the model

```
python -m src.train
```

### 3. Generate names

```
python -m src.generate
```

---

## 🎛️ Developer Controls

You can easily experiment by modifying:

* `BLOCK_SIZE` → Longer context = better coherence
* `HIDDEN_SIZE` → Larger model capacity
* `EPOCHS` → Training duration
* Sampling behavior → modify generation logic

> ⚠️ Temperature scaling is not currently implemented but can be added for better control over randomness.

---

## 📁 Project Structure

```
kannada-name-generator/
│
├── data/raw/              # Raw Kannada name datasets
├── models/                # Saved trained model
├── notebooks/             # Training experiments
├── src/
│   ├── config.py          # Hyperparameters
│   ├── dataset.py         # Data preprocessing
│   ├── model.py           # GRU model definition
│   ├── train.py           # Training loop
│   └── generate.py        # Name generation
│
├── requirements.txt
└── README.md
```

---

## 🚧 Limitations

* No temperature control in sampling
* Limited dataset size
* Occasional invalid Unicode combinations
* Single-layer GRU limits long-range learning

---

## 🔮 Future Improvements

* Add **temperature-based sampling**
* Use **LSTM / Transformer models**
* Expand dataset with larger corpus
* Add **web UI for real-time generation**
* Implement **beam search decoding**

---

## 📌 Conclusion

This project demonstrates how a relatively simple GRU-based model can learn linguistic patterns and generate meaningful text in a regional language like Kannada.

It highlights:

* Sequence modeling fundamentals
* Character-level NLP
* Practical deep learning pipeline design

---

## 👤 Author

**Nishanth Antony**

---
