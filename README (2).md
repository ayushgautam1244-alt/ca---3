# Product Review Sentiment Analysis using LSTM and BERT

## Overview

This project focuses on performing Sentiment Analysis on product reviews using Natural Language Processing (NLP) and Deep Learning.

The objective is to classify customer reviews into three sentiment categories: Negative, Neutral and Positive.

Two different Deep Learning approaches are implemented and compared:

- Bidirectional LSTM
- Fine-tuned BERT Transformer

The project also explores class imbalance, transfer learning, model optimization and deployment performance.

## Objectives

- Perform sentiment analysis on real-world product reviews.
- Understand text preprocessing and tokenization.
- Handle imbalanced sentiment classes.
- Build a Bidirectional LSTM model.
- Fine-tune a pre-trained BERT model.
- Compare LSTM and BERT performance.
- Analyze the effect of training data size.
- Compare model size and CPU inference speed.
- Apply dynamic INT8 quantization to BERT.
- Build a function for predicting sentiment on new reviews.

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- TensorFlow
- Keras
- PyTorch
- Hugging Face Transformers
- Scikit-learn
- Jupyter Notebook

## Dataset

**Product Reviews Dataset**

The project uses the `1429_1.csv` dataset containing product reviews and customer ratings.

Original dataset size: 34,660 rows and 21 columns.

The following columns are selected:

- `reviews.text`: Customer review text
- `reviews.title`: Review title
- `reviews.rating`: Customer rating

### Sentiment Mapping

Customer ratings are converted into three sentiment categories:

| Rating | Sentiment | Label |
|---|---|---|
| 1–2 Stars | Negative | 0 |
| 3 Stars | Neutral | 1 |
| 4–5 Stars | Positive | 2 |

After removing missing values and duplicate reviews, the dataset contains 34,626 records.

## Project Workflow

### 1. Data Exploration and Cleaning

- Loaded the product reviews dataset.
- Selected relevant review and rating columns.
- Checked missing values.
- Removed reviews with missing text or ratings.
- Removed duplicate reviews.
- Converted star ratings into sentiment labels.
- Analyzed sentiment distribution.
- Explored review length and word frequency.

### 2. Exploratory Data Analysis

Visualized:

- Star rating distribution
- Sentiment class distribution
- Review length distribution
- Review length by sentiment
- Most frequent words in each sentiment category
- Sample reviews from each sentiment class

The original dataset is highly imbalanced, with approximately 93% positive reviews.

### 3. Data Preparation

To reduce class imbalance and training time:

- Kept all negative reviews.
- Kept all neutral reviews.
- Sampled 3,000 positive reviews.
- Shuffled the combined dataset.
- Applied stratified train-validation-test splitting.
- Calculated class weights to give more importance to minority classes.

### Dataset Split

| Dataset | Records |
|---|---:|
| Training | 3,717 |
| Validation | 797 |
| Testing | 797 |
| Total | 5,311 |

The split follows a 70:15:15 ratio.

### 4. Sentiment Classification Using Bidirectional LSTM

Built a Bidirectional LSTM model using TensorFlow and Keras.

#### Architecture

- TextVectorization
- Embedding Layer (128 dimensions)
- Bidirectional LSTM (64 units)
- Dropout (0.4)
- Dense Layer (64 neurons)
- Dropout (0.3)
- Output Layer (3 classes)

#### Training Configuration

- Optimizer: Adam
- Learning Rate: 0.001
- Batch Size: 32
- Maximum Vocabulary: 20,000 tokens
- Sequence Length: 100
- Loss Function: Sparse Categorical Crossentropy
- Early Stopping: Enabled

Class weights are used during training to address class imbalance.

### 5. Sentiment Classification Using BERT

Implemented a fine-tuned BERT model using Hugging Face Transformers.

Pre-trained model: `bert-base-uncased`

BERT is used for contextual text representation and three-class sentiment classification.

#### Training Configuration

- Pre-trained Transformer: BERT Base Uncased
- Number of Classes: 3
- Learning Rate: 2e-5
- Batch Size: 16
- Epochs: 3
- Weight Decay: 0.01
- Warmup Steps: 10% of training steps
- Mixed Precision Training: FP16
- Evaluation Strategy: Per Epoch
- Best Model Selection: Macro F1

A custom WeightedTrainer is implemented using weighted Cross Entropy Loss to handle class imbalance.

Training was performed using a Google Colab T4 GPU.

### 6. Model Evaluation

Both models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Macro F1
- Confusion Matrix

Macro F1 is particularly important because it gives equal importance to Negative, Neutral and Positive classes.

### 7. Model Comparison

Compared LSTM and fine-tuned BERT based on:

- Overall Accuracy
- Macro F1
- Class-wise F1 Scores
- Training Time
- Confusion Matrices

Also examined reviews that were classified correctly by one model but incorrectly by the other.

### 8. Transfer Learning Experiment

Investigated how model performance changes with different amounts of training data.

Training sizes:

- 100 reviews
- 300 reviews
- 1,000 reviews
- Full training dataset

Compared LSTM and BERT using Macro F1.

This experiment demonstrates the benefits of pre-trained language models when training data is limited.

### 9. Model Optimization and Deployment

Explored model efficiency and CPU inference performance.

Techniques include:

- Converting BERT to FP32 for CPU inference.
- Dynamic INT8 quantization of Linear layers.
- Comparing model sizes.
- Measuring CPU inference latency.
- Comparing prediction accuracy.

Models compared:

- LSTM
- BERT
- BERT INT8

### 10. Sentiment Prediction on New Reviews

Implemented a `predict_sentiment()` function to classify new customer reviews.

Example reviews:

- "Battery dies in two hours, very disappointed."
- "It's okay, does the job but nothing special."
- "Love it, best purchase ever!"

The function returns probability scores for Negative, Neutral and Positive sentiments.

## Results

### Model Performance

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Bidirectional LSTM | 0.69 | 0.62 |
| Fine-tuned BERT | 0.75 | 0.71 |

BERT achieved better overall performance than LSTM on the test dataset.

### Class-wise F1 Scores

| Sentiment | LSTM | BERT |
|---|---:|---:|
| Negative | 0.53 | 0.66 |
| Neutral | 0.52 | 0.60 |
| Positive | 0.82 | 0.86 |

BERT performed better across all three sentiment categories.

## Visualizations

The notebook includes:

- Star rating distribution
- Sentiment distribution
- Review length analysis
- Most frequent words
- LSTM training and validation curves
- Model performance comparison
- Class-wise F1 comparison
- Normalized confusion matrices
- Transfer learning performance curves
- Model size comparison
- CPU inference latency comparison
- Sentiment prediction probability plots

## Installation and Setup

Clone the repository:

```bash
git clone <repository-url>
```

Navigate to the project directory:

```bash
cd <repository-folder>
```

Install the required libraries:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow torch transformers accelerate
```

## Dataset Setup

Download the product reviews dataset and place the CSV file in the notebook's working directory.

Required dataset filename:

```text
1429_1.csv
```

## Running the Project

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Open the sentiment analysis notebook and execute the cells sequentially.

**Note:** BERT fine-tuning is computationally intensive. A GPU-enabled environment such as Google Colab with a T4 GPU is recommended.

## Key Learnings

- Understanding Natural Language Processing.
- Converting customer ratings into sentiment labels.
- Handling imbalanced text classification datasets.
- Building Bidirectional LSTM architectures.
- Understanding contextual embeddings using BERT.
- Fine-tuning pre-trained Transformer models.
- Comparing traditional Deep Learning and transfer learning approaches.
- Understanding Macro F1 and class-wise evaluation.
- Exploring model quantization and inference optimization.
- Building a reusable sentiment prediction function.

## Conclusion

This project demonstrates how Deep Learning and Transformer-based models can be used to understand customer opinions from product reviews.

By comparing Bidirectional LSTM with fine-tuned BERT, the project highlights the advantages of transfer learning in text classification.

It also explores the practical aspects of deploying NLP models through quantization, inference benchmarking and reusable prediction functions.

---

**Author:** Ayush Pal

**Tools:** Python | TensorFlow | Keras | PyTorch | Hugging Face Transformers | Scikit-learn | Pandas | NumPy
