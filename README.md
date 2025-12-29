Sure, here's a Markdown file containing the PowerPoint slides with information about the task, dataset, code (CNN+BiLSTM), and results:

# Visual Question Answering (VQA) using CNN+BiLSTM

## Task Introduction
- Visual Question Answering (VQA) is a challenging multimodal task that requires understanding both visual and textual information to answer questions about an image.
- The goal is to develop a model that can take an image and a question as input, and provide the correct answer.

## Problem Statement
- Given an image and a question about the image, predict the correct answer from a set of possible answers.
- This task requires the model to understand the visual content of the image, the semantics of the question, and their relationship to generate the appropriate answer.

## Dataset: EasyVQA
- The EasyVQA dataset consists of images and their corresponding questions and answers.
- Each image is paired with a question and a set of answer choices, with one correct answer.
- Example:
  - Image: A photo triangle shape with white background and filled with green color.
  - Question: What kind of shape the image contain?
  - Answers: triangle

## Data Loading
1. Load the training and test questions, answers, and image paths using the `easy_vqa` package.
2. Create a custom PyTorch dataset class `EasyVQADataset` to handle the data.
3. Preprocess the images using standard transforms (resize, normalize).
4. Create PyTorch DataLoader objects for training and testing.

## Model Architecture
### Baseline Model
- CNN for image feature extraction
- Word embedding and LSTM for question encoding
- Fusion layer to combine image and question features
- Classification layer to predict the answer

### Improved Model
- Enhanced CNN with batch normalization
- Bi-LSTM for question encoding
- Additional LSTM layer for deeper question representation
- Fusion layer to combine image and question features
- Classification layer to predict the answer

![Baseline Model](baseline_model.png)
![Improved Model](improved_model.png)

## Idea Behind Fusion
- The fusion layer combines the image features and the question features to produce a joint representation.
- This allows the model to learn the relationship between the visual information and the textual information to generate the correct answer.
- The fusion layer uses a series of linear, activation, and normalization layers to transform and integrate the image and question features.

## Results
- Baseline Model:
  - Train Accuracy: 86%
  - Validation Accuracy: 31%
  - Test Accuracy: 41%
- Improved Model:
  - Train Accuracy: 98%
  - Validation Accuracy: 23%
  - Test Accuracy: 25%

## Conclusion
- The baseline model with CNN and LSTM achieved better test accuracy compared to the improved model with additional components.
- The improved model seems to be overfitting the training data, despite the regularization techniques used.
- Further improvements could focus on:
  - Increasing dataset size and diversity
  - Reducing model complexity
  - Tuning hyperparameters


## Why Bi-LSTM has different size

I'll help you understand the Bi-LSTM implementation in your improved model and break down the dimensions.

Let's analyze the Bi-LSTM layers step by step:



```mermaid
flowchart TD
    subgraph "Input Question"
        A[Word Embeddings]
        B[embed_size dimensions]
    end

    subgraph "First Bi-LSTM Layer"
        C[Forward LSTM]
        D[Backward LSTM]
        E[Concatenated Output]
    end

    subgraph "Second Bi-LSTM Layer"
        F[Forward LSTM]
        G[Backward LSTM]
        H[Concatenated Output]
    end

    subgraph "Final Features"
        I[CNN Features: 256]
        J[LSTM1 Final State: hidden_size * 2]
        K[LSTM2 Final State: hidden_size * 2]
        L[Concatenated: 256 + hidden_size * 4]
    end

    A --> B
    B --> C
    B --> D
    C & D --> E
    E --> F
    E --> G
    F & G --> H
    I & J & K --> L

```

Let's break down each component:

1. First Bi-LSTM Layer (self.lstm1):
```python
self.lstm1 = nn.LSTM(embed_size, hidden_size, batch_first=True, bidirectional=True)
```
- Input: `embed_size` (e.g., 300)
- Each direction outputs `hidden_size` (e.g., 512)
- Since it's bidirectional, the output is concatenated to `hidden_size * 2` (e.g., 1024)

2. Second Bi-LSTM Layer (self.lstm2):
```python
self.lstm2 = nn.LSTM(hidden_size * 2, hidden_size, batch_first=True, bidirectional=True)
```
- Input: `hidden_size * 2` (from first layer's concatenated output)
- Each direction outputs `hidden_size`
- Final output is again concatenated to `hidden_size * 2`

3. Fusion Layer:
```python
nn.Linear(256 + hidden_size * 4, 512)
```
The input dimension `256 + hidden_size * 4` comes from:
- 256: CNN features from image processing
- `hidden_size * 4`: Concatenation of both LSTM layers' final states
  - LSTM1 final state: `hidden_size * 2` (bidirectional)
  - LSTM2 final state: `hidden_size * 2` (bidirectional)

Here's a concrete example with dimensions:
```python
# Assuming batch_size=32, seq_length=10, embed_size=300, hidden_size=512

# Word embeddings
embedded = self.embedding(question)  # Shape: [32, 10, 300]

# First Bi-LSTM
lstm_out1, _ = self.lstm1(embedded)  
# lstm_out1 shape: [32, 10, 1024] (512*2 due to bidirectional)

# Second Bi-LSTM
lstm_out2, _ = self.lstm2(lstm_out1)  
# lstm_out2 shape: [32, 10, 1024] (512*2 due to bidirectional)

# Get final states
lstm1_final = lstm_out1[:, -1, :]  # Shape: [32, 1024]
lstm2_final = lstm_out2[:, -1, :]  # Shape: [32, 1024]

# CNN features
img_features = self.cnn(image)  # Shape: [32, 256]

# Concatenate all features
combined = torch.cat([img_features, lstm1_final, lstm2_final], dim=1)
# Shape: [32, 256 + 1024 + 1024] = [32, 2304]
```

The key benefits of this architecture are:
1. Bidirectional processing captures context from both directions
2. Two-layer LSTM allows for hierarchical feature extraction
3. Concatenating outputs from both LSTM layers preserves information at different levels of abstraction
4. Combining with CNN features allows the model to consider both visual and textual information

Would you like me to explain any specific part in more detail?