# Wine Reviews Classification Using Deep Learning

A Python-based machine learning project that uses natural language processing (NLP) and deep learning to predict wine rating categories from written wine descriptions.

The project implements and compares two neural network approaches: a pre-trained text embedding model and a Long Short-Term Memory (LSTM) model.

## 1. Project Overview

Wine reviews contain textual descriptions that communicate information about a wine's characteristics, flavours, aromas and overall quality.

This project explores whether these written descriptions can be used to predict the rating category assigned to a wine.

The classification task is defined as a binary prediction problem:

- **Class 1:** Wine ratings of 90 points or higher.
- **Class 0:** Wine ratings below 90 points.

The models learn patterns from the descriptions and use those patterns to predict the corresponding rating category.

## 2. Project Objectives

- Load and explore a wine reviews dataset.
- Clean and prepare the data for machine learning.
- Examine the distribution of wine ratings.
- Convert numerical wine ratings into binary classification labels.
- Transform textual descriptions into numerical representations.
- Build and train neural network classification models.
- Evaluate model performance using accuracy and loss.
- Compare text embedding and LSTM approaches.

## 3. Technologies and Libraries

| Technology | Purpose |
|---|---|
| Python 3 | Main programming language. |
| Jupyter Notebook / Google Colab | Interactive development and execution environment. |
| NumPy | Numerical operations and dataset splitting. |
| Pandas | Loading, cleaning and manipulating datasets. |
| Matplotlib | Creating graphs and visualizing data. |
| TensorFlow | Building and training deep learning models. |
| TensorFlow Hub | Providing a pre-trained text embedding model. |
| Keras | Defining neural network layers, optimizers and training configurations. |

## 4. Dataset

The project uses a CSV dataset named `wine-reviews.csv`.

Get File: https://drive.google.com/file/d/1fakbbdmqXLY8cyQdbd2kbHDQaN_XzCQb/view?usp=drive_link

The dataset contains information about different wines, including their written reviews, ratings, prices and origins.

### Selected dataset columns

| Column | Description |
|---|---|
| `country` | Country where the wine originates. |
| `description` | Written description of the wine. |
| `points` | Numerical rating assigned to the wine. |
| `price` | Price of the wine. |
| `variety` | Type or variety of wine. |
| `winery` | Name of the wine producer. |

Only the selected columns are loaded into the initial Pandas DataFrame.

## 5. Data Preprocessing

Before training the models, the dataset undergoes several preparation steps.

### 5.1 Data Loading

Pandas is used to load the CSV file:

```python
df = pd.read_csv(
    "wine-reviews.csv",
    usecols=[
        'country',
        'description',
        'points',
        'price',
        'variety',
        'winery'
    ]
)
```

The `usecols` parameter limits the imported data to the columns required for the project.

### 5.2 Data Inspection

The `head()` method displays the first five records:

```python
df.head()
```

This helps inspect the structure and contents of the dataset.

### 5.3 Handling Missing Values

Records without a wine description or rating are removed:

```python
df = df.dropna(subset=["description", "points"])
```

This ensures that the models receive the textual descriptions and rating information required for classification.

### 5.4 Data Visualization

Matplotlib is used to create a histogram of wine ratings:

```python
plt.hist(df.points, bins=20)
plt.title("Points histogram")
plt.ylabel("N")
plt.xlabel("Points")
plt.show()
```

The histogram illustrates the distribution and frequency of wine ratings in the dataset.

### 5.5 Binary Classification Labels

The original numerical ratings are converted into binary labels:

```python
df["label"] = (df.points >= 90).astype(int)
df = df[["description", "label"]]
```

The classification rules are:

- Ratings of 90 or higher receive a label of `1`.
- Ratings below 90 receive a label of `0`.

The resulting dataset contains only the wine description and its corresponding classification label.

### 5.6 Dataset Splitting

The dataset is shuffled and divided into three subsets:

```python
train, val, test = np.split(
    df.sample(frac=1),
    [int(0.8 * len(df)), int(0.9 * len(df))]
)
```

The dataset is divided as follows:

| Dataset | Percentage | Purpose |
|---|---:|---|
| Training | 80% | Used to train the models. |
| Validation | 10% | Used to monitor performance during training. |
| Testing | 10% | Used to evaluate final model performance. |

### 5.7 TensorFlow Dataset Preparation

A custom function converts Pandas DataFrames into TensorFlow Datasets.

```python
def df_to_dataset(dataframe, shuffle=True, batch_size=1024):
    df = dataframe.copy()
    labels = df.pop('label')
    df = df["description"]

    ds = tf.data.Dataset.from_tensor_slices((df, labels))

    if shuffle:
        ds = ds.shuffle(buffer_size=len(dataframe))

    ds = ds.batch(batch_size)
    ds = ds.prefetch(tf.data.AUTOTUNE)

    return ds
```

The function:

- Separates descriptions from their labels.
- Converts the data into a TensorFlow Dataset.
- Shuffles the records when enabled.
- Groups records into batches of 1,024.
- Uses prefetching to improve data-loading efficiency.

The resulting datasets are used for training, validation and testing.

## 6. Model Development

Two deep learning approaches are implemented and evaluated.

### 6.1 Model One: Pre-trained Text Embedding

The first model uses a pre-trained language embedding from TensorFlow Hub.

**Embedding model:**

`https://tfhub.dev/google/nnlm-en-dim50/2`

The embedding model converts written descriptions into numerical vectors containing 50 dimensions.

These numerical representations allow the neural network to process textual information.

**Model architecture:**

1. TensorFlow Hub text embedding layer.
2. Dense layer with 16 neurons and ReLU activation.
3. Dropout layer with a rate of 0.4.
4. Second Dense layer with 16 neurons and ReLU activation.
5. Second Dropout layer with a rate of 0.4.
6. Output Dense layer with one neuron and sigmoid activation.

**Compilation configuration:**

| Parameter | Configuration |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | Binary Crossentropy |
| Evaluation metric | Accuracy |
| Training epochs | 5 |

The embedding layer is configured as trainable, allowing its parameters to be updated during model training.

### 6.2 Model Two: LSTM Network

The second model uses a Long Short-Term Memory (LSTM) neural network.

LSTM is a type of recurrent neural network designed to learn patterns and relationships in sequential data, including text.

The model processes wine descriptions through several layers.

**Model architecture:**

1. **TextVectorization:** Converts words into numerical token sequences. The vocabulary is limited to 2,000 tokens.
2. **Embedding:** Converts tokens into 32-dimensional numerical representations.
3. **LSTM:** Uses 32 units to learn sequential patterns in the text.
4. **Dense:** Uses 32 neurons with ReLU activation.
5. **Dropout:** Applies a dropout rate of 0.4 to reduce overfitting.
6. **Output Dense:** Uses one neuron with sigmoid activation for binary classification.

**Compilation configuration:**

| Parameter | Configuration |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | Binary Crossentropy |
| Evaluation metric | Accuracy |
| Training epochs | 5 |

The LSTM model learns from the numerical text sequences and produces a probability for the positive classification.

## 7. Model Training and Evaluation

Both models are trained using the training dataset for five epochs.

The validation dataset is supplied during training to monitor the models' performance on data not used for updating their weights.

The testing dataset is then used to evaluate the trained models.

### 7.1 Text Embedding Model Results

| Epoch | Training Accuracy | Validation Accuracy |
|---|---:|---:|
| 1 | 66.25% | 78.62% |
| 2 | 79.71% | 81.85% |
| 3 | 83.36% | 82.48% |
| 4 | 85.10% | 82.74% |
| 5 | 86.13% | 82.85% |

**Final test results:**

- Test loss: 0.3726
- Test accuracy: 83.26%

### 7.2 LSTM Model Results

| Epoch | Training Accuracy | Validation Accuracy |
|---|---:|---:|
| 1 | 72.13% | 82.33% |
| 2 | 83.53% | 83.49% |
| 3 | 84.42% | 83.83% |
| 4 | 84.77% | 83.85% |
| 5 | 84.95% | 83.85% |

**Final test results:**

- Test loss: 0.3492
- Test accuracy: 84.07%

## 8. Model Comparison

The final testing results show that the LSTM model achieved slightly higher accuracy than the pre-trained embedding model.

| Evaluation Metric | Embedding Model | LSTM Model |
|---|---:|---:|
| Test Accuracy | 83.26% | 84.07% |
| Test Loss | 0.3726 | 0.3492 |

The LSTM achieved approximately 0.81 percentage points higher test accuracy.

Both models demonstrated the ability to learn patterns from wine descriptions and classify wines into the defined rating categories.

## 9. Installation and Requirements

The project requires Python 3 and the following libraries:

```bash
pip install numpy pandas matplotlib tensorflow tensorflow-hub tf-keras
```

## 10. Running the Project

### Using Google Colab

1. Open Google Colab.
2. Upload `freecodecamp-tutorial.ipynb`.
3. Upload `wine-reviews.csv` to the notebook's session storage.
4. Install any missing dependencies if necessary.
5. Execute the notebook cells sequentially.
6. Allow the models to complete their training.
7. Review the evaluation results.

### Using Jupyter Notebook

1. Clone or download the repository.
2. Install the required dependencies.
3. Place `wine-reviews.csv` in the notebook's working directory.
4. Open `freecodecamp-tutorial.ipynb`.
5. Run the notebook cells in order.

**Note:** The pre-trained TensorFlow Hub embedding requires an internet connection to retrieve the model when it is not already cached.

## 11. Project Structure

```text
Wine-Reviews-Classification/
│
├── freecodecamp-tutorial.ipynb
├── wine-reviews.csv
└── README.md
```

## 12. Key Learning Outcomes

Through this project, the following concepts are explored:

- Loading and inspecting datasets using Pandas.
- Handling missing values and preparing data.
- Understanding DataFrames and TensorFlow Datasets.
- Visualizing numerical data using Matplotlib.
- Converting numerical ratings into binary classification labels.
- Splitting datasets into training, validation and testing subsets.
- Understanding text vectorization and word embeddings.
- Working with pre-trained language models.
- Building neural networks using Keras.
- Understanding LSTM networks and sequential text processing.
- Training and evaluating deep learning models.
- Comparing model performance using accuracy and loss.

## 13. Limitations and Future Improvements

Potential improvements include:

- Experimenting with different model architectures.
- Increasing the number of training epochs.
- Adjusting batch sizes and learning rates.
- Exploring larger text vocabularies.
- Evaluating precision, recall and F1-score.
- Testing the models with new wine descriptions.
- Investigating class imbalance in the dataset.

## Author

Developed as a practical Python, natural language processing and deep learning project.
