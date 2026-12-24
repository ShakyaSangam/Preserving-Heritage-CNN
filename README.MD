# 🏛️ Preserving Heritage: Enhancing Tourism with AI

An AI/ML Capstone Project that combines **Deep Learning, Computer Vision, Exploratory Data Analysis (EDA), and Recommendation Systems** to support historical heritage preservation and improve tourism experiences.

The project focuses on two major objectives:

- **Historical Structure Classification:** Developing a deep learning model using Transfer Learning (ResNet50) to identify different architectural structures from images.
- **Tourism Recommendation System:** Analyzing tourist preferences and developing a collaborative filtering recommendation engine to suggest other places worth visiting.

---

## 📌 Project Objectives

### Part 1: Historical Structure Classification

Develop an intelligent image classification model using TensorFlow and Keras to recognize different categories of historical architectural structures.

Key objectives:
- Explore and visualize sample images from each class.
- Prepare training, validation, and testing datasets.
- Identify and handle corrupted images.
- Implement Transfer Learning using ResNet50.
- Freeze pre-trained convolutional layers.
- Add custom dense layers and dropout for classification.
- Train and evaluate models with and without image augmentation.
- Compare model performance using accuracy, precision, recall, and F1-score.
- Visualize training and validation accuracy to identify potential overfitting.

### Part 2: Tourism Data Analysis & Recommendation System

Explore tourism-related datasets from Indonesia and develop a recommendation engine to help tourists discover places based on their interests and existing locations.

Key objectives:
- Perform data cleaning and preprocessing.
- Identify missing values, duplicates, and anomalies.
- Analyze tourist demographics and age distribution.
- Explore tourist locations and destination categories.
- Identify popular tourist attractions and highly rated destinations.
- Analyze tourism preferences across different cities.
- Build a collaborative filtering recommendation system using cosine similarity.

---

## 🧠 Part 1: Deep Learning – Historical Structure Classification

### Dataset Overview

The image classification task uses two datasets:

- **Structures_Dataset:** Training and validation images.
- **Dataset_test:** Images reserved for model evaluation.

The dataset contains 10 architectural structure categories.

| Class | Training + Validation | Testing |
|---|---:|---:|
| altar | 829 | 140 |
| apse | 514 | 57 |
| bell_tower | 1,059 | 170 |
| column | 1,919 | 210 |
| dome(inner) | 616 | 86 |
| dome(outer) | 1,177 | 168 |
| flying_buttress | 407 | 78 |
| gargoyle | 1,571 | 240 |
| stained_glass | 1,033 | 162 |
| vault | 1,110 | 164 |
| **Total** | **10,235** | **1,475** |

### Dataset Preparation

The training dataset was divided into:

- Training: 80% (8,188 images)
- Validation: 20% (2,047 images)
- Testing: 1,475 images

Dataset configuration:

- Image size: 224 × 224 pixels
- Batch size: 32
- Number of classes: 10
- Label encoding: Categorical
- Validation split: 20%

### Sample Image Visualization

Sample images from each architectural category were visualized using OpenCV and Matplotlib to understand the different structures and their visual characteristics.

<!-- Add your sample image visualization here -->

![Sample Images from Different Architectural Classes](images/sample-architectural-classes.png)

### Transfer Learning – ResNet50

The project uses **ResNet50**, a pre-trained convolutional neural network with ImageNet weights.

Instead of training an entire CNN from scratch, transfer learning allows the model to reuse previously learned image features.

Model architecture:

1. Pre-trained ResNet50 backbone.
2. Frozen convolutional layers.
3. Global Average Pooling layer.
4. Dense layer with 256 neurons and ReLU activation.
5. Dropout layer (0.3) for regularization.
6. Softmax output layer for 10-class classification.

### Data Augmentation

Two different models were trained to investigate the impact of image augmentation.

**Without Augmentation**

The original training images were used without applying additional transformations.

**With Augmentation**

The following transformations were applied during training:

- Random Horizontal Flip
- Random Rotation (0.1)
- Random Zoom (0.1)

These transformations introduce variations into training images and help the model learn more robust visual features.

### Image Augmentation Comparison

**Without Augmentation**

<!-- Replace with your original image -->

![Images Without Augmentation](images/without-augmentation.png)

**With Augmentation**

<!-- Replace with your augmented image -->

![Images With Augmentation](images/with-augmentation.png)

### Model Training Configuration

| Parameter | Value |
|---|---|
| Architecture | ResNet50 |
| Pre-trained Weights | ImageNet |
| Input Shape | 224 × 224 × 3 |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | Categorical Crossentropy |
| Metrics | Accuracy, Precision, Recall |
| Epochs | Up to 10 |
| Batch Size | 32 |
| Dropout | 0.3 |
| Early Stopping | Patience = 5 |
| Target Validation Accuracy | 97% |

Two callbacks were implemented:

- **StopAtAccuracy:** Stops training when validation accuracy reaches 97%.
- **EarlyStopping:** Monitors validation loss and stops training when it does not improve for five consecutive epochs, restoring the best weights.

### Model Performance Comparison

Both models were evaluated using the same testing dataset containing 1,475 images.

| Evaluation Metric | Without Augmentation | With Augmentation |
|---|---:|---:|
| Accuracy | **93%** | 91% |
| Weighted Precision | 93% | 92% |
| Weighted Recall | 93% | 91% |
| Weighted F1-Score | **93%** | 90% |

**Observation:**

The model without augmentation achieved better overall testing accuracy (93%) compared to the augmented model (91%).

This experiment demonstrates that data augmentation does not always improve model performance. Its effectiveness depends on the dataset, transformations, and model configuration.

### Training and Validation Accuracy

The training and validation accuracy curves were visualized for both models to compare learning behavior and investigate potential overfitting.

<!-- Add your training and validation accuracy comparison plot here -->

![Training and Validation Accuracy](images/training-validation-accuracy.png)

### Confusion Matrix

Confusion matrices were generated to understand how accurately the models classified individual architectural categories and to identify classes that were frequently misclassified.

<!-- Add your confusion matrix screenshots here -->

**Without Augmentation**

![Confusion Matrix Without Augmentation](images/confusion-matrix-without-augmentation.png)

**With Augmentation**

![Confusion Matrix With Augmentation](images/confusion-matrix-with-augmentation.png)

---

## 📊 Part 2: Tourism Data Analysis & Recommendation System

### Dataset Overview

Three datasets were used for tourism analysis:

| Dataset | Description |
|---|---|
| `user.csv` | Contains user demographic information, including user ID, location, and age. |
| `tourism_with_id.csv` | Contains tourist attraction information, including destination name, category, city, price, rating, and geographical coordinates. |
| `tourism_rating.csv` | Contains user IDs, place IDs, and user ratings used to develop the recommendation system. |

### Data Cleaning and Preprocessing

The following preprocessing operations were performed:

- Imported the tourism datasets using Pandas.
- Inspected dataset dimensions and data types.
- Checked for missing values and duplicate records.
- Removed duplicate entries.
- Removed unnecessary unnamed columns.
- Removed the coordinate column where separate latitude and longitude values were available.
- Investigated invalid and missing values in tourism attributes.

### Exploratory Data Analysis (EDA)

Several analyses were performed to understand tourist behavior and destination preferences.

**1. User Demographic Analysis**
- Analyzed the age distribution of tourists.
- Identified the locations from which tourists were coming.
- Examined the distribution of users who provided tourism ratings.

**2. Tourist Destination Analysis**
- Identified different categories of tourist attractions.
- Explored tourism destinations across Indonesian cities.
- Investigated highly rated tourist destinations.
- Analyzed destinations suitable for nature enthusiasts.

**3. Tourist Preference Analysis**
- Combined tourism destination information with user ratings.
- Identified the most popular tourist attractions.
- Compared destination popularity across cities.
- Investigated which tourism categories received the most user interest.

### Tourism Recommendation System

A collaborative filtering recommendation system was developed using **Cosine Similarity**.

The recommendation engine uses user ratings to identify similarities between tourist destinations.

Main implementation steps:

1. Combined tourism destination information with user ratings.
2. Created a User-Item Rating Matrix.
3. Calculated the average rating for each user.
4. Centered user ratings by subtracting individual user averages.
5. Replaced missing values with zero.
6. Calculated cosine similarity between tourist destinations.
7. Generated recommendations based on the similarity scores.

**Cosine Similarity Formula:**

\[
Similarity(A,B)=\frac{A\cdot B}{\|A\|\|B\|}
\]

The `recommendPlaces()` function accepts a tourist destination name and returns similar places to visit.

Example:

```python
recommendPlaces("Monumen Nasional", n=5)
```

The function returns up to five recommended tourist destinations based on similarity.

---

## 🛠️ Technologies & Libraries

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| TensorFlow | Deep learning framework |
| Keras | Neural network implementation |
| ResNet50 | Transfer learning architecture |
| OpenCV | Image processing and visualization |
| NumPy | Numerical operations |
| Pandas | Data manipulation and preprocessing |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Model evaluation and cosine similarity |
| PIL (Pillow) | Image handling and verification |
| Jupyter Notebook | Development and experimentation |

---

## 📂 Project Structure

```text
Preserving-Heritage/
│
├── images/
│   ├── sample-architectural-classes.png
│   ├── without-augmentation.png
│   ├── with-augmentation.png
│   ├── training-validation-accuracy.png
│   ├── confusion-matrix-without-augmentation.png
│   └── confusion-matrix-with-augmentation.png
│
├── preserving-heritage.ipynb
│
├── dataset/
│   ├── Structures_Dataset/
│   │   ├── altar/
│   │   ├── apse/
│   │   ├── bell_tower/
│   │   └── ...
│   │
│   ├── Dataset_test/
│   │   ├── altar/
│   │   ├── apse/
│   │   └── ...
│   │
│   └── Part2/
│       ├── user.csv
│       ├── tourism_with_id.csv
│       └── tourism_rating.csv
│
├── README.md
└── requirements.txt
```

*Note: The dataset directories are illustrative. The original datasets are not included in this repository.*

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
```

### 2. Navigate to the Project Directory

```bash
cd YOUR-REPOSITORY
```

### 3. Create a Virtual Environment (Optional)

```bash
python -m venv venv
```

Activate the environment:

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Prepare the Datasets

Download and extract the required datasets into the appropriate directories.

Update the dataset paths inside the notebook to match your local environment.

### 6. Run the Notebook

```bash
jupyter notebook preserving-heritage.ipynb
```

Run the notebook cells sequentially to reproduce the experiments and analysis.

---

## 🎯 Key Learnings

Through this project, I gained practical experience in:

- Building image classification models using CNN architectures.
- Applying transfer learning with pre-trained ResNet50.
- Understanding the impact of data augmentation on model performance.
- Preparing and managing image datasets.
- Handling corrupted images.
- Evaluating classification models using precision, recall, F1-score, and confusion matrices.
- Performing exploratory data analysis on real-world datasets.
- Understanding collaborative filtering and cosine similarity.
- Developing a basic recommendation engine using user-item interactions.

---

## 🔮 Future Improvements

- Fine-tune selected ResNet50 layers to improve classification performance.
- Experiment with alternative CNN architectures such as EfficientNet and MobileNet.
- Optimize image augmentation parameters.
- Improve model generalization through hyperparameter tuning.
- Deploy the image classification model through a web application or API.
- Develop an interactive tourism recommendation interface.
- Incorporate geographical distance and tourist preferences into recommendations.

---

## 👨‍💻 Author

**Sangam Shakya**

Computer Science Student | AI & Machine Learning Enthusiast

---

⭐ If you find this project interesting, feel free to explore the repository and share your feedback!