# 🛡️ Hate Speech Detection with Machine Learning
Detecting hate speech and offensive language in tweets using 4 machine learning algorithms. Achieved 99.49% accuracy with Random Forest on 31,962 labeled tweets.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)
![Status](https://img.shields.io/badge/Status-Complete-success.svg)

## 🔍 Overview
Binary classification project detecting hate speech in Twitter data. Implements end-to-end ML pipeline with text preprocessing, feature extraction using TF-IDF, and comprehensive model comparison.

**Key Achievement: 99.49% accuracy, 0.98 ROC-AUC, 0.9949 F1-Score**

## 📊 The Challenge: Imbalanced Dataset
The original dataset had severe class imbalance (93% No Hate Speech, 7% Hate Speech), which was addressed through upsampling:

![Class Distribution](results/figures/01_class_distribution.png)

*Left: Original imbalanced distribution | Right: Balanced dataset after upsampling*

## 📊 Dataset
- **Source:** [Twitter Sentiment Analysis Dataset (GitHub)](https://github.com/dD2405/Twitter_Sentiment_Analysis)
- **Size:** 31,962 labeled tweets (training), 17,197 unlabeled tweets (test)
- **Target:** Binary (Hate Speech: 1, No Hate Speech: 0)
- **Features:** Tweet text with racist or sexist content detection

## 🛠️ Methodology

### Data Preprocessing
- **Class Imbalance:** Upsampling minority class (7% → 50%)
- **Text Cleaning:** Removed URLs, mentions, special characters, normalized whitespace
- **Feature Extraction:** TF-IDF vectorization with 5,000 max features
- **Train/Test Split:** 75% training, 25% validation

### Text Analysis
Word frequency analysis revealed clear linguistic patterns between classes:

![Bigram Analysis](results/figures/04_bigram_analysis.png)

*Most frequent bigrams in hate speech vs. non-hate speech tweets*

### Feature Importance
The model identified key predictive words:

![Top Predictive Words](results/figures/09_top_predictive_words.png)

*Top 20 words most strongly associated with each class*

**Hate Speech Indicators:** "white", "racist", "racism", "trump", "black", "women", "against"  
**Non-Hate Speech Indicators:** "orlando", "day", "life", "happy", "love", "healthy", "amazing"

## 🤖 Models Trained
1. **SGDClassifier** (Stochastic Gradient Descent with Hinge Loss)
2. **Naive Bayes** (MultinomialNB)
3. **Linear SVC** (Support Vector Classifier)
4. **Random Forest** ✓ Best Performer

## 📈 Results

| Model | Accuracy | Precision | Recall | F1-Score | Training Time (s) |
|-------|----------|-----------|--------|----------|-------------------|
| **Random Forest** | **99.49%** | **98.99%** | **100.00%** | **0.9949** | **0.97** |
| Linear SVC | 97.39% | 95.62% | 99.28% | 0.9741 | 0.32 |
| SGDClassifier | 94.53% | 92.79% | 96.44% | 0.9458 | 0.27 |
| Naive Bayes | 92.78% | 92.11% | 93.42% | 0.9276 | 0.26 |

### Performance Visualization

**Confusion Matrix (SGDClassifier):**

![Confusion Matrix](results/figures/06_confusion_matrix.png)

- True Negatives: 6,951 | True Positives: 7,096
- False Positives: 551 | False Negatives: 262
- **Overall Accuracy: 94.53%**

**ROC Curve:**

![ROC Curve](results/figures/07_roc_curve.png)

- **AUC = 0.98** - Excellent discrimination ability
- Model significantly outperforms random guessing

**Learning Curves:**

![Learning Curves](results/figures/10_learning_curves.png)

- Cross-Validation F1 Score: **95.14% (±0.27%)**
- Model shows good generalization with minimal overfitting

## 🖥️ How to Run

### 1. Clone Repository
```bash
git clone https://github.com/SergioSediq/hate-speech-detection-ml.git
cd hate-speech-detection-ml
```

### 2. Set Up Environment
```bash
# Create virtual environment
python -m venv venv

# Activate
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Get Dataset
```bash
# Download train.csv
curl -o data/train.csv https://raw.githubusercontent.com/dD2405/Twitter_Sentiment_Analysis/master/train.csv

# Download test.csv
curl -o data/test.csv https://raw.githubusercontent.com/dD2405/Twitter_Sentiment_Analysis/master/test.csv
```

Or download manually from [Kaggle](https://www.kaggle.com/datasets/arkhoshghalb/twitter-sentiment-analysis-hatred-speech)

### 4. Run Pipeline
```bash
python hate_speech_detection.py
```

**Expected Runtime:** ~2-3 minutes  
**Output:** All visualizations saved to `results/figures/`, metrics in console

## 📦 Technologies

**Core:** Python 3.8+, pandas, numpy, scikit-learn  
**Visualization:** matplotlib, seaborn, wordcloud  
**NLP:** TF-IDF vectorization, n-gram analysis  
**Model Persistence:** joblib

## 📁 Project Structure
```
hate-speech-detection-ml/
├── data/
│   ├── train.csv                   # Training dataset (31,962 tweets)
│   └── test.csv                    # Test dataset (17,191 tweets)
├── results/
│   ├── figures/                    # All visualizations
│   │   ├── 01_class_distribution.png
│   │   ├── 02_tweet_length_distribution.png
│   │   ├── 03_wordclouds.png
│   │   ├── 04_bigram_analysis.png
│   │   ├── 06_confusion_matrix.png
│   │   ├── 07_roc_curve.png
│   │   ├── 09_top_predictive_words.png
│   │   └── 10_learning_curves.png
│   ├── models/
│   │   └── hate_speech_model.pkl   # Trained model
│   ├── metrics/
│   │   ├── model_comparison.csv    # Detailed metrics
│   │   └── misclassifications.txt  # Error analysis
│   └── predictions/
│       └── test_predictions.csv    # Test set predictions
├── hate_speech_detection.py        # Main ML pipeline
├── requirements.txt
├── .gitignore
└── README.md
```

## 💡 Key Learnings
- Handling severely imbalanced text classification datasets
- Effective text preprocessing and cleaning techniques
- TF-IDF feature extraction for NLP tasks
- Model comparison using appropriate metrics (F1-score for imbalanced data)
- Feature importance analysis for interpretability
- Production-ready ML pipeline with organized outputs

## 🎯 Use Cases
- **Social Media Moderation:** Automatically flag offensive content
- **Content Filtering:** Pre-screen user-generated content
- **Research:** Analyze hate speech patterns and trends
- **Real-time Monitoring:** Detect emerging hate speech campaigns

## 🔮 Future Improvements
- [ ] Implement BERT/Transformer models for better context understanding
- [ ] Add multi-class classification (hate speech types)
- [ ] Deploy as REST API using Flask/FastAPI
- [ ] Add real-time streaming prediction capability
- [ ] Implement explainability features (LIME/SHAP)
- [ ] Cross-validation with multiple random states
- [ ] Hyperparameter tuning with GridSearchCV

## ⚠️ Known Limitations
- **Binary Classification Only:** Does not distinguish between types of hate speech
- **English Language:** Model trained only on English tweets
- **Context Limitations:** May miss sarcasm or context-dependent hate speech
- **Temporal Drift:** Hate speech language evolves; model may need retraining
- **False Positives:** May flag controversial but non-hateful political discourse

## 📖 Model Usage

### Load and Predict
```python
import joblib

# Load trained model
model = joblib.load("results/models/hate_speech_model.pkl")

# Predict new tweets
tweets = ["I love this beautiful day!", "offensive content here"]
predictions = model.predict(tweets)

# Get confidence scores
if hasattr(model, 'decision_function'):
    scores = model.decision_function(tweets)
else:
    scores = model.predict_proba(tweets)
```

### Using the Helper Function
```python
from hate_speech_detection import predict_new_tweet

# Predict single tweet
result, confidence = predict_new_tweet("Your tweet text here")
print(f"Prediction: {result} (Confidence: {confidence:.2f}%)")
```

## 📚 References
- Original article: [Hate Speech Detection Model by Aman Kharwal](https://thecleverprogrammer.com/2020/08/19/hate-speech-detection-model/)
- Dataset: [Twitter Sentiment Analysis (GitHub)](https://github.com/dD2405/Twitter_Sentiment_Analysis)
- Scikit-learn Documentation: [Text Feature Extraction](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction)

## 📧 Contact
**Sergio Sediq**  
📧 tunsed11@gmail.com  
🔗 [LinkedIn](https://linkedin.com/in/sedyagho) | [GitHub](https://github.com/SergioSediq)

## 📄 License
This project is licensed under the MIT License - see the LICENSE file for details.

---

⭐ **Star this repo if you found it helpful!**

*Built with ❤️ for safer online communities*