# Fake News Detection

A Python project for fake news analysis with two parts:

- A Flask web app (`app.py`) that analyzes article text locally using rule-based NLP credibility signals.
- A machine learning training script (`FakeNewsDetection.py`) that trains and compares Logistic Regression, Naive Bayes, and Random Forest models using TF-IDF features.

## Project Structure

- `app.py` - Flask web application for local fake news analysis
- `FakeNewsDetection.py` - training and evaluation script for ML models
- `Fake.csv` - fake news dataset
- `True.csv` - real news dataset
- `model/` - saved trained model, TF-IDF vectorizer, and accuracy chart
- `confusion_Logistic_Regression.png` - confusion matrix for Logistic Regression
- `confusion_Naive_Bayes.png` - confusion matrix for Naive Bayes
- `confusion_Random_Forest.png` - confusion matrix for Random Forest

## Features

- Local text analysis with no API key required
- Text preprocessing and TF-IDF feature extraction
- Comparison of multiple machine learning classifiers
- Saved best model and vectorizer for reuse
- Confusion matrix visualizations for each trained model
- Simple Flask interface for testing article text

## Technologies Used

- Python
- Flask
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the web app:

```bash
python app.py
```

4. Open `http://127.0.0.1:5000` in your browser.

## Train the Models

To retrain the machine learning models and regenerate the saved outputs:

```bash
python FakeNewsDetection.py
```

This script will:

- load `Fake.csv` and `True.csv`
- clean and split the data
- train Logistic Regression, Naive Bayes, and Random Forest models
- save confusion matrix images
- save the best model and TF-IDF vectorizer inside `model/`

## Results

Current saved evaluation assets include:

- Logistic Regression confusion matrix
- Naive Bayes confusion matrix
- Random Forest confusion matrix
- Accuracy comparison chart in `model/accuracy_comparison.png`

## Notes

- The repository is relatively large because it includes datasets and trained model files.
- If you want a smaller GitHub repository later, you can remove the CSV files and model artifacts and document the download steps instead.

## License

This project is for academic and educational use.
