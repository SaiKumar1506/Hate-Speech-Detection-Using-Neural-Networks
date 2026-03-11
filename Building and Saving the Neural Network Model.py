import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report
import pickle

# File Paths
INPUT_FILE = 'cleaned_hate_dataset.csv'
OUTPUT_FILE = 'hate_speech_model.pkl'

def train_model():
    """Main function to train and save the hate speech classification model."""
    print("--- Starting Model Training ---")
    try:
        # Task 1: Load the Data
        # TODO: Load the INPUT_FILE into a pandas DataFrame.
        # df = ...
        df=pd.read_csv(INPUT_FILE)
        
        
        # Task 2: Prepare Features and Target
        # TODO: Assign the 'cleaned_tweet' column to X and 'class' to y.
        # X = ...
        # y = ...
        X,y=df['cleaned_tweet'],df['class']

        # Task 3: Create Training and Testing Sets
        # TODO: Use train_test_split. Use an 80/20 split and set random_state=42.
        # X_train, X_test, y_train, y_test = ...
        X_train, X_test, y_train, y_test = train_test_split(
                                                X,
                                                y,
                                                test_size=0.2,
                                                random_state=42,
                                                stratify=y
                                            )
        # Task 4: Vectorize the Text
        # TODO: Initialize a TfidfVectorizer.
        vectorizer =TfidfVectorizer(
                        max_features=5000,
                        ngram_range=(1,2),
                        stop_words='english'
                    )
        
        # TODO: Fit the vectorizer on X_train and then transform both X_train and X_test.
        X_train_vec = vectorizer.fit_transform(X_train)
        X_test_vec = vectorizer.transform(X_test)

        # Task 5: Build and Train the Neural Network
        # TODO: Initialize an MLPClassifier with the following hyperparameters:
        # One hidden layer with 64 neurons.
        # ReLU activation function for hidden layers.
        # Adam optimizer for stochastic gradient-based optimization.
        # alpha = 0.001
        # Learning rate = 0.01
        # Maximum of 40 iterations (epochs) for training.
        # Stops training early if validation score does not improve for 10 consecutive epochs.
        # 20% of the training data is held out for validation(validation_fraction=0.2).
        # random_state = 42
        # verbose = True

        model = MLPClassifier(
            hidden_layer_sizes=(128,64),
            activation='relu',
            solver='adam',
            alpha=0.0005,
            learning_rate_init=0.001,
            max_iter=500,
            early_stopping=True,
            validation_fraction=0.2,
            random_state=42,
            verbose=True

        )
        model.fit(X_train_vec,y_train)

        # Task 6: Evaluate Performance
        # TODO: Make predictions on the test data.
        predictions = model.predict(X_test_vec)
        
        # TODO: Print classification report and accuracy score.
        print(classification_report(y_test,predictions))
        accuracy = accuracy_score(y_test,predictions)
        print(f"Test Accuracy: {accuracy:.4f}")

        # Task 7: Save the Artifacts
        # TODO: Create a dictionary containing the fitted vectorizer and trained model.
        artifacts = {'vectorizer': vectorizer, 'model': model}
        
        # TODO: Use pickle to save the artifacts dictionary to the OUTPUT_FILE.
        with open(OUTPUT_FILE,'wb') as f:
             pickle.dump(artifacts,f)

        print(f"--- Model and Vectorizer saved successfully to {OUTPUT_FILE}! ---")
    except FileNotFoundError:
        print(f"Error: The input file '{INPUT_FILE}' was not found.")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")


# Prediction Example (This part is complete for you)

def clean_text(text):
    """Simple preprocessing: lowercase and remove non-letters"""
    return re.sub(r'[^a-z\s]', '', text.lower())

def run_prediction_example():
    """Loads the saved model and runs predictions on sample tweets."""
    print("\n--- Running Prediction Example ---")
    try:
        with open(OUTPUT_FILE, 'rb') as f:
            artifacts = pickle.load(f)
        
        vectorizer = artifacts['vectorizer']
        model = artifacts['model']
        
        sample_tweets = [
            "I hate you so much! You're the worst person ever.",
            "Check out my new blog post at http://example.com",
            "Had a great time at the concert last night!"
        ]
        
        for tweet in sample_tweets:
            cleaned_tweet = clean_text(tweet)
            tweet_vec = vectorizer.transform([cleaned_tweet])
            prediction = model.predict(tweet_vec)[0]  # [0] to get single label
            
            print(f"\nTweet: '{tweet}'")
            print(f"Predicted Class: {prediction}")
            
    except FileNotFoundError:
        print(f"Could not load '{OUTPUT_FILE}'. Please train the model first by running the script.")
    except Exception as e:
        print(f"An error occurred during prediction: {e}")

if __name__ == '__main__':
    train_model()
    run_prediction_example()
