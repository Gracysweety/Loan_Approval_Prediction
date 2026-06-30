import os
import joblib
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

# Import our custom preprocessing function from the previous step
from src.preprocessing import load_and_preprocess

def train_and_evaluate():
    print("Starting Model Training...")
    
    # 1. Get the cleaned data
    dataset_path = os.path.join("data", "loan.csv")
    X_train, X_test, y_train, y_test = load_and_preprocess(dataset_path)

    # 2. Define the three algorithms we want to test
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42)
    }

    best_model_name = ""
    best_model = None
    best_accuracy = 0

    output_text = "Model Accuracy Results:\n------------------------\n"

    # 3. Train and test each model
    for name, model in models.items():
        # .fit() is where the actual learning happens!
        model.fit(X_train, y_train)
        
        # .predict() is where we test it on the 20% hidden data
        y_pred = model.predict(X_test)
        
        # Calculate how many predictions were correct
        accuracy = accuracy_score(y_test, y_pred)
        output_text += f"{name} Accuracy: {accuracy * 100:.2f}%\n"
        print(f"{name} trained. Accuracy: {accuracy * 100:.2f}%")

        # Keep track of the best performing model
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model = model
            best_model_name = name

    output_text += f"\nBest Model: {best_model_name} ({best_accuracy * 100:.2f}%)"
    print(f"\nWinner: {best_model_name} with {best_accuracy * 100:.2f}% accuracy!")

    # 4. Save the accuracy results to a text file
    with open(os.path.join("outputs", "model_accuracy.txt"), "w") as f:
        f.write(output_text)

    # 5. Save the best model to the 'models' folder using joblib
    model_path = os.path.join("models", "loan_model.pkl")
    joblib.dump(best_model, model_path)
    print(f"Best model saved successfully at: {model_path}")

    # 6. Generate and save the Confusion Matrix for the best model
    y_pred_best = best_model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred_best)
    
    # Draw the chart
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Rejected", "Approved"])
    disp.plot(cmap="Blues")
    plt.title(f"Confusion Matrix - {best_model_name}")
    
    # Save the chart as an image
    plt.savefig(os.path.join("outputs", "confusion_matrix.png"))
    print("Confusion matrix saved to 'outputs' folder.")
    print("-" * 30)

if __name__ == "__main__":
    train_and_evaluate()