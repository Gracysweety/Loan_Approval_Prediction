import os
import joblib
import pandas as pd

def predict_loan_status(input_data):
    # 1. Load our previously saved model
    model_path = os.path.join("models", "loan_model.pkl")
    
    if not os.path.exists(model_path):
        print("Error: Model not found! Please run train_model.py first.")
        return
        
    model = joblib.load(model_path)
    
    # 2. Convert the single applicant's data into a pandas DataFrame
    # Machine Learning models expect data in a table format, even for one person
    df = pd.DataFrame([input_data])
    
    # 3. Make the prediction!
    prediction = model.predict(df)
    
    # 4. Display the result
    # Our LabelEncoder turned 'Approved' into 1 and 'Rejected' into 0
    if prediction[0] == 1:
        print("\n🎉 RESULT: The Loan is APPROVED!")
    else:
        print("\n❌ RESULT: The Loan is REJECTED.")

if __name__ == "__main__":
    print("--- Loan Approval Predictor ---")
    print("Testing with a new applicant...\n")
    
    # We create a dictionary with a new applicant's details.
    # Note: We must use the encoded numbers just like our model learned
    # (e.g., Male = 1, Married = 1, Graduate = 0)
    new_applicant = {
        'Gender': 1,              # 1 for Male, 0 for Female
        'Married': 1,             # 1 for Yes, 0 for No
        'Dependents': 0,          # Number of dependents (0, 1, 2, 3)
        'Education': 0,           # 0 for Graduate, 1 for Not Graduate
        'Self_Employed': 0,       # 0 for No, 1 for Yes
        'ApplicantIncome': 6000,  # Applicant's monthly income
        'CoapplicantIncome': 2000,# Co-applicant's monthly income
        'LoanAmount': 150,        # Loan amount requested
        'Loan_Amount_Term': 360,  # Term in months (360 months = 30 years)
        'Credit_History': 1,      # 1 for Good credit, 0 for Bad credit
        'Property_Area': 2        # 2 for Urban, 1 for Semiurban, 0 for Rural
    }
    
    predict_loan_status(new_applicant)