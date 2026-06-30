import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

def load_and_preprocess(file_path):
    print("Starting Data Preprocessing...")
    
    # 1. Load the dataset
    df = pd.read_csv(file_path)

    # 2. Drop unnecessary columns
    # Loan_ID is just a serial number, it doesn't help predict loan approval
    if 'Loan_ID' in df.columns:
        df = df.drop('Loan_ID', axis=1)
        
    # Drop the hidden index column if it exists
    if 'Unnamed: 0' in df.columns:
        df = df.drop('Unnamed: 0', axis=1)

    # 3. Handle Missing Values
    # For numbers, we fill empty spots with the 'median' (middle value)
    df['LoanAmount'] = df['LoanAmount'].fillna(df['LoanAmount'].median())
    df['Loan_Amount_Term'] = df['Loan_Amount_Term'].fillna(df['Loan_Amount_Term'].median())
    df['Credit_History'] = df['Credit_History'].fillna(df['Credit_History'].median())

    # For text categories, we fill empty spots with the 'mode' (most frequent value)
    for col in ['Gender', 'Married', 'Dependents', 'Self_Employed']:
        df[col] = df[col].fillna(df[col].mode()[0])

    # 4. Convert Text to Numbers (Encoding)
    # LabelEncoder turns categories into numbers (e.g., Yes = 1, No = 0)
    label_encoder = LabelEncoder()
    text_columns = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Property_Area', 'Loan_Status']

    for col in text_columns:
        if col in df.columns:
            df[col] = label_encoder.fit_transform(df[col])

    # 5. Split Data into Features (X) and Target (y)
    # X contains all the information, y is what we want to predict (Loan_Status)
    X = df.drop('Loan_Status', axis=1)
    y = df['Loan_Status']

    # 6. Train-Test Split
    # We use 80% of data to train the model, and hide 20% to test it later
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("Preprocessing completed successfully!")
    return X_train, X_test, y_train, y_test