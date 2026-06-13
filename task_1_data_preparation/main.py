import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

df = pd.read_csv("Telco_Customer_Churn_Dataset.csv")
print("\nExploration: \n")
print(df.shape)
print(df.info())
print(df.head())

print("\nchecking missing values :\n ")
print(df.isnull().sum())
print("\nBlank values in TotalCharges:\n",(df['TotalCharges'].astype(str).str.strip() == '').sum())

# Handle missing values
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.dropna(inplace=True)

# Remove ID column
df.drop('customerID', axis=1, inplace=True)

# Encode categorical variables
binary_cols = ['gender', 'Partner', 'Dependents',
               'PhoneService', 'PaperlessBilling', 'Churn']

le = LabelEncoder()

for col in binary_cols:
    df[col] = le.fit_transform(df[col])

df = pd.get_dummies(df, drop_first=True)

#splitting dataset

x = df.drop('Churn', axis=1)
y = df['Churn']

x_train, x_test, ytrain, ytest = train_test_split(x,y, test_size=0.2, random_state=42)

print(x_train.shape, x_test.shape)