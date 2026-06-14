import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


# ###Load Dataset

df = pd.read_csv(r"C:\Users\ajeed\OneDrive\Documents\Downloads\customer_churn.csv")
print(df.head())
print(df.info())
print(df.describe())


####Data Cleaning


print(df.isnull().sum())

df.drop_duplicates(inplace=True)


####Churn Distribution

sns.countplot(x='churn', data=df)
plt.title('Customer Churn Distribution')
plt.show()


#####Tenure vs Churn


sns.boxplot(x='churn', y='tenure', data=df)
plt.title('Tenure vs Churn')
plt.show()

####Monthly Charges vs Churn


sns.boxplot(x='churn', y='monthly_charges', data=df)
plt.title('Monthly Charges vs Churn')
plt.show()


###Contract Type Analysis

sns.countplot(x='contract', hue='churn', data=df)
plt.title('Contract Type vs Churn')
plt.show()

####Payment Method Analysis

plt.figure(figsize=(8,5))
sns.countplot(x='payment_method', hue='churn', data=df)
plt.title('Payment Method vs Churn')
plt.show()

####Internet Service Analysis

sns.countplot(x='internet_service', hue='churn', data=df)
plt.title('Internet Service vs Churn')
plt.show()

####Support Calls Analysis

sns.boxplot(x='churn', y='support_calls', data=df)
plt.title('Support Calls vs Churn')
plt.show()

####Correlation Heatmap

numeric_cols = ['tenure','monthly_charges','total_charges','support_calls']

corr = df[numeric_cols].corr()

plt.figure(figsize=(8,5))
sns.heatmap(corr, annot=True, cmap='coolwarm')
plt.title('Correlation Heatmap')
plt.show()

#####KPI Metrics


total_customers = len(df)

churned = len(df[df['churn']=='Yes'])

churn_rate = (churned / total_customers) * 100

print("Total Customers:", total_customers)
print("Churned Customers:", churned)
print("Churn Rate:", round(churn_rate,2), "%")

