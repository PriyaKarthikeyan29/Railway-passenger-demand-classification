
# RAILWAY PASSENGER DEMAND CLASSIFICATION
# KNN AND NAIVE BAYES


# MODULE 1: DATA PREPROCESSING

import pandas as pd
import matplotlib.pyplot as mp

# Read dataset
data = pd.read_csv(r'Indian_Railway_Footfall_2024.csv')

# Display all rows and columns
pd.set_option('display.max_rows', None)
pd.set_option('display.max_columns', None)

print("Original Dataset:")
print(data)

print("\nDataset Shape:")
print(data.shape)

# Find missing values
print("\nMissing Values:")
print(data.isnull().sum())

# Fill missing categorical values
data["State"] = data["State"].fillna("Unknown")
data["Zone"] = data["Zone"].fillna("Unknown")
data["Division"] = data["Division"].fillna("Unknown")

# Convert numerical columns
data["Revenue"] = pd.to_numeric(
    data["Revenue"], errors="coerce"
)

data["Passengers Footfall"] = pd.to_numeric(
    data["Passengers Footfall"], errors="coerce"
)

# Fill missing numerical values
data["Revenue"] = data["Revenue"].fillna(
    data["Revenue"].median()
)

data["Passengers Footfall"] = data["Passengers Footfall"].fillna(
    data["Passengers Footfall"].median()
)

# Remove extra spaces
data["State"] = data["State"].astype(str).str.strip()
data["Zone"] = data["Zone"].astype(str).str.strip()
data["Division"] = data["Division"].astype(str).str.strip()

# Create passenger demand categories
q1 = data["Passengers Footfall"].quantile(0.33)
q2 = data["Passengers Footfall"].quantile(0.66)

data["Demand"] = pd.cut(
    data["Passengers Footfall"],
    bins=[-float("inf"), q1, q2, float("inf")],
    labels=["Low", "Medium", "High"]
)

print("\nProcessed Dataset:")
print(data)

print("\nDemand Classification:")
print(data["Demand"].value_counts())

print("\nTotal Records:", len(data))


# MODULE 2: KNN AND NAIVE BAYES COMPARISON

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline

# Independent features
x = data[["State", "Zone", "Division", "Revenue",
         "Passengers Footfall"]]

# Target feature
y = data["Demand"]

# Split dataset
xtr, xts, ytr, yts = train_test_split(
    x, y, test_size=0.25, random_state=40,
    stratify=y
)

# One Hot Encoding
preprocess = ColumnTransformer(
    transformers=[
        ("encoding",
         OneHotEncoder(
             handle_unknown="ignore",
             sparse_output=False
         ),
         ["State", "Zone", "Division"])
    ],
    remainder="passthrough"
)
# KNN model
knn = make_pipeline(
    preprocess,
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=5)
)

# Naive Bayes model
nb = make_pipeline(
    preprocess,
    StandardScaler(),
    GaussianNB()
)

# Train KNN
knn.fit(xtr, ytr)

# Train Naive Bayes
nb.fit(xtr, ytr)

# Predict output
knn_pred = knn.predict(xts)
nb_pred = nb.predict(xts)

# Calculate accuracy
knn_acc = accuracy_score(yts, knn_pred)
nb_acc = accuracy_score(yts, nb_pred)

print("\n========== ACCURACY COMPARISON ==========")

print("KNN Accuracy:", round(knn_acc * 100, 2), "%")
print("Naive Bayes Accuracy:", round(nb_acc * 100, 2), "%")

# Compare algorithms
if knn_acc > nb_acc:
    print("\nKNN performs better")

elif nb_acc > knn_acc:
    print("\nNaive Bayes performs better")

else:
    print("\nBoth algorithms have equal accuracy")


# MODULE 3: ACCURACY BAR CHART

algorithms = ["KNN", "Naive Bayes"]

accuracy = [knn_acc * 100, nb_acc * 100]

# Draw bar chart
mp.bar(algorithms, accuracy, color=["blue", "green"])

# Display percentage values
for i in range(len(accuracy)):
    mp.text(
        i,
        accuracy[i] + 1,
        str(round(accuracy[i], 2)) + "%",
        ha="center"
    )

mp.title("KNN vs Naive Bayes Accuracy")
mp.xlabel("ML Algorithms")
mp.ylabel("Accuracy Percentage")

mp.ylim(0, 110)

mp.show()


# MODULE 4: NEW VALUE PREDICTION

# Select the better algorithm
if knn_acc > nb_acc:
    model = knn
    print("\nSelected Algorithm: KNN")

else:
    model = nb
    print("\nSelected Algorithm: Naive Bayes")

# Train selected model using all dataset records
model.fit(x, y)


# Get new user input
print("\n========== ENTER NEW STATION DETAILS ==========")

state = input("Enter State: ").strip()
zone = input("Enter Zone: ").strip()
division = input("Enter Division: ").strip()
revenue = float(input("Enter Revenue: "))
footfall = float(input("Enter Passengers Footfall: "))

# Create DataFrame
new = pd.DataFrame([{
    "State": state,
    "Zone": zone,
    "Division": division,
    "Revenue": revenue,
    "Passengers Footfall": footfall
}])

# Predict passenger demand
pred = model.predict(new)

print("\n========== PREDICTION RESULT ==========")

print("State:", state)
print("Zone:", zone)
print("Division:", division)
print("Revenue:", revenue)
print("Passengers Footfall:", footfall)

print("\nPredicted Passenger Demand:", pred[0])
