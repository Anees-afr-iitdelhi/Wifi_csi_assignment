''' Its csi-based location classification on Widar 3.0 data,
    We fitst parse CSI files then extract mean amplitude per subcarrier,
    We then train a Random Forest and finally report accuracy and confusion matrix'''

import os
import glob
import numpy as np
import csiread
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# datafolder path
DATA_DIR = "/Users/anees/Desktop/Assignment by temple/20181128/user6"

# We are using only 1 reciever data for sake of simplicity
files = sorted(glob.glob(os.path.join(DATA_DIR, "*-r1.dat")))
print(f"Found {len(files)} files")

X, y = [], []

for path in files:
    try:
        # Parsing the .dat file (Intel 5300 NIC format)
        csi_data = csiread.Intel(path, nrxnum=3, ntxnum=1)
        csi_data.read()
        csi = csi_data.get_scaled_csi()  # shape: (packets, 30 subcarriers, 3 rx, 1 tx)

        if csi.shape[0] < 10:  #  to skip the files with too few packets
            continue 

        amplitude = np.abs(csi[:, :, 0, 0])          
        feature = amplitude.mean(axis=0)              


        filename = os.path.basename(path)
        position_id = int(filename.split("-")[2])

        X.append(feature)
        y.append(position_id)
    except Exception as e:
        pass

X = np.array(X) #here X is features
y = np.array(y) #here y is location
print(f"Feature matrix shape: {X.shape}")
print(f"Unique positions: {sorted(set(y))}")

# 80/20 train/test spliting
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y # We can change test_size as well
)

# Training Random Forest
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Final evaluation
predictions = model.predict(X_test)
print(f"\nAccuracy: {accuracy_score(y_test, predictions):.3f}")
print("\nConfusion matrix:")
print(confusion_matrix(y_test, predictions))
