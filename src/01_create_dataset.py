import numpy as np
import pandas as pd

np.random.seed(42)

samples_per_class = 150
data = []

def generate_state(state):
    if state == "Relaxed":
        return [np.random.uniform(1,3),
                np.random.uniform(2,4),
                np.random.uniform(7,12),
                np.random.uniform(2,5)]
    elif state == "Focused":
        return [np.random.uniform(1,2),
                np.random.uniform(2,4),
                np.random.uniform(3,6),
                np.random.uniform(8,15)]
    elif state == "Fatigued":
        return [np.random.uniform(3,6),
                np.random.uniform(4,7),
                np.random.uniform(2,5),
                np.random.uniform(1,3)]
    elif state == "Stressed":
        return [np.random.uniform(1,3),
                np.random.uniform(3,6),
                np.random.uniform(2,4),
                np.random.uniform(10,18)]

states = ["Relaxed", "Focused", "Fatigued", "Stressed"]

for state in states:
    for _ in range(samples_per_class):
        data.append(generate_state(state) + [state])

df = pd.DataFrame(data, columns=["delta","theta","alpha","beta","label"])
df.to_csv("../data/eeg_band_dataset.csv", index=False)

print("Dataset created successfully!")
print(df.head())
