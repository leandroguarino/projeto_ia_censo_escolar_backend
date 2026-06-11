import pandas as pd
import numpy as np
import random

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)

# Define realistic ranges based on the centroids from the notebook
ranges = {
    'QT_MAT_BAS': (50, 1000),
    'QT_MAT_INF': (0, 200),
    'QT_MAT_INF_CRE': (0, 50),
    'QT_MAT_INF_PRE': (0, 150),
    'QT_MAT_FUND': (0, 800),
    'QT_MAT_FUND_AI': (0, 400),
    'QT_MAT_FUND_AF': (0, 400),
    'QT_MAT_MED': (0, 600),
    'QT_MAT_PROF': (0, 100),
    'QT_MAT_PROF_TEC': (0, 100),
    'QT_MAT_EJA': (0, 200),
    'QT_DOC_INF': (0, 30),
    'QT_DOC_INF_CRE': (0, 10),
    'QT_DOC_INF_PRE': (0, 20),
    'QT_DOC_FUND': (0, 60),
    'QT_DOC_FUND_AI': (0, 30),
    'QT_DOC_FUND_AF': (0, 30),
    'QT_DOC_MED': (0, 60),
    'QT_DOC_PROF': (0, 60),
    'QT_DOC_PROF_TEC': (0, 60),
    'QT_DOC_EJA': (0, 30)
}

# Generate 30 random schools
num_schools = 30
data = []

for i in range(num_schools):
    school_data = {}
    for feature, (min_val, max_val) in ranges.items():
        # Generate random float value
        value = random.uniform(min_val, max_val)
        school_data[feature] = round(value, 2)
    data.append(school_data)

# Create DataFrame
df = pd.DataFrame(data)

# Save to CSV
output_path = 'sample_schools.csv'
df.to_csv(output_path, index=False)

print(f'CSV file generated: {output_path}')
print(f'Total schools: {num_schools}')
print(f'\nFirst 5 rows:')
print(df.head())
print(f'\nStatistics:')
print(df.describe())
