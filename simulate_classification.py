import os
import random
import numpy as np
import joblib
import pandas as pd

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)

# Define realistic ranges for school features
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

# Ensure feature order matches the model training
feature_order = list(ranges.keys())


def generate_schools(n=100):
    """Generate n random schools with realistic feature values."""
    data = []
    for _ in range(n):
        school = {feature: round(random.uniform(min_val, max_val), 2)
                  for feature, (min_val, max_val) in ranges.items()}
        data.append(school)
    return pd.DataFrame(data)


def main():
    # Load the trained model
    model_path = os.path.join(os.path.dirname(__file__), 'dt_classifier.joblib')
    model = joblib.load(model_path)

    # Generate 100 random schools
    num_schools = 100
    schools_df = generate_schools(num_schools)

    # Predict classifications
    features_array = schools_df[feature_order].values
    predictions = model.predict(features_array)

    # Add predictions to DataFrame
    schools_df['PREDICTED_CLASS'] = predictions

    # Show classification distribution
    print(f'=== Simulação de Classificação de {num_schools} Escolas ===\n')
    print('Distribuição das classificações:')
    print(schools_df['PREDICTED_CLASS'].value_counts())

    # Show first 10 schools with predictions
    print('\nPrimeiras 10 escolas e suas classificações:')
    print(schools_df[['QT_MAT_BAS', 'QT_MAT_FUND', 'QT_MAT_MED', 'PREDICTED_CLASS']].head(10).to_string(index=False))

    # Save results to CSV
    output_path = os.path.join(os.path.dirname(__file__), 'simulated_classifications.csv')
    schools_df.to_csv(output_path, index=False)
    print(f'\nResultados salvos em: {output_path}')


if __name__ == '__main__':
    main()
