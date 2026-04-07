import pandas as pd
from sklearn.preprocessing import LabelEncoder

def load_data(path):
    df = pd.read_csv(path)

    df.drop(['RowNumber', 'CustomerId', 'Surname'], axis=1, inplace=True)

    le = LabelEncoder()
    df['Gender'] = le.fit_transform(df['Gender'])

    df = pd.get_dummies(df, columns=['Geography'], drop_first=True)

    return df