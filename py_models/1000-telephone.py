import os
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split

from py_models.base import WORKING_PATH



def create_data(df: pd.DataFrame):
    before_strs = df.before.astype(str).map(lambda s: s.strip())
    data = pd.DataFrame(index=df.index)
    data['num_chars'] = before_strs.map(lambda s: len(s))
    data['num_hyphen'] = before_strs.map(lambda s: len([t for t in s if t == '-']))
    data['num_space'] = before_strs.map(lambda s: len([t for t in s if t == ' ']))
    data['num_lparen'] = before_strs.map(lambda s: len([t for t in s if t == '(']))
    data['num_rparen'] = before_strs.map(lambda s: len([t for t in s if t == ')']))
    data['num_digit'] = before_strs.map(lambda s: len([t for t in s if t.isdigit()]))
    data['first_char'] = before_strs.map(lambda s: ord(s[0]))
    data['last_char'] = before_strs.map(lambda s: ord(s[-1]))
    data['all_digit'] = before_strs.map(lambda s: all([t.isdigit() for t in s]))
    return data, df['class'].isin(['TELEPHONE', 'DIGIT'])


def main():
    df = pd.read_csv(os.path.join(WORKING_PATH, 'telephone.csv'))
    df_train, df_valid = train_test_split(df, test_size=0.3, random_state=1)
    print(df_train.shape, df_valid.shape)
    X_train, y_train = create_data(df_train)
    X_valid, y_valid = create_data(df_valid)
    D_train = xgb.DMatrix(X_train, label=y_train)
    D_valid = xgb.DMatrix(X_valid, label=y_valid)

    params = {
        "objective": "binary:logistic",
        "eval_metric": "error",
        "eta": 0.02,
        "max_depth": 6
    }

    bst = xgb.train(dtrain=D_train, num_boost_round=50, evals=[(D_train, 'train'), (D_valid, 'valid')], params=params,
                    early_stopping_rounds=10)
    p_valid = (bst.predict(D_valid) > 0.5).astype(int)
    print(df_valid[p_valid != y_valid])


if __name__ == '__main__':
    main()