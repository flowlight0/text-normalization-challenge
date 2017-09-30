import pandas as pd
import numpy as np
import os

from py_models.base import WORKING_PATH


def letters_transformer(row) -> str:
    changed = row['changed']
    if changed == 0:
        before = str(row['before'])
        if before.isupper():
            print(before)
            return ' '.join(list(before.lower()))
        else:
            return row['after']
    else:
        return row['after']



def main(df):
    print("Dataframe shape: ", df.shape)
    df['changed'] = np.zeros(df.shape[0]).astype(int)
    df['answer'] = df.apply(letters_transformer, axis=1)
    print("Total: ", df.shape[0])
    print("Correct: ", (df.answer == df.after).sum())

    df_wa = df[df.answer != df.after]
    wa_index = 5
    print("First wrong example (before): ", df_wa.before.iloc[wa_index])
    print("First wrong example (after): ", df_wa.after.iloc[wa_index])
    print("First wrong example (answer): ", df_wa.answer.iloc[wa_index])
    print("First wrong example (changed): ", df_wa.changed.iloc[wa_index])

if __name__ == '__main__':
    main(pd.read_csv(os.path.join(WORKING_PATH, 'letters.csv')))
