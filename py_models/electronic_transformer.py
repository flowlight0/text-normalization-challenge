import os

import pandas as pd

from py_utils.base import WORKING_PATH

special_tokens = {'colon', 'slash', 'dot'}


def electronic_transformer(string: str) -> str:
    if '_letter' not in string:
        return string

    tokens = transform1(string)
    answer = []
    for i, token in enumerate(tokens):
        if len(token) == 1:
            answer.append(token)
        elif token in special_tokens:
            answer.append(token)
        else:
            answer.extend(list(token))
    return ' '.join(answer)


def transform1(string):
    pre_answer = ''
    for token in [token for token in string.split(' ') if token != '']:
        pos = token.find('_letter', 0)
        if pos == 0:
            pre_answer += ' '
        elif pos > 0:
            pre_answer += token[0]
        else:
            pre_answer += ' ' + token + ' '
    pre_answer = pre_answer.strip()
    tokens = pre_answer.split(' ')
    return tokens


def main(df):
    print(df['pred'].iloc[1])
    print(df['after'].iloc[1])
    print(df['before'].iloc[1])
    df['answer'] = df['pred'].map(electronic_transformer)

    print("Total: ", df.shape[0])
    print("Correct: ", (df.answer == df.after).sum())

    df_wa = df[df.answer != df.after]
    for i in range(len(df_wa)):
        print("{}-th wrong example (before): {}".format(i, df_wa.before.iloc[i]))
        print("{}-th wrong example (before-transformed): {}".format(i, transform1(df_wa.pred.iloc[i])))
        print("{}-th wrong example (after): {}".format(i, df_wa.after.iloc[i]))
        print("{}-th wrong example (answer): {}".format(i, df_wa.answer.iloc[i]))


if __name__ == '__main__':
    main(pd.read_csv(os.path.join(WORKING_PATH, 'electronic.csv')))
