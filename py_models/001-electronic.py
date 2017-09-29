import os
import pandas as pd

INPUT_PATH = os.path.join(os.path.dirname(__file__), '../data/input')
DATA_INPUT_PATH = os.path.join(os.path.dirname(__file__), '../data/input/en_with_types')
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), '../data/output')
WORKING_PATH = os.path.join(os.path.dirname(__file__), '../data/working')

count = 0
def map_electronic(string: str) -> str:
    global count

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

    answer = []
    special_tokens = {'colon', 'slash', 'dot'}
    tokens = pre_answer.split(' ')

    for i, token in enumerate(tokens):
        if token == 'com' and i + 1 != len(tokens):
            count += 1
        if len(token) == 1:
            answer.append(token)
        elif token in special_tokens:
            answer.append(token)
        else:
            answer.extend(list(token))
    return ' '.join(answer)


def main(df):
    print(df['pred'].iloc[1])
    print(df['after'].iloc[1])
    print(df['before'].iloc[1])
    df['answer'] = df['pred'].map(map_electronic)

    print("Total: ", df.shape[0])
    print("Correct: ", (df.answer == df.after).sum())

    df_wa = df[df.answer != df.after]
    print("First wrong example (before): ", df_wa.before.iloc[0])
    print("First wrong example (after): ", df_wa.after.iloc[0])
    print("First wrong example (answer): ", df_wa.answer.iloc[0])
    print(count)
    print(df_wa.head())



if __name__ == '__main__':
    main(pd.read_csv(os.path.join(WORKING_PATH, 'electronic.csv')))
