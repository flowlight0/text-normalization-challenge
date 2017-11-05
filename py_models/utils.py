import pandas


def token_concat(group):
    group = group.sort_values(by='token_id')
    return pandas.Series({
        'sentence_before': list(group['before'].astype(str)),
    })


