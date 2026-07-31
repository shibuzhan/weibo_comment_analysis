from pygments.lexer import words

from config import Config
import pandas as pd
from tqdm import tqdm
import jieba

conf = Config()
def process(read_path, save_path, is_char_segmentation):
    data = pd.read_csv(read_path, encoding='utf-8')
    datas = []

    for label, text in tqdm(
        zip(data['label'], data['text']),
        total=len(data),
        desc='data processing...'
    ):
        label = '__label__' + str(label)
        text = str(text)

        if is_char_segmentation:
            words = list(text)
        else:
            words = jieba.lcut(text)

        words = ' '.join(word for word in words if word.strip())
        datas.append(label + ' ' + words)

    with open(save_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(datas) + '\n')


if __name__ == '__main__':
    process(conf.train_data_path, conf.ft_data_path / 'ft_char_train.txt', True)
    process(conf.test_data_path, conf.ft_data_path / 'ft_char_test.txt', True)
    process(conf.dev_data_path, conf.ft_data_path / 'ft_char_dev.txt', True)

    process(conf.train_data_path, conf.ft_data_path / 'ft_word_train.txt', False)
    process(conf.test_data_path, conf.ft_data_path / 'ft_word_test.txt', False)
    process(conf.dev_data_path, conf.ft_data_path / 'ft_word_dev.txt', False)

