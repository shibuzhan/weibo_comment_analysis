import fasttext
from config import Config

conf = Config()

model = fasttext.train_supervised(input=str(conf.ft_data_path / 'ft_word_train.txt'),
                                  autotuneDuration=300,
                                  autotuneValidationFile=str(conf.ft_data_path / 'ft_word_dev.txt'),
                                  verbose=3,
                                  seed=100
                                  )
model.save_model(str(conf.save_model_path / 'fasttext_word_auto.bin'))

y_pre, y_prob = model.predict(' '.join(list("今天捡到10块钱，幸运！")))
print(f'y_pre:{y_pre}, y_prob:{y_prob}')

res = model.test(str(conf.ft_data_path / 'ft_word_test.txt'))
print(f'测试集准确率:{res[1]}', f'测试集召回率:{res[2]}')
# 测试集准确率:0.6984126984126984 测试集召回率:0.6984126984126984
