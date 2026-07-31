import jieba
import joblib

from config import Config

conf = Config()

model = joblib.load(conf.save_model_path / 'rf_model.pkl')
TFIDF = joblib.load(conf.save_model_path / 'tfidf.pkl')

def predict(data:dict):
    words = ' '.join(jieba.lcut(data['text']))
    vec = TFIDF.transform([words])
    y_pre = model.predict(vec)[0]
    pre_label = conf.class_list[y_pre]
    data['label'] = pre_label
    return data

if __name__ == '__main__':
    data = {'text': '今天捡到10块钱，幸运！'}

    print(predict(data))
