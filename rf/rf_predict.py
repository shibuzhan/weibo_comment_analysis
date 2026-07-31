import pandas as pd
import joblib
from config import Config

conf = Config()
model = joblib.load(conf.save_model_path / 'rf_model.pkl')
TFIDF = joblib.load(conf.save_model_path / 'tfidf.pkl')

data = pd.read_csv(conf.seg_dev_data_path,sep='\t')
data_words = data['words']

x_predict = TFIDF.transform(data_words)

y_predict = model.predict(x_predict)
y_predict_label = pd.Series(
    y_predict,
    index=data.index
).apply(lambda label: conf.class_list[label])

data['label'] = y_predict_label

data[['text', 'label']].to_csv('./dev_rf_prediction.csv',index=False)



