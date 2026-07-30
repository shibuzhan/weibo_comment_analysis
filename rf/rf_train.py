from config import Config
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,classification_report
import joblib

conf = Config()
train_data = pd.read_csv(conf.seg_train_data_path,sep='\t')
test_data = pd.read_csv(conf.seg_test_data_path,sep='\t')

train_words = train_data['words']
y_train = train_data['label_id'].apply(int)
test_words = test_data['words']
y_test = test_data['label_id'].apply(int)

with open(conf.stop_data_path,'r',encoding='utf-8') as f:
    stopwords = f.read().strip().split('\n')

TFIDF = TfidfVectorizer(stop_words=stopwords,tokenizer=str.split,token_pattern=None)
x_train = TFIDF.fit_transform(train_words)
x_test = TFIDF.transform(test_words)

# print(TFIDF.get_feature_names_out())
# print(TFIDF.vocabulary_)

model = RandomForestClassifier(n_estimators=150,
                               verbose=3,
                               random_state=100)
model.fit(x_train,y_train)
y_pre = model.predict(x_test)
# acc = accuracy_score(y_test,y_pre)
# precision = precision_score(y_test,y_pre,average='macro')
# recall = recall_score(y_test,y_pre,average='macro')
# f1 = f1_score(y_test,y_pre,average='macro')

# print(f'acc:{acc},precision:{precision},recall:{recall},f1:{f1}')
report = classification_report(y_test,y_pre)
print(report)

joblib.dump(model,conf.save_model_path+'/rf_model.pkl')
joblib.dump(TFIDF, conf.save_model_path+'/tfidf.pkl')


