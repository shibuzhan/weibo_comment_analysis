import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

from back_translate import generate,back_translate

from config import Config
import jieba


conf = Config()

def generate_balanced_data():
    df1 = pd.read_csv(conf.original_data_path / 'Nlpcc2013Train_NoNone.tsv', sep=',', encoding='utf-8')
    df2 = pd.read_csv(conf.original_data_path / 'Nlpcc2014Train_NoNone.tsv', sep=',', encoding='utf-8')
    df = pd.concat([df1,df2],ignore_index=True)
    df.columns = ['label','text']
    df['text_length'] = df['text'].str.len()
    df = df[(df['text_length'] >= 20) & (df['text_length'] <= 40)]
    # result = (df.groupby('label',group_keys=False)
    #           .apply(lambda x:x.sample(n=min(1500,len(x)),random_state=100))
    #           .reset_index(drop=True))

    count = df['label'].value_counts()
    print(count)
# label
# like         4480
# disgust      3374
# happiness    2733
# sadness      2641
# anger        2142
# surprise      1379
# fear          887
# Name: count, dtype: int64
    topics = [
        '日常生活',
        '学习考试',
        '工作职场',
        '旅游出行',
        '游戏娱乐',
        '科技数码',
        '影视音乐',
        '体育赛事',
        '美食购物',
        '家庭亲友',
        '恋爱社交',
        '健康医疗',
        '天气环境',
        '社会新闻',
        '宠物动物'
    ]

    # like分类超过1500条，随机保留1500条数据
    # sadness分类超过1500条，随机保留1500条数据
    # anger分类超过1500条，随机保留1500条数据
    # happiness分类超过1500条，随机保留1500条数据
    # surprise分类还需613条数据
    # surprise分类新生成169条数据
    # disgust分类超过1500条，随机保留1500条数据
    # fear分类还需1173条数据
    # fear分类新生成634条数据

    for label in conf.class_list:
        # 样本超过 2500 条时，随机保留 2500 条。
        if count[label] > 2500:
            label_df = df[df['label'] == label].sample(
                n=2500,
                random_state=100
            )
            df = df[df['label'] != label]
            df = pd.concat([df, label_df], ignore_index=True)
            print(f'{label}分类超过2500条，随机保留2500条数据')
            continue

        if count[label] < 2500:
            need = 2500 - count[label]
            print(f'{label}分类还需{need}条数据')

            label_df = df[(df['label'] == label) & (df['text_length'] >= 20) & (df['text_length'] <= 40)]
            if len(label_df) < 2500*0.6:
                generate_num = int(2500*0.6 - len(label_df))
                new_texts = []
                for i, topic in enumerate(topics):
                    # 每个主题分到的生成数量
                    num = generate_num // len(topics) + 1
                    texts = generate(label, num, topic=topic)
                    new_texts.extend(texts)
                # 列表转为 DataFrame
                new_label_df = pd.DataFrame({
                    'label': [label] * len(new_texts),
                    'text': new_texts
                })
                new_label_df['text_length'] = new_label_df['text'].str.len()
                # 加入总数据 df，供后续回译抽取使用
                print(f'{label}分类新生成{len(new_label_df)}条数据')
                label_df = pd.concat([label_df, new_label_df], ignore_index=True)
                df = pd.concat([df, new_label_df], ignore_index=True)

            # 生成数据加入 df 后，重新计算该类别还缺的数量。
            current_num = len(df[df['label'] == label])
            need = 2500 - current_num
            if need <= 0:
                continue

            # 对当前 label_df 中文本进行回译
            back_texts = []
            # 回译候选多抽 10%；源样本不足时允许重复抽取。
            translate_df = label_df.sample(
                n=int(need * 1.1),
                replace=True,
                random_state=100
            )

            # 同时回译 5 条数据，加快大模型接口调用速度。
            with ThreadPoolExecutor(max_workers=5) as executor:
                futures = [
                    executor.submit(back_translate, text)
                    for text in translate_df['text']
                ]

                for future in tqdm(
                    as_completed(futures),
                    total=len(futures),
                    desc=f'{label} 回译中'
                ):
                    try:
                        new_text = future.result()
                        if new_text is not None:
                            back_texts.append(new_text)
                    except Exception as e:
                        print(f'回译失败：{e}')
            # 回译文本转为 DataFrame
            back_label_df = pd.DataFrame({
                'label': [label] * len(back_texts),
                'text': back_texts
            })
            back_label_df['text_length'] = back_label_df['text'].str.len()

            # 只加入当前实际缺少的数量，避免某个类别超过 1500 条。
            back_label_df = back_label_df.head(need)
            df = pd.concat([df, back_label_df], ignore_index=True)

    print('\n最终类别数量：')
    print(df['label'].value_counts())

    df.to_csv(conf.balanced_data_path, index=False, encoding='utf-8')


if __name__ == '__main__':
    generate_balanced_data()
