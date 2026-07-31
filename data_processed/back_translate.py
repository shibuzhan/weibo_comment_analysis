import json
import os

from openai import OpenAI


client = OpenAI(
    # api_key=os.environ.get("DEEPSEEK_API_KEY"),
    api_key='sk-af790d0d2d9843ff89c9f6f728a7e486',
    base_url="https://api.deepseek.com"
)


def translate(prompt_input):
    """调用一次 DeepSeek，并返回文本结果。"""
    response = client.chat.completions.create(
        model="deepseek-v4-flash",
        messages=[{"role": "user", "content": prompt_input}],
        stream=False,
        reasoning_effort="low",
        extra_body={"thinking": {"type": "disabled"}}
    )
    return response.choices[0].message.content.strip()


def back_translate(text, min_len=10, max_len=50, max_try=2):
    """中文 -> 英文 -> 中文，并检查回译后的文本长度。"""
    for i in range(max_try):
        english_text = translate(f"""
请把下面的中文微博文本翻译成英文。
只输出英文译文，不要解释。

中文文本：
{text}
""")

        chinese_text = translate(f"""
请把下面的英文翻译成自然、通顺的中文微博文本。
保持原本情感和意思，长度在 {min_len+10} 到 {max_len-10} 个字符之间。
只输出中文译文，不要解释。

英文文本：
{english_text}
""")
        chinese_text = "".join(chinese_text.split())

        if min_len <= len(chinese_text) <= max_len:
            return chinese_text

        print(f"第 {i + 1} 次回译长度不合格，重新生成。")
    print('跳过本条数据')
    return None


def generate(label, num, topic=None, min_len=20, max_len=50):
    """一次调用 DeepSeek，生成 num 条指定情感类别的文本并返回列表。"""
    label_descriptions = {
        "like": "爱、喜欢、欣赏、赞美或支持",
        "sadness": "难过、失落、遗憾或伤感",
        "anger": "生气、愤怒、不满或抱怨",
        "happiness": "开心、快乐、满足或兴奋",
        "surprise": "惊讶、意外、不可思议或震惊",
        "disgust": "厌恶、反感、嫌弃或讨厌",
        "fear": "害怕、担忧、恐惧或不安"
    }

    examples = {
        "like": ["这部电影真的很棒，演员的表演太打动我了！", "今天收到朋友的礼物，真的很喜欢。"],
        "sadness": ["看着曾经熟悉的地方，忽然觉得特别难过。", "有些告别来得太突然，心里空落落的。"],
        "anger": ["说好的事情又变卦了，真让人生气！", "等了这么久还没有结果，太敷衍了。"],
        "happiness": ["终于完成了这件事，今天心情特别好！", "和朋友聚在一起聊天，开心了一整天。"],
        "surprise": ["居然在这里遇到老同学，太意外了！", "没想到最后会是这个结果，完全出乎意料。"],
        "disgust": ["这种敷衍的态度让我感到很反感。", "看到这样的行为就觉得很不舒服。"],
        "fear": ["外面雷声太大了，我一个人有点害怕。", "走在黑漆漆的小路上，心里一直不安。"]
    }

    if label not in label_descriptions:
        raise ValueError("label 必须是：" + "、".join(label_descriptions.keys()))
    if num <= 0:
        return []

    prompt = f"""
你正在构造中文微博情感分类数据集。

目标类别：{label}
情感含义：{label_descriptions[label]}
文本主题：{topic if topic else '不限'}

以下是参考示例，只学习它们的情感与口语风格，不能复制：
示例1：{examples[label][0]}
示例2：{examples[label][1]}

请生成 {num} 条全新的中文微博文本。
要求：
1. 每条都要明确表达“{label}”类别的情感；
2. 内容必须围绕“{topic if topic else '不限'}”主题；
3. 每条长度必须在 {min_len+10} 到 {max_len-10} 个字符之间；
4. 内容自然，像真实用户发布的微博；
5. 不要解释，不要加编号，不要使用 Markdown；
6. 只输出 JSON 字符串数组，例如：["文本1", "文本2"]。
"""

    response_text = translate(prompt)

    try:
        text_list = json.loads(response_text)
    except json.JSONDecodeError:
        text_list = response_text.splitlines()

    if not isinstance(text_list, list):
        return []

    # 只保留长度合格的文本；不重试，不检查是否与已有数据重复。
    result = []
    for text in text_list:
        text = "".join(str(text).split())
        if min_len <= len(text) <= max_len:
            result.append(text)

    return result


if __name__ == "__main__":
    texts = generate("fear", num=3)
    print(texts)
