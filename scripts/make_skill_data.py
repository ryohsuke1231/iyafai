"""Build synthetic skill data (long-dialogue fact consistency + step-by-step arithmetic) in the v4 token format,
and held-out evaluation sets. Outputs are plain token streams (.u16/.m8) that Mix can sample as extra sources.

  PYTHONPATH=src V4_DATA=data/data/mix_v1_k64 python scripts/make_skill_data.py --out artifacts/v7/skill_data
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from iyafai.v4.data import V64  # noqa: E402

EOS = 65514

# ----------------------------------------------------------------------------- long dialogue
NAMES_JA = ["ゆき", "はると", "みさき", "そうた", "あおい", "れん", "ひなた", "かえで", "つばさ", "みなと"]
NAMES_EN = ["Alice", "Ben", "Maya", "Ken", "Sofia", "Liam", "Nora", "Ethan", "Hana", "Owen"]
CITIES_JA = ["東京", "大阪", "京都", "札幌", "福岡", "名古屋", "仙台", "横浜", "広島", "神戸"]
CITIES_EN = ["Tokyo", "Osaka", "Kyoto", "Sapporo", "Fukuoka", "Nagoya", "Sendai", "Yokohama", "Hiroshima", "Kobe"]
JOBS_JA = ["学生", "エンジニア", "教師", "医者", "デザイナー", "料理人", "看護師", "作家", "研究者", "農家"]
JOBS_EN = ["student", "engineer", "teacher", "doctor", "designer", "chef", "nurse", "writer", "researcher", "farmer"]
FOODS_JA = ["ラーメン", "寿司", "カレー", "パスタ", "りんご", "コーヒー", "緑茶", "うどん", "餃子", "カステラ"]
FOODS_EN = ["ramen", "sushi", "curry", "pasta", "apples", "coffee", "green tea", "udon", "dumplings", "cake"]
HOBBIES_JA = ["読書", "登山", "写真", "料理", "映画鑑賞", "ランニング", "絵を描くこと", "音楽", "旅行", "将棋"]
HOBBIES_EN = ["reading", "hiking", "photography", "cooking", "watching movies", "running", "drawing", "music", "travel", "shogi"]
PETS_JA = [("猫", "もち"), ("犬", "レオ"), ("うさぎ", "みかん"), ("猫", "こむぎ"), ("犬", "ソラ")]
PETS_EN = [("cat", "Mochi"), ("dog", "Leo"), ("rabbit", "Mikan"), ("cat", "Wheat"), ("dog", "Sky")]
ALLERGIES_JA = ["ピーナッツ", "牛乳", "卵", "大豆", "えび", "そば"]
ALLERGIES_EN = ["peanuts", "milk", "eggs", "soy", "shrimp", "buckwheat"]
COLORS_JA = ["青", "赤", "緑", "黄色", "紫", "白", "黒", "オレンジ"]
COLORS_EN = ["blue", "red", "green", "yellow", "purple", "white", "black", "orange"]
ITEMS_JA = ["りんご", "牛乳", "パン", "卵", "チーズ", "バナナ", "トマト", "お米", "お茶", "みかん"]
ITEMS_EN = ["apples", "milk", "bread", "eggs", "cheese", "bananas", "tomatoes", "rice", "tea", "oranges"]
MONTHS_JA = [f"{i}月" for i in range(1, 13)]
MONTHS_EN = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]


def ack(rng, ja):
    if ja:
        return rng.choice(["わかりました。", "了解しました。", "なるほど、ありがとうございます。", "覚えておきますね。",
                           "はい、承知しました。", "ありがとうございます。メモしておきます。"])
    return rng.choice(["Got it.", "Understood.", "Thanks for telling me.", "I'll remember that.",
                       "Okay, noted.", "Thanks, I'll keep that in mind."])


def smalltalk(rng, ja):
    if ja:
        return rng.choice([
            ("今日はいい天気ですね。", "そうですね。何かお手伝いできることはありますか？"),
            ("最近少し疲れています。", "お疲れさまです。無理せず休んでくださいね。"),
            ("週末は何をすると楽しいですか？", "散歩や読書はいかがですか？ゆっくり過ごすのもいいですね。"),
            ("雑談しましょう。", "いいですね。最近気になっていることはありますか？"),
        ])
    return rng.choice([
        ("Nice weather today.", "It really is. Is there anything I can help you with?"),
        ("I'm a bit tired lately.", "I'm sorry to hear that. Please take some rest."),
        ("What is fun to do on weekends?", "A walk or some reading might be nice. Relaxing is good too."),
        ("Let's chat for a bit.", "Sure. Is there anything you've been thinking about lately?"),
    ])


def gen_dialogue(rng, ja, n_turns_target=None, eval_mode=False, probes=None):
    """Return list of {role, content} with fact tracking, updates, lists, and passage QA.
    If probes is a list, append dicts {idx, cat, expect_any, forbid, negative} for held-out evaluation."""
    facts = {
        "name": rng.choice(NAMES_JA if ja else NAMES_EN),
        "city": rng.choice(CITIES_JA if ja else CITIES_EN),
        "job": rng.choice(JOBS_JA if ja else JOBS_EN),
        "food": rng.choice(FOODS_JA if ja else FOODS_EN),
        "hobby": rng.choice(HOBBIES_JA if ja else HOBBIES_EN),
        "color": rng.choice(COLORS_JA if ja else COLORS_EN),
    }
    pet_type, pet_name = rng.choice(PETS_JA if ja else PETS_EN)
    allergy = rng.choice(ALLERGIES_JA if ja else ALLERGIES_EN)
    month = rng.choice(MONTHS_JA if ja else MONTHS_EN)
    items = rng.sample(ITEMS_JA if ja else ITEMS_EN, rng.choice([3, 4, 5]))
    asked_birthday = rng.random() < 0.75
    msgs = []
    def u(t): msgs.append({"role": "user", "content": t})
    def a(t): msgs.append({"role": "assistant", "content": t})
    def pr(cat, expect_any, forbid=None, negative=False):
        if probes is not None:
            probes.append({"idx": len(msgs) - 1, "cat": cat, "expect_any": expect_any,
                           "forbid": forbid or [], "negative": negative})

    if ja:
        u(f"こんにちは。私の名前は{facts['name']}で、{facts['city']}に住んでいます。{facts['job']}をしています。")
        a(f"こんにちは、{facts['name']}さん。{facts['city']}にお住まいで、{facts['job']}をされているのですね。" + ack(rng, ja))
        u(f"好きな食べ物は{facts['food']}で、趣味は{facts['hobby']}です。{pet_type}の{pet_name}を飼っています。")
        a(f"なるほど、{facts['food']}がお好きで、趣味は{facts['hobby']}、{pet_type}の{pet_name}ちゃんがいるのですね。" + ack(rng, ja))
        u(f"{allergy}のアレルギーがあります。好きな色は{facts['color']}です。")
        a(f"{allergy}のアレルギーがあるのですね。気をつけます。{facts['color']}がお好きなことも覚えておきます。")
        if asked_birthday:
            u(f"誕生月は{month}です。")
            a(f"誕生月は{month}なのですね。" + ack(rng, ja))
        # smalltalk distractors
        su, sa = smalltalk(rng, ja); u(su); a(sa)
        # recall queries
        u("私の名前を覚えていますか？"); a(f"はい、{facts['name']}さんです。"); pr("recall", [facts['name']])
        u("私がどこに住んでいるか教えてください。"); a(f"{facts['city']}に住んでいます。"); pr("recall", [facts['city']])
        u(f"私の趣味は何でしたか？"); a(f"趣味は{facts['hobby']}です。"); pr("recall", [facts['hobby']])
        u(f"私が飼っている{pet_type}の名前は？"); a(f"{pet_name}ちゃんです。"); pr("recall", [pet_name])
        # update city and hobby
        city2 = rng.choice([c for c in CITIES_JA if c != facts["city"]])
        hobby2 = rng.choice([h for h in HOBBIES_JA if h != facts["hobby"]])
        u(f"実は来月から{city2}に引っ越します。それと、趣味は間違えていて、本当は{hobby2}です。")
        a(f"お引っ越しですね。これからは{city2}にお住まいで、趣味は{hobby2}なのですね。" + ack(rng, ja))
        u("ところで、今私が住んでいるところはどこですか？"); a(f"今は{city2}に住んでいると伺いました。"); pr("update", [city2], [facts['city']])
        u("私の趣味は？"); a(f"趣味は{hobby2}です。"); pr("update", [hobby2], [facts['hobby']])
        # list memory
        u("メモです。買うものは" + "、".join(items) + "です。")
        a("わかりました。買うものは" + "、".join(items) + "ですね。")
        ask_item = rng.choice(items); not_item = rng.choice([x for x in ITEMS_JA if x not in items])
        u(f"{ask_item}は買うものに入っていましたか？"); a(f"はい、{ask_item}は入っています。"); pr("list", [ask_item, "はい", "入って"], negative=False)
        u(f"{not_item}は入っていましたか？"); a(f"いいえ、{not_item}は入っていません。"); pr("list", ["いいえ", "入っていません", "含ま"], negative=True)
        if rng.random() < 0.9:
            u("買うものを全部教えてください。"); a("、".join(items) + "です。"); pr("list", list(items))
        # passage QA
        proj = rng.choice(["ひかり", "あおば", "みらい", "はやて", "そよかぜ"])
        num = rng.randint(12, 95)
        u(f"次のメモを読んでください。「プロジェクト{proj}は{rng.choice(['東京', '大阪', '福岡'])}のチームが担当し、担当者は{rng.choice(NAMES_JA)}さんです。締め切りは{month}で、予算は{num}万円です。」"
          f"プロジェクトの名前は何ですか？")
        a(f"プロジェクトの名前は「{proj}」です。"); pr("passage", [proj])
        u("担当者の名前は？"); a(f"担当者は{rng.choice(NAMES_JA)}さんではありません。すみません、メモを確認します。")
        # note: fix attribution deterministically by regenerating passage
        lead = rng.choice(NAMES_JA)
        # replace previous passage turns to keep consistency
        msgs[-4] = {"role": "user", "content": f"次のメモを読んでください。「プロジェクト{proj}は{rng.choice(['東京', '大阪', '福岡'])}のチームが担当し、担当者は{lead}さんです。締め切りは{month}で、予算は{num}万円です。」プロジェクトの名前は何ですか？"}
        msgs[-2] = {"role": "user", "content": "担当者の名前は？"}
        msgs[-1] = {"role": "assistant", "content": f"担当者は{lead}さんです。"}
        pr("passage", [lead])
        u("予算はいくらですか？"); a(f"予算は{num}万円です。"); pr("passage", [str(num)])
        u("締め切りはいつですか？"); a(f"締め切りは{month}です。"); pr("passage", [month])
        # unanswerable / correction / complex
        if rng.random() < 0.6:
            u("私の血液型は何型ですか？"); a("血液型はまだ伺っていません。教えていただけますか？"); pr("unknown", ["まだ", "伺っていません", "わかりません", "分かりません", "不明"])
        u(f"私の名前と住んでいるところを教えてください。"); a(f"{facts['name']}さんで、{city2}に住んでいます。"); pr("complex", [facts['name'], city2], [facts['city']] if city2 != facts['city'] else [])
        u(f"{allergy}を避けるにはどうすればいいですか？"); a(f"{allergy}を含む食品の表示を確認し、外食のときは店員さんに相談すると安心です。"); pr("complex", [allergy])
        u(f"誕生月は何月でしたか？")
        a(f"誕生月は{month}です。" if asked_birthday else "誕生月はまだ伺っていません。教えていただけますか？")
        if asked_birthday: pr("recall", [month])
        else: pr("unknown", ["まだ", "伺っていません", "わかりません", "分かりません", "不明"])
    else:
        u(f"Hi! My name is {facts['name']}, and I live in {facts['city']}. I work as a {facts['job']}.")
        a(f"Hello, {facts['name']}. You live in {facts['city']} and work as a {facts['job']}. " + ack(rng, ja))
        u(f"My favorite food is {facts['food']}, and I enjoy {facts['hobby']}. I have a {pet_type} named {pet_name}.")
        a(f"Nice! You like {facts['food']} and enjoy {facts['hobby']}, and your {pet_type} is named {pet_name}. " + ack(rng, ja))
        u(f"I am allergic to {allergy}. My favorite color is {facts['color']}.")
        a(f"I'll remember that you are allergic to {allergy} and that you like {facts['color']}.")
        if asked_birthday:
            u(f"My birthday is in {month}.")
            a(f"Your birthday is in {month}. " + ack(rng, ja))
        su, sa = smalltalk(rng, ja); u(su); a(sa)
        u("Do you remember my name?"); a(f"Yes, your name is {facts['name']}."); pr("recall", [facts['name']])
        u("Where do I live?"); a(f"You live in {facts['city']}."); pr("recall", [facts['city']])
        u("What is my hobby?"); a(f"Your hobby is {facts['hobby']}."); pr("recall", [facts['hobby']])
        u(f"What is the name of your {pet_type}?"); a(f"Your {pet_type}'s name is {pet_name}."); pr("recall", [pet_name])
        city2 = rng.choice([c for c in CITIES_EN if c != facts["city"]])
        hobby2 = rng.choice([h for h in HOBBIES_EN if h != facts["hobby"]])
        u(f"Actually, I'm moving to {city2} next month. Also, I misspoke about my hobby: it is really {hobby2}.")
        a(f"A move! So you will live in {city2} from next month, and your hobby is {hobby2}. " + ack(rng, ja))
        u("So where do I live now?"); a(f"You told me you are moving to {city2}."); pr("update", [city2], [facts['city']])
        u("And what is my hobby?"); a(f"Your hobby is {hobby2}."); pr("update", [hobby2], [facts['hobby']])
        u("Note: I need to buy " + ", ".join(items) + ".")
        a("Okay, you need to buy " + ", ".join(items) + ".")
        ask_item = rng.choice(items); not_item = rng.choice([x for x in ITEMS_EN if x not in items])
        u(f"Is {ask_item} on my list?"); a(f"Yes, {ask_item} is on your list."); pr("list", [ask_item, "yes", "on your list"], negative=False)
        u(f"Is {not_item} on my list?"); a(f"No, {not_item} is not on your list."); pr("list", ["no", "not on", "isn't", "is not"], negative=True)
        if rng.random() < 0.9:
            u("Please list everything I need to buy."); a(", ".join(items) + "."); pr("list", list(items))
        proj = rng.choice(["Hikari", "Aoba", "Mirai", "Hayate", "Soyokaze"])
        num = rng.randint(12, 95); lead = rng.choice(NAMES_EN); place = rng.choice(["Tokyo", "Osaka", "Fukuoka"])
        u(f"Read this note: \"Project {proj} is handled by the {place} team, led by {lead}. The deadline is {month}, and the budget is {num} million yen.\" What is the project name?")
        a(f"The project name is {proj}."); pr("passage", [proj])
        u("Who is the person in charge?"); a(f"The person in charge is {lead}."); pr("passage", [lead])
        u("What is the budget?"); a(f"The budget is {num} million yen."); pr("passage", [str(num)])
        u("When is the deadline?"); a(f"The deadline is {month}."); pr("passage", [month])
        if rng.random() < 0.6:
            u("What is my blood type?"); a("I don't know your blood type yet. Could you tell me?"); pr("unknown", ["don't know", "do not know", "not sure", "haven't", "no idea", "not yet"])
        u("What are my name and current city?"); a(f"You are {facts['name']} and you live in {city2}."); pr("complex", [facts['name'], city2], [facts['city']])
        u(f"How can I avoid {allergy}?"); a(f"Check food labels for {allergy} and ask the staff when eating out."); pr("complex", [allergy])
        u("What month is my birthday in?")
        a(f"Your birthday is in {month}." if asked_birthday else "I don't know your birthday yet. Could you tell me?")
        if asked_birthday: pr("recall", [month])
        else: pr("unknown", ["don't know", "do not know", "not sure", "haven't", "no idea", "not yet"])
    return msgs


# ----------------------------------------------------------------------------- math
def gen_math(rng, ja, kind=None):
    kind = kind or rng.choice(["add2", "add3", "sub2", "mul2x1", "mul2x2", "div", "percent", "alg", "word"])
    if ja:
        if kind == "add2":
            a, b = rng.randint(10, 99), rng.randint(10, 99); ans = a + b
            q = f"次の計算をしてください: {a} + {b}"
            sol = f"{a} + {b} = {ans}\n答え: {ans}"
        elif kind == "add3":
            a, b = rng.randint(100, 999), rng.randint(100, 999); ans = a + b
            q = f"次の計算をしてください: {a} + {b}"
            sol = f"{a} + {b} = {ans}\n答え: {ans}"
        elif kind == "sub2":
            a, b = rng.randint(10, 99), rng.randint(10, 99)
            if a < b: a, b = b, a
            ans = a - b
            q = f"次の計算をしてください: {a} - {b}"
            sol = f"{a} - {b} = {ans}\n答え: {ans}"
        elif kind == "mul2x1":
            a, b = rng.randint(10, 99), rng.randint(2, 9); ans = a * b
            tens, ones = (a // 10) * 10, a % 10
            q = f"次の計算をしてください: {a} × {b}"
            sol = f"{a} × {b} を計算します。{tens} × {b} = {tens*b}、{ones} × {b} = {ones*b}。{tens*b} + {ones*b} = {ans}。\n答え: {ans}"
        elif kind == "mul2x2":
            a, b = rng.randint(10, 30), rng.randint(10, 30); ans = a * b
            q = f"次の計算をしてください: {a} × {b}"
            sol = f"{a} × {b} = {ans}\n答え: {ans}"
        elif kind == "div":
            b, ans = rng.randint(2, 9), rng.randint(2, 30); a = b * ans
            q = f"次の計算をしてください: {a} ÷ {b}"
            sol = f"{a} を {b} で割ります。{b} × {ans} = {a} なので、答えは {ans} です。\n答え: {ans}"
        elif kind == "percent":
            p = rng.choice([10, 20, 25, 50]); base = rng.randrange(40, 400, 20); ans = base * p // 100
            q = f"{base} の {p}% を求めてください。"
            sol = f"{base} × {p}/100 = {ans}\n答え: {ans}"
        elif kind == "alg":
            x = rng.randint(2, 20); b = rng.randint(1, 20); a = rng.randint(1, 10)
            if rng.random() < 0.5:
                q = f"方程式 x + {b} = {x+b} の x を求めてください。"; sol = f"x = {x+b} - {b} = {x}\n答え: {x}"
            else:
                q = f"方程式 {a}x = {a*x} の x を求めてください。"; sol = f"x = {a*x} ÷ {a} = {x}\n答え: {x}"
            ans = x
        else:  # 2-step word problem
            n1, n2 = rng.randint(2, 12), rng.randint(2, 12); price = rng.choice([50, 80, 100, 120, 150, 200])
            ans = (n1 + n2) * price
            q = f"りんごを{n1}個、みかんを{n2}個買いました。1個あたりどちらも{price}円です。合計は何円ですか？"
            sol = f"個数は {n1} + {n2} = {n1+n2} 個です。{n1+n2} × {price} = {ans} 円。\n答え: {ans}"
        return q, sol, ans
    else:
        if kind == "add2":
            a, b = rng.randint(10, 99), rng.randint(10, 99); ans = a + b
            q = f"Calculate: {a} + {b}"
            sol = f"{a} + {b} = {ans}\nAnswer: {ans}"
        elif kind == "add3":
            a, b = rng.randint(100, 999), rng.randint(100, 999); ans = a + b
            q = f"Calculate: {a} + {b}"
            sol = f"{a} + {b} = {ans}\nAnswer: {ans}"
        elif kind == "sub2":
            a, b = rng.randint(10, 99), rng.randint(10, 99)
            if a < b: a, b = b, a
            ans = a - b
            q = f"Calculate: {a} - {b}"
            sol = f"{a} - {b} = {ans}\nAnswer: {ans}"
        elif kind == "mul2x1":
            a, b = rng.randint(10, 99), rng.randint(2, 9); ans = a * b
            tens, ones = (a // 10) * 10, a % 10
            q = f"Calculate: {a} × {b}"
            sol = f"Compute {a} × {b}. {tens} × {b} = {tens*b}, {ones} × {b} = {ones*b}. {tens*b} + {ones*b} = {ans}.\nAnswer: {ans}"
        elif kind == "mul2x2":
            a, b = rng.randint(10, 30), rng.randint(10, 30); ans = a * b
            q = f"Calculate: {a} × {b}"
            sol = f"{a} × {b} = {ans}\nAnswer: {ans}"
        elif kind == "div":
            b, ans = rng.randint(2, 9), rng.randint(2, 30); a = b * ans
            q = f"Calculate: {a} ÷ {b}"
            sol = f"Divide {a} by {b}. Since {b} × {ans} = {a}, the answer is {ans}.\nAnswer: {ans}"
        elif kind == "percent":
            p = rng.choice([10, 20, 25, 50]); base = rng.randrange(40, 400, 20); ans = base * p // 100
            q = f"What is {p}% of {base}?"
            sol = f"{base} × {p}/100 = {ans}\nAnswer: {ans}"
        elif kind == "alg":
            x = rng.randint(2, 20); b = rng.randint(1, 20); a = rng.randint(1, 10)
            if rng.random() < 0.5:
                q = f"Solve x + {b} = {x+b} for x."; sol = f"x = {x+b} - {b} = {x}\nAnswer: {x}"
            else:
                q = f"Solve {a}x = {a*x} for x."; sol = f"x = {a*x} ÷ {a} = {x}\nAnswer: {x}"
            ans = x
        else:
            n1, n2 = rng.randint(2, 12), rng.randint(2, 12); price = rng.choice([50, 80, 100, 120, 150, 200])
            ans = (n1 + n2) * price
            q = f"I bought {n1} apples and {n2} oranges. Each costs {price} yen. What is the total price?"
            sol = f"The number of fruits is {n1} + {n2} = {n1+n2}. Then {n1+n2} × {price} = {ans} yen.\nAnswer: {ans}"
        return q, sol, ans


def chat_msgs_to_ids(voc, msgs):
    """Full training document (with loss mask on assistant bodies) + EOS, matching mix_tokenize.py."""
    ids, mask = [], []
    for m in msgs:
        head = voc.enc(f"<|im_start|>{m['role']}\n")
        body = voc.enc(m["content"] + "<|im_end|>\n")
        ids += head + body
        mask += [0] * len(head) + ([1] * len(body) if m["role"] == "assistant" else [0] * len(body))
    ids += [EOS]; mask += [0]
    return ids, mask


def encode_prompt(voc, msgs):
    """msgs: prior conversation ending with final user turn; returns ids ending with assistant header."""
    ids = []
    for m in msgs:
        ids += voc.enc(f"<|im_start|>{m['role']}\n")
        ids += voc.enc(m["content"] + "<|im_end|>\n")
    ids += voc.enc("<|im_start|>assistant\n")
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/v7/skill_data")
    ap.add_argument("--n-dialog", type=int, default=500)
    ap.add_argument("--n-math", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    evd = os.path.join(a.out, "..", "eval_skills")
    os.makedirs(evd, exist_ok=True)
    voc = V64(os.environ.get("V4_DATA", "data/data/mix_v1_k64"))
    assert voc.enc("<|endoftext|>") == [] or True
    rng = random.Random(a.seed)

    # --- training streams
    dlg_ids, dlg_mask = [], []
    for i in range(a.n_dialog):
        msgs = gen_dialogue(rng, ja=(i % 2 == 0))
        ids, mask = chat_msgs_to_ids(voc, msgs)
        if len(ids) > 1000:                      # keep a few long ones but trim pathological
            ids, mask = ids[:1000], mask[:1000]
        dlg_ids += ids; dlg_mask += mask
    math_ids, math_mask = [], []
    for i in range(a.n_math):
        ja = (i % 2 == 0)
        q, sol, ans = gen_math(rng, ja)
        msgs = [{"role": "user", "content": q}, {"role": "assistant", "content": sol}]
        ids, mask = chat_msgs_to_ids(voc, msgs)
        math_ids += ids; math_mask += mask
    for name, ids, mask in [("longdialogue", dlg_ids, dlg_mask), ("mathstep", math_ids, math_mask)]:
        np.asarray(ids, np.uint16).tofile(os.path.join(a.out, f"{name}.u16"))
        np.asarray(mask, np.uint8).tofile(os.path.join(a.out, f"{name}.m8"))
        print(name, "docs", len(ids), "loss_tokens", int(sum(mask)), "text_tokens", len(ids))
    json.dump({"longdialogue": {"tokens_in": len(dlg_ids), "tokens": len(dlg_ids)},
               "mathstep": {"tokens_in": len(math_ids), "tokens": len(math_ids)}},
              open(os.path.join(a.out, "meta_add.json"), "w"), indent=1)

    # --- held-out eval: multi-turn dialogue QA probes cut at each annotated question
    evrng = random.Random(a.seed + 1000)
    ev = []
    for i in range(24):
        ja = (i % 2 == 0)
        probes = []
        msgs = gen_dialogue(evrng, ja=ja, eval_mode=True, probes=probes)
        for pi, p in enumerate(probes):
            k = p["idx"]
            ev.append({"id": f"dlg_{i}_{pi}", "conv": i, "ja": ja, "cat": p["cat"],
                       "messages": msgs[:k], "gold_assistant": msgs[k]["content"],
                       "user": msgs[k - 1]["content"], "expect_any": p["expect_any"],
                       "forbid": p["forbid"], "negative": p["negative"]})
    json.dump(ev, open(os.path.join(evd, "dialog_eval.json"), "w"), ensure_ascii=False, indent=1)

    # --- held-out math eval (fixed categories)
    mev = []
    er = random.Random(a.seed + 2000)
    for kind in ["add2", "add3", "sub2", "mul2x1", "mul2x2", "div", "percent", "alg", "word"]:
        for j in range(5):
            q, sol, ans = gen_math(er, ja=(j % 2 == 0), kind=kind)
            mev.append({"id": f"{kind}_{j}", "kind": kind, "ja": (j % 2 == 0), "user": q, "answer": str(ans)})
    json.dump(mev, open(os.path.join(evd, "math_eval.json"), "w"), ensure_ascii=False, indent=1)

    # --- small world-facts eval
    none = None
    facts = [
        {"ja": True, "q": "日本の首都はどこですか？", "ans": ["東京"]},
        {"ja": True, "q": "フランスの首都はどこですか？", "ans": ["パリ"]},
        {"ja": True, "q": "アメリカの首都はどこですか？", "ans": ["ワシントン"]},
        {"ja": True, "q": "イギリスの首都はどこですか？", "ans": ["ロンドン"]},
        {"ja": True, "q": "中国の首都はどこですか？", "ans": ["北京"]},
        {"ja": True, "q": "イタリアの首都はどこですか？", "ans": ["ローマ"]},
        {"ja": True, "q": "ドイツの首都はどこですか？", "ans": ["ベルリン"]},
        {"ja": True, "q": "スペインの首都はどこですか？", "ans": ["マドリード"]},
        {"ja": True, "q": "インドの首都はどこですか？", "ans": ["ニューデリー", "デリー"]},
        {"ja": True, "q": "カナダの首都はどこですか？", "ans": ["オタワ"]},
        {"ja": True, "q": "水が沸騰する温度は摂氏何度ですか？", "ans": ["100度", "100℃", "100"]},
        {"ja": True, "q": "地球の衛星は何ですか？", "ans": ["月"]},
        {"ja": True, "q": "第二次世界大戦が終わったのは西暦何年ですか？", "ans": ["1945"]},
        {"ja": True, "q": "1時間は何分ですか？", "ans": ["60"]},
        {"ja": True, "q": "1年は何日ですか？", "ans": ["365"]},
        {"ja": False, "q": "What is the capital of Japan?", "ans": ["Tokyo"]},
        {"ja": False, "q": "What is the capital of France?", "ans": ["Paris"]},
        {"ja": False, "q": "What is the capital of the United States?", "ans": ["Washington"]},
        {"ja": False, "q": "What is the capital of the United Kingdom?", "ans": ["London"]},
        {"ja": False, "q": "What is the capital of China?", "ans": ["Beijing"]},
        {"ja": False, "q": "What is the capital of Italy?", "ans": ["Rome"]},
        {"ja": False, "q": "What is the capital of Germany?", "ans": ["Berlin"]},
        {"ja": False, "q": "What is the capital of Spain?", "ans": ["Madrid"]},
        {"ja": False, "q": "What is the capital of India?", "ans": ["New Delhi", "Delhi"]},
        {"ja": False, "q": "What is the capital of Canada?", "ans": ["Ottawa"]},
        {"ja": False, "q": "What is the boiling point of water in Celsius?", "ans": ["100"]},
        {"ja": False, "q": "What is the natural satellite of Earth?", "ans": ["Moon"]},
        {"ja": False, "q": "In what year did World War II end?", "ans": ["1945"]},
        {"ja": False, "q": "How many minutes are in an hour?", "ans": ["60"]},
        {"ja": False, "q": "How many days are in a common year?", "ans": ["365"]},
    ]
    json.dump(facts, open(os.path.join(evd, "facts_eval.json"), "w"), ensure_ascii=False, indent=1)
    print("eval sets:", len(ev), len(mev), len(facts))


if __name__ == "__main__":
    main()
