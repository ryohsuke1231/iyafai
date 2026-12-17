"""E-CART synthetic documents: fictional biographies (EN / JA) and questions whose answers are only in the
document. Entities (cities, companies, ...) are shared between train and test; the combinations (people) are new,
so a correct answer requires reading the document. Cross-lingual pairs (JA doc, EN question, and vice versa)
test language-agnostic memories.
"""
from __future__ import annotations

import random

# (EN, JA)
CITIES = [("Tokyo", "東京"), ("Osaka", "大阪"), ("Kyoto", "京都"), ("Sapporo", "札幌"), ("Fukuoka", "福岡"),
          ("Nagoya", "名古屋"), ("Sendai", "仙台"), ("Kobe", "神戸"), ("Hiroshima", "広島"), ("Yokohama", "横浜"),
          ("Nara", "奈良"), ("Kanazawa", "金沢"), ("Okayama", "岡山"), ("Kumamoto", "熊本"), ("Niigata", "新潟"),
          ("London", "ロンドン"), ("Paris", "パリ"), ("Berlin", "ベルリン"), ("Rome", "ローマ"), ("Madrid", "マドリード"),
          ("Vienna", "ウィーン"), ("Prague", "プラハ"), ("Boston", "ボストン"), ("Chicago", "シカゴ"), ("Seattle", "シアトル"),
          ("Toronto", "トロント"), ("Sydney", "シドニー"), ("Seoul", "ソウル"), ("Taipei", "台北"), ("Bangkok", "バンコク"),
          ("Cairo", "カイロ"), ("Lima", "リマ"), ("Oslo", "オスロ"), ("Dublin", "ダブリン"), ("Lisbon", "リスボン"),
          ("Munich", "ミュンヘン"), ("Denver", "デンバー"), ("Austin", "オースティン"), ("Hanoi", "ハノイ"), ("Delhi", "デリー")]
UNIS = [("Kyoto University", "京都大学"), ("Tohoku University", "東北大学"), ("Osaka University", "大阪大学"),
        ("Keio University", "慶應義塾大学"), ("Waseda University", "早稲田大学"), ("Hokkaido University", "北海道大学"),
        ("Kyushu University", "九州大学"), ("Nagoya University", "名古屋大学"), ("Kobe University", "神戸大学"),
        ("Hitotsubashi University", "一橋大学"), ("Stanford University", "スタンフォード大学"),
        ("Harvard University", "ハーバード大学"), ("Oxford University", "オックスフォード大学"),
        ("Cambridge University", "ケンブリッジ大学"), ("Yale University", "イェール大学"),
        ("Princeton University", "プリンストン大学"), ("Columbia University", "コロンビア大学"),
        ("the University of Tokyo", "東京大学"), ("the University of Toronto", "トロント大学"),
        ("the University of Chicago", "シカゴ大学"), ("Seoul National University", "ソウル大学"),
        ("Tsinghua University", "清華大学"), ("ETH Zurich", "チューリッヒ工科大学"), ("Sorbonne University", "ソルボンヌ大学")]
MAJORS = [("physics", "物理学"), ("chemistry", "化学"), ("biology", "生物学"), ("mathematics", "数学"),
          ("economics", "経済学"), ("law", "法学"), ("history", "歴史学"), ("philosophy", "哲学"),
          ("computer science", "情報科学"), ("architecture", "建築学"), ("medicine", "医学"), ("music", "音楽"),
          ("linguistics", "言語学"), ("psychology", "心理学"), ("astronomy", "天文学"), ("geology", "地質学"),
          ("sociology", "社会学"), ("agriculture", "農学"), ("literature", "文学"), ("statistics", "統計学")]
COMPANIES = [("Aoba Systems", "青葉システムズ"), ("Kirin Robotics", "キリンロボティクス"), ("Sora Foods", "ソラフーズ"),
             ("Hikari Motors", "ヒカリモーターズ"), ("Midori Energy", "ミドリエナジー"), ("Kaede Pharma", "カエデ製薬"),
             ("Nami Shipping", "ナミ海運"), ("Tsubasa Air", "ツバサ航空"), ("Yamabuki Bank", "山吹銀行"),
             ("Hoshi Games", "ホシゲームズ"), ("Kumo Software", "クモソフトウェア"), ("Sakura Textiles", "サクラ織物"),
             ("Northwind Labs", "ノースウィンド研究所"), ("Bluefield Media", "ブルーフィールドメディア"),
             ("Redstone Steel", "レッドストーン製鉄"), ("Silverline Rail", "シルバーライン鉄道"),
             ("Greenleaf Books", "グリーンリーフ書店"), ("Ironbridge Capital", "アイアンブリッジ・キャピタル"),
             ("Brightwater Health", "ブライトウォーター・ヘルス"), ("Oakridge Instruments", "オークリッジ計器"),
             ("Falcon Optics", "ファルコン光学"), ("Harbor Electric", "ハーバー電機"), ("Pinecrest Chemicals", "パインクレスト化学"),
             ("Summit Telecom", "サミット通信")]
HOBBIES = [("chess", "チェス"), ("tennis", "テニス"), ("painting", "絵画"), ("fishing", "釣り"), ("cooking", "料理"),
           ("photography", "写真"), ("gardening", "園芸"), ("hiking", "登山"), ("calligraphy", "書道"), ("baseball", "野球"),
           ("swimming", "水泳"), ("the violin", "バイオリン"), ("the piano", "ピアノ"), ("origami", "折り紙"),
           ("astronomy", "天体観測"), ("pottery", "陶芸"), ("skiing", "スキー"), ("go", "囲碁"), ("cycling", "サイクリング"),
           ("birdwatching", "バードウォッチング")]
# names: (latin, japanese script)
JA_SUR = [("Sato", "佐藤"), ("Suzuki", "鈴木"), ("Takahashi", "高橋"), ("Tanaka", "田中"), ("Watanabe", "渡辺"),
          ("Ito", "伊藤"), ("Yamamoto", "山本"), ("Nakamura", "中村"), ("Kobayashi", "小林"), ("Kato", "加藤"),
          ("Yoshida", "吉田"), ("Yamada", "山田"), ("Sasaki", "佐々木"), ("Yamaguchi", "山口"), ("Matsumoto", "松本"),
          ("Inoue", "井上"), ("Kimura", "木村"), ("Hayashi", "林"), ("Shimizu", "清水"), ("Yamazaki", "山崎"),
          ("Mori", "森"), ("Abe", "阿部"), ("Ikeda", "池田"), ("Hashimoto", "橋本"), ("Ishikawa", "石川"),
          ("Ogawa", "小川"), ("Okada", "岡田"), ("Goto", "後藤"), ("Hasegawa", "長谷川"), ("Murakami", "村上"),
          ("Kondo", "近藤"), ("Ishii", "石井"), ("Sakamoto", "坂本"), ("Endo", "遠藤"), ("Aoki", "青木"),
          ("Fujii", "藤井"), ("Nishimura", "西村"), ("Fukuda", "福田"), ("Ota", "太田"), ("Miura", "三浦")]
JA_GIV = [("Haruto", "陽翔"), ("Ren", "蓮"), ("Sota", "蒼太"), ("Yuto", "悠斗"), ("Minato", "湊"), ("Riku", "陸"),
          ("Kaito", "海斗"), ("Takumi", "拓海"), ("Daiki", "大輝"), ("Kenta", "健太"), ("Shota", "翔太"), ("Hiroshi", "浩"),
          ("Takeshi", "武"), ("Makoto", "誠"), ("Akira", "明"), ("Yui", "結衣"), ("Aoi", "葵"), ("Hina", "陽菜"),
          ("Sakura", "さくら"), ("Mio", "美緒"), ("Rin", "凛"), ("Yuna", "優奈"), ("Haruka", "遥"), ("Misaki", "美咲"),
          ("Nanami", "七海"), ("Ayaka", "彩花"), ("Emi", "恵美"), ("Keiko", "恵子"), ("Yoko", "洋子"), ("Naomi", "直美"),
          ("Tomoko", "智子"), ("Kazuki", "一輝"), ("Ryota", "亮太"), ("Shun", "駿"), ("Kana", "佳奈"), ("Mai", "舞"),
          ("Saki", "早紀"), ("Yuki", "由紀"), ("Jun", "潤"), ("Taro", "太郎")]
EN_FIRST = [("James", "ジェームズ"), ("John", "ジョン"), ("Robert", "ロバート"), ("Michael", "マイケル"),
            ("William", "ウィリアム"), ("David", "デイビッド"), ("Thomas", "トーマス"), ("Daniel", "ダニエル"),
            ("Paul", "ポール"), ("Mark", "マーク"), ("George", "ジョージ"), ("Peter", "ピーター"), ("Henry", "ヘンリー"),
            ("Oliver", "オリバー"), ("Lucas", "ルーカス"), ("Adam", "アダム"), ("Victor", "ビクター"), ("Felix", "フェリックス"),
            ("Hugo", "ヒューゴ"), ("Leo", "レオ"), ("Mary", "メアリー"), ("Emma", "エマ"), ("Sarah", "サラ"),
            ("Laura", "ローラ"), ("Anna", "アンナ"), ("Emily", "エミリー"), ("Grace", "グレース"), ("Alice", "アリス"),
            ("Clara", "クララ"), ("Julia", "ジュリア"), ("Sophie", "ソフィー"), ("Olivia", "オリビア"), ("Lily", "リリー"),
            ("Chloe", "クロエ"), ("Nora", "ノラ"), ("Helen", "ヘレン"), ("Ruth", "ルース"), ("Irene", "アイリーン"),
            ("Diana", "ダイアナ"), ("Eva", "エヴァ")]
EN_LAST = [("Smith", "スミス"), ("Johnson", "ジョンソン"), ("Brown", "ブラウン"), ("Taylor", "テイラー"),
           ("Miller", "ミラー"), ("Wilson", "ウィルソン"), ("Moore", "ムーア"), ("Clark", "クラーク"), ("Lewis", "ルイス"),
           ("Walker", "ウォーカー"), ("Hall", "ホール"), ("Allen", "アレン"), ("Young", "ヤング"), ("King", "キング"),
           ("Wright", "ライト"), ("Scott", "スコット"), ("Green", "グリーン"), ("Baker", "ベイカー"), ("Adams", "アダムズ"),
           ("Nelson", "ネルソン"), ("Carter", "カーター"), ("Mitchell", "ミッチェル"), ("Turner", "ターナー"),
           ("Parker", "パーカー"), ("Collins", "コリンズ"), ("Stewart", "スチュワート"), ("Morris", "モリス"),
           ("Murphy", "マーフィー"), ("Cook", "クック"), ("Rogers", "ロジャース"), ("Bell", "ベル"), ("Ward", "ウォード"),
           ("Fischer", "フィッシャー"), ("Weber", "ウェーバー"), ("Meyer", "マイヤー"), ("Novak", "ノヴァク"),
           ("Rossi", "ロッシ"), ("Garcia", "ガルシア"), ("Martin", "マーティン"), ("Dubois", "デュボア")]
FEMALE = {"Yui", "Aoi", "Hina", "Sakura", "Mio", "Rin", "Yuna", "Haruka", "Misaki", "Nanami", "Ayaka", "Emi", "Keiko",
          "Yoko", "Naomi", "Tomoko", "Kana", "Mai", "Saki", "Yuki", "Mary", "Emma", "Sarah", "Laura", "Anna", "Emily",
          "Grace", "Alice", "Clara", "Julia", "Sophie", "Olivia", "Lily", "Chloe", "Nora", "Helen", "Ruth", "Irene",
          "Diana", "Eva"}

ATTRS = ["year", "birth_city", "uni", "major", "company", "work_city", "hobby"]

DOC_T = {
    "en": {
        "year": ["{n} was born in {v}.", "{p} was born in the year {v}.", "The birth year of {n} is {v}."],
        "birth_city": ["{p} was born in {v}.", "{n} grew up in {v}, the city of {pos} birth.", "{pos_c} hometown is {v}."],
        "uni": ["{p} studied at {v}.", "{p} graduated from {v}.", "{pos_c} alma mater is {v}."],
        "major": ["{p} majored in {v}.", "At university, {p_l} studied {v}.", "{pos_c} field of study was {v}."],
        "company": ["{p} works for {v}.", "{p} is employed by {v}.", "{pos_c} employer is {v}."],
        "work_city": ["{p} works in {v}.", "{pos_c} office is located in {v}.", "{p} commutes to an office in {v}."],
        "hobby": ["In {pos} free time, {p_l} enjoys {v}.", "{pos_c} hobby is {v}.", "{p} likes {v}."],
    },
    "ja": {
        "year": ["{n}は{v}年に生まれた。", "{p}の生年は{v}年である。", "{p}は{v}年生まれだ。"],
        "birth_city": ["{p}は{v}で生まれた。", "{p}の出身地は{v}である。", "{p}は{v}で育った。"],
        "uni": ["{p}は{v}で学んだ。", "{p}は{v}を卒業した。", "{p}の出身大学は{v}だ。"],
        "major": ["{p}は{v}を専攻した。", "大学では{v}を学んだ。", "{p}の専門は{v}である。"],
        "company": ["{p}は{v}に勤めている。", "{p}の勤務先は{v}だ。", "{p}は{v}で働いている。"],
        "work_city": ["{p}の職場は{v}にある。", "{p}は{v}で働いている。", "{p}は{v}の事務所に通っている。"],
        "hobby": ["{p}の趣味は{v}だ。", "休日、{p}は{v}を楽しむ。", "{p}は{v}が好きだ。"],
    },
}
Q_T = {
    "en": {"year": "In what year was {n} born?", "birth_city": "In which city was {n} born?",
           "uni": "Which university did {n} attend?", "major": "What did {n} major in?",
           "company": "Which company does {n} work for?", "work_city": "In which city does {n} work?",
           "hobby": "What is {n}'s hobby?"},
    "ja": {"year": "{n}は何年に生まれましたか？", "birth_city": "{n}はどの都市で生まれましたか？",
           "uni": "{n}はどの大学で学びましたか？", "major": "{n}は何を専攻しましたか？",
           "company": "{n}はどの会社に勤めていますか？", "work_city": "{n}はどの都市で働いていますか？",
           "hobby": "{n}の趣味は何ですか？"},
}
TABLE = {"birth_city": CITIES, "uni": UNIS, "major": MAJORS, "company": COMPANIES, "work_city": CITIES, "hobby": HOBBIES}


def new_person(rng: random.Random) -> dict:
    if rng.random() < 0.5:
        s, g = rng.choice(JA_SUR), rng.choice(JA_GIV)
        name = {"en": f"{g[0]} {s[0]}", "ja": f"{s[1]}{g[1]}"}
        first = g[0]
    else:
        f, l = rng.choice(EN_FIRST), rng.choice(EN_LAST)
        name = {"en": f"{f[0]} {l[0]}", "ja": f"{f[1]}・{l[1]}"}
        first = f[0]
    p = {"name": name, "female": first in FEMALE, "year": rng.randint(1900, 2009)}
    for a, tab in TABLE.items():
        p[a] = rng.randrange(len(tab))
    return p


def value(p: dict, a: str, lang: str) -> str:
    if a == "year":
        return str(p["year"])
    return TABLE[a][p[a]][0 if lang == "en" else 1]


def doc(p: dict, lang: str, rng: random.Random, named: bool = False) -> str:
    """named=True: every sentence names the person (no pronouns) - control for pronoun binding (2026-12-16)."""
    n = p["name"][lang]
    order = ATTRS[:]
    rng.shuffle(order)
    sents = []
    for i, a in enumerate(order):
        t = rng.choice(DOC_T[lang][a])
        if i == 0 and "{n}" not in t:                   # first sentence names the person
            t = DOC_T[lang][a][0] if "{n}" in DOC_T[lang][a][0] else t
        if lang == "en":
            he = "She" if p["female"] else "He"
            pos = "her" if p["female"] else "his"
            subj = n if (i == 0 or named) else he
            s = t.format(n=n, p=subj, p_l=subj if (i == 0 or named) else he.lower(), pos=(n + "'s") if named else pos,
                         pos_c=(n + "'s") if (i == 0 or named) else pos.capitalize(),
                         v=value(p, a, lang))
            s = s[0].upper() + s[1:]
        else:
            subj = n if (i == 0 or named) else ("彼女" if p["female"] else "彼")
            s = t.format(n=n, p=subj, v=value(p, a, lang))
            if named and "{p}" not in t and "{n}" not in t:
                s = n + "は" + s
        sents.append(s)
    return (" " if lang == "en" else "").join(sents)


def question(p: dict, a: str, lang: str) -> tuple[str, str]:
    return Q_T[lang][a].format(n=p["name"][lang]), value(p, a, lang)


UNK = {"en": "unknown", "ja": "不明"}


def sample(rng: random.Random, k: int = 1, xling: float = 0.3, unk: bool = False, named: bool = False) -> dict:
    """k documents (one target); returns texts and one QA about the target. unk=True: the target's document is
    replaced by an unrelated one, so the answer is not in memory (gold = "unknown" / "不明", A3 abstention)."""
    people = [new_person(rng) for _ in range(k)]
    langs = [rng.choice(["en", "ja"]) for _ in range(k)]
    t = rng.randrange(k)
    ql = langs[t] if rng.random() > xling else ("ja" if langs[t] == "en" else "en")
    a = rng.choice(ATTRS)
    q, ans = question(people[t], a, ql)
    if unk:
        people[t] = new_person(rng)
        ans = UNK[ql]
    docs = [doc(p, l, rng, named) for p, l in zip(people, langs)]
    return {"docs": docs, "target": t, "q": q, "a": ans, "attr": a, "doc_lang": langs[t], "q_lang": ql, "unk": unk}


if __name__ == "__main__":
    rng = random.Random(0)
    for _ in range(4):
        s = sample(rng, 2)
        print(s["docs"][s["target"]], "\n  Q:", s["q"], "A:", s["a"], s["doc_lang"], s["q_lang"])


# ---------------------------------------------------------------- E-SKILL: procedures as memories (I2)
OPS = ["⊕", "⊗", "△", "◇", "☆", "♯"]


def skill_sample(rng: random.Random, k: int = 1, xling: float = 0.3, unk: bool = False) -> dict:
    """k operator definitions (random coefficients, so they cannot be memorised); question applies one of them.
    The answer needs the procedure stored in memory, not a fact lookup."""
    ops = rng.sample(OPS, k)
    defs, docs, langs = [], [], []
    for op in ops:
        a, b, c = rng.randint(1, 4), rng.randint(1, 4), rng.randint(0, 9)
        lang = rng.choice(["en", "ja"])
        defs.append((a, b, c))
        langs.append(lang)
        if lang == "en":
            docs.append(f"Definition: x {op} y means {a} times x plus {b} times y plus {c}.")
        else:
            docs.append(f"定義: x {op} y は x の{a}倍と y の{b}倍と{c}の和を表す。")
    t = rng.randrange(k)
    x, y = rng.randint(1, 9), rng.randint(1, 9)
    a, b, c = defs[t]
    ql = langs[t] if rng.random() > xling else ("ja" if langs[t] == "en" else "en")
    q = f"Compute {x} {ops[t]} {y}." if ql == "en" else f"{x} {ops[t]} {y} を計算せよ。"
    ans = str(a * x + b * y + c)
    if unk:
        a2, b2, c2 = rng.randint(1, 4), rng.randint(1, 4), rng.randint(0, 9)
        other = [o for o in OPS if o not in ops][0]
        docs[t] = (f"Definition: x {other} y means {a2} times x plus {b2} times y plus {c2}." if langs[t] == "en"
                   else f"定義: x {other} y は x の{a2}倍と y の{b2}倍と{c2}の和を表す。")
        ans = UNK[ql]
    return {"docs": docs, "target": t, "q": q, "a": ans, "attr": "op", "doc_lang": langs[t], "q_lang": ql, "unk": unk}


_BN = ["Ann", "Bob", "Cid", "Dee", "Eli", "Fay", "Gus", "Hal", "Ivy", "Jon", "Kim", "Leo", "Mia", "Ned", "Oli", "Pam"]
_BA = {"city": ["Rome", "Oslo", "Lima", "Kyiv", "Doha", "Bern", "Riga", "Hanoi"],
       "drink": ["tea", "milk", "soda", "juice", "cocoa", "water", "coffee", "cider"],
       "color": ["red", "blue", "green", "pink", "gray", "gold", "black", "white"]}


def bind_named_sample(rng: random.Random, k: int = 1, xling: float = 0.0, unk: bool = False) -> dict:
    """Control for bind: the name is repeated in every sentence (no pronoun), so one lookup suffices."""
    return bind_sample(rng, k, xling, unk, named=True)


def bind_sample(rng: random.Random, k: int = 1, xling: float = 0.0, unk: bool = False, named: bool = False) -> dict:
    """Minimal binding probe: k people, each with the SAME three attribute types (city, drink, color), stated
    with pronouns after the first mention. The answer needs (person x attribute type) -> value."""
    names = rng.sample(_BN, k)
    vals = [{a: rng.choice(v) for a, v in _BA.items()} for _ in names]
    docs = []
    for n, v in zip(names, vals):
        sent = [f"{n} lives in {v['city']}.", f"This person likes {v['drink']}.", f"The favorite color is {v['color']}."]
        if named:
            sent = [f"{n} lives in {v['city']}.", f"{n} likes {v['drink']}.", f"The favorite color of {n} is {v['color']}."]
        docs.append(" ".join(sent))
    t = rng.randrange(k)
    attr = rng.choice(list(_BA))
    q = {"city": f"Where does {names[t]} live?", "drink": f"What does {names[t]} like?",
         "color": f"What is the favorite color of {names[t]}?"}[attr]
    return {"docs": docs, "target": t, "q": q, "a": vals[t][attr], "attr": attr, "doc_lang": "en", "q_lang": "en",
            "unk": False}


def bios_named_sample(rng, k=1, xling=0.3, unk=False):
    return sample(rng, k, xling, unk, named=True)


DATASETS = {"bios": sample, "biosn": bios_named_sample, "skill": skill_sample, "bind": bind_sample, "bindn": bind_named_sample}
