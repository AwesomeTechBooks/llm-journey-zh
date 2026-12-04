"""第 32 章公用工具：评测集读取、选项重排、答案抽取、批量生成与有名/冷门诗配对。"""
import collections
import json
import random
import re

import torch

from common.paths import DATA
from common.poems import dedup_poems, load_poems

# 《唐诗三百首》与全唐诗语料（近体四类）对上的首句快照
TANG300_FIRST_LINES = frozenset({
    "一丘常欲卧", "一枝秾艳露凝香", "一枝红艳露凝香", "一路经行处", "万壑树参天",
    "三年谪宦此栖迟", "三日入厨下", "上国随缘住", "不知香积寺", "世乱同南去",
    "丞相祠堂何处寻", "中岁颇好道", "为有云屏无限娇", "久为簪组累", "乘兴南游不戒严",
    "乡心新岁切", "二月黄莺飞上林", "云开远见汉阳城", "云想衣裳花想容", "云母屏风烛影深",
    "人事有代谢", "今夜鄜州月", "今朝郡斋冷", "他乡复行役", "仙台下见五城楼",
    "八月湖水平", "兰叶春葳蕤", "冰簟银床梦不成", "凄凄去亲爱", "凄凉宝剑篇",
    "凉风起天末", "几行归去尽", "凤凰台上凤凰游", "别梦依依到谢家", "前年伐月支",
    "劒外忽传收蓟北", "劝君莫惜金缕衣", "功盖三分国", "北斗七星高", "北阙休上书",
    "十二楼中尽晓妆", "十年离乱后", "千山鸟飞绝", "卢家小妇郁金堂", "卢家少妇郁金堂",
    "去年花里逢君别", "古台摇落后", "名花倾国两相欢", "向晚意不适", "君家何处住",
    "君家定何处", "君自故乡来", "君问归期未有期", "吾爱孟夫子", "嗟君此别意何如",
    "回乐峰前沙似雪", "国破山河在", "城上高楼接大荒", "城阙辅三秦", "夕阳度西岭",
    "多情却似总无情", "天地英雄气", "天秋月又满", "太乙近天都", "夫子何为者",
    "奉帚平明金殿开", "娉娉褭褭十三余", "嫁得瞿塘贾", "孤云将野鹤", "客从东方来",
    "客去波平槛", "客路青山外", "宣室求贤访逐臣", "家临九江水", "寂寂竟何待",
    "寂寂花时闭院门", "寒山转苍翠", "寒雨连天夜入湖", "寥落古行宫", "少小离家老大回",
    "山中相送罢", "山寺钟鸣昼已昏", "山暝闻猿愁", "岁岁金河复玉关", "岁暮阴阳催短景",
    "岧嶤太华俯咸京", "岭外音书断", "岭外音书绝", "岱宗夫如何", "嵩云秦树久离居",
    "幽林归独卧", "床前看月光", "归山深浅去", "怀君属秋夜", "怅卧新春白夹衣",
    "戍鼓断人行", "打起黄莺儿", "折戟沉沙铁未销", "摇落深知宋玉悲", "支离东北风尘际",
    "故人具鸡黍", "故人江海别", "故人西辞黄鹤楼", "故关衰草遍", "故园东望路漫漫",
    "故国三千里", "新妆面面下朱楼", "旅馆无良伴", "日光斜照集灵台", "早被婵娟误",
    "时难年饥世业空", "昔人已乘白云去", "昔日戏言身后意", "昔闻洞庭水", "春城无处不飞花",
    "春眠不觉晓", "昨夜星辰昨夜风", "昨夜裙带解", "昨夜风开露井桃", "晚年唯好静",
    "更深月色半人家", "月落乌啼霜满天", "月黑雁飞高", "月黑鴈飞高", "望君烟水阔",
    "朝辞白帝彩云间", "朝闻游子唱离歌", "木落雁南度", "本以高难饱", "朱雀桥边野草花",
    "来是空言去绝踪", "松下问童子", "林卧愁春尽", "林暗草惊风", "桂魄初生秋露微",
    "楚塞三湘接", "楚江微雨里", "此道昔归顺", "歧王宅里寻常见", "残阳西入崦",
    "汉文皇帝有高台", "江汉曾为客", "江雨霏霏江草齐", "泉壑带茅茨", "泠泠七丝上",
    "泪湿罗巾梦不成", "洞门高阁霭余辉", "海上生明月", "清川带长薄", "清时有味是无能",
    "清溪深不测", "清瑟怨遥夜", "清秋幕府井梧寒", "渡远荆门外", "渭城朝雨浥轻尘",
    "渭水自萦秦塞曲", "澹然空水对斜晖", "灞原风雨定", "烟笼寒水月笼沙", "燕台一望客心惊",
    "牛渚西江夜", "独在异乡为异客", "独坐幽篁里", "独怜幽草涧边生", "独有宦游人",
    "猿鸟犹疑畏简书", "玉楼天半起笙歌", "玉阶生白露", "瑶池阿母绮窗开", "生涯岂料承优诏",
    "白日依山尽", "相见时难别亦难", "碧阑干外绣帘垂", "禁门宫树月痕过", "离离原上草",
    "秦时明月汉时关", "积雨空林烟火迟", "移家虽带郭", "移舟泊烟渚", "空山不见人",
    "空山新雨后", "紫泉宫殿锁烟霞", "繁华事散逐香尘", "红叶晚萧萧", "红烛秋光冷画屏",
    "红豆生南国", "纱窗日落渐黄昏", "细草微风岸", "终南阴岭秀", "绛帻鸡人送晓筹",
    "绿螘新醅酒", "美人卷珠帘", "群山万壑赴荆门", "联步趋丹陛", "舍南舍北皆春水",
    "花近高楼伤客心", "花隐掖垣暮", "苍苍竹林寺", "苏武魂销汉使前", "荒戍落黄叶",
    "莺啼燕语报新年", "落帆逗淮镇", "落魄江南载酒行", "葡萄美酒夜光杯", "蓬门未识绮罗香",
    "虢国夫人承主恩", "蜀主窥吴幸三峡", "蜀僧抱绿绮", "蝉鸣空桑林", "西山白雪三奇戍",
    "西晋楼船下益州", "西陆蝉声唱", "誓扫匈奴不顾身", "诸葛大名垂宇宙", "谁谓伤心画不成",
    "调角断清秋", "谓城朝雨浥轻尘", "谢公最小偏怜女", "近寒食雨草萋萋", "远送从此别",
    "迢递三巴路", "迢遰三巴路", "道由白云尽", "遥夜泛清瑟", "重帷深下莫愁堂",
    "野幕敞琼筵", "金陵津渡小山楼", "锦瑟无端五十弦", "长簟迎风早", "闲坐悲君亦自悲",
    "闺中少妇不曾愁", "闻道黄龙戍", "阳月南飞雁", "隐隐飞桥隔野烟", "露气寒光集",
    "青山横北郭", "静夜四无邻", "风急天高猨啸哀", "飒飒东风细雨来", "饮马渡秋水",
    "高阁客竟去", "鸡鸣紫陌曙光寒", "鸣筝金粟柱", "鹫翎金仆姑", "黄河远上白云间",
    "黄砂直上白云间",
})

GAOKAO_FILES = [
    ("生物", "gaokao_2010-2022_Biology_MCQs.json", 32),
    ("历史", "gaokao_2010-2022_History_MCQs.json", 32),
    ("政治", "gaokao_2010-2022_Political_Science_MCQs.json", 32),
    ("语文", "gaokao_2010-2022_Chinese_Lang_and_Usage_MCQs.json", 24),
]

LETTERS = ("A", "B", "C", "D")


def _parse_mcq(question):
    """把题干和 A/B/C/D 四个选项分开；解析失败返回 None。"""
    m = re.search(
        r"(?:^|\n|\s)A[\.、．]\s*(.*?)\s+B[\.、．]\s*(.*?)\s+C[\.、．]\s*(.*?)\s+D[\.、．]\s*(.*?)$",
        question.strip(),
        re.S,
    )
    if not m:
        return None
    stem = question[: m.start()].strip()
    opts = [g.strip() for g in m.groups()]
    if not stem or any(not o for o in opts):
        return None
    return stem, opts


def load_gaokao_mcqs(seed=32):
    """分层抽样 120 道 GAOKAO 单选四选一，另返回 5 道不重叠的 few-shot 示例。"""
    rng = random.Random(seed)
    eval_items, shot_pool = [], []
    for subj, fname, quota in GAOKAO_FILES:
        raw = json.loads((DATA / "eval" / fname).read_text(encoding="utf-8"))["example"]
        parsed = []
        for x in raw:
            ans = x.get("answer", [])
            if len(ans) != 1 or ans[0] not in LETTERS:
                continue
            res = _parse_mcq(x["question"])
            if res is None:
                continue
            stem, opts = res
            parsed.append({"subject": subj, "stem": stem, "options": opts, "answer": ans[0]})
        rng.shuffle(parsed)
        eval_items.extend(parsed[:quota])
        shot_pool.extend(parsed[quota : quota + 2])
    # 5-shot 覆盖全部 4 个科目（生物 2 题，其余各 1 题），与评测集严格不重叠
    shots = [shot_pool[0], shot_pool[2], shot_pool[4], shot_pool[6], shot_pool[1]]
    return eval_items, shots


def reorder_mcq(item, mode, seed=0):
    """按 mode 重排四个选项并返回新题字典：orig（不变）/ shuffle（打乱）/ all_a（答案挪到 A）。"""
    opts = list(item["options"])
    ans_idx = LETTERS.index(item["answer"])
    if mode == "orig":
        order = [0, 1, 2, 3]
    elif mode == "all_a":
        order = [0, 1, 2, 3]
        order[0], order[ans_idx] = order[ans_idx], order[0]
    elif mode == "shuffle":
        order = [0, 1, 2, 3]
        random.Random(seed).shuffle(order)
    else:
        raise ValueError(mode)
    new_opts = [opts[i] for i in order]
    new_ans = LETTERS[order.index(ans_idx)]
    return {**item, "options": new_opts, "answer": new_ans}


def format_mcq(item, with_answer=False):
    """格式化一道四选一题。"""
    lines = [f"题目：{item['stem']}"]
    for k, opt in zip(LETTERS, item["options"]):
        lines.append(f"{k}. {opt}")
    lines.append(f"答案：{item['answer']}" if with_answer else "答案：")
    return "\n".join(lines)


def load_gsm8k(n=40, n_shots=4, seed=32):
    """从 gsm8k_test.parquet 抽样 n 道评测题和 n_shots 道不重叠示例题。"""
    import pyarrow.parquet as pq

    tbl = pq.read_table(DATA / "eval" / "gsm8k_test.parquet")
    rows = []
    for i in range(tbl.num_rows):
        q = tbl["question"][i].as_py().strip()
        a = tbl["answer"][i].as_py().strip()
        m = re.search(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", a)
        if m:
            gold = float(m.group(1).replace(",", ""))
            rows.append({"question": q, "solution": a, "gold": gold})
    rng = random.Random(seed)
    picked = rng.sample(rows, n + n_shots)
    return picked[:n], picked[n:]


# ANCHOR: extract
def extract_choice(text):
    """从模型输出里抽选中的选项字母（A/B/C/D）；抽不到返回 None。"""
    s = text.strip()
    if not s:
        return None
    m = re.match(r"^\s*(?:答案[：:\s]*)?(?:\*\*)?([ABCD])(?:\*\*)?(?![A-Za-z])", s)
    if m:
        return m.group(1)
    m = re.search(r"(?:答案|选择|选)\s*(?:为|是|[：:])?\s*(?:\*\*)?([ABCD])(?:\*\*)?(?![A-Za-z])", s)
    if m:
        return m.group(1)
    hits = re.findall(r"(?<![A-Za-z])([ABCD])(?![A-Za-z])", s[:32])
    return hits[0] if len(set(hits)) == 1 else None


def extract_number(text):
    """从 GSM8K 输出里抽最终数值：优先找 #### 后的数，否则取最后一行里的最后一个数。"""
    m = re.search(r"####\s*\$?\s*([-+]?\d[\d,]*(?:\.\d+)?)", text)
    if m:
        return float(m.group(1).replace(",", ""))
    m = re.search(r"(?:answer|答案)\s*(?:is|为|是|[：:])\s*\$?\s*([-+]?\d[\d,]*(?:\.\d+)?)", text, re.I)
    if m:
        return float(m.group(1).replace(",", ""))
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    return float(nums[-1].replace(",", "")) if nums else None
# ANCHOR_END: extract


@torch.no_grad()
def generate_batch(model, tok, prompts, max_new_tokens=32, batch_size=8, greedy=True,
                   temperature=0.7, top_p=0.9, seed=0):
    """左填充批量生成，返回 [(生成文字, 生成 token 数), ...]。"""
    orig_side = tok.padding_side
    orig_pad = tok.pad_token_id
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    results = []
    try:
        for start in range(0, len(prompts), batch_size):
            batch = prompts[start : start + batch_size]
            enc = tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            in_len = enc.input_ids.shape[1]
            if not greedy:
                torch.manual_seed(seed + start)
                torch.cuda.manual_seed_all(seed + start)
            kw = {"do_sample": False} if greedy else {"do_sample": True, "temperature": temperature, "top_p": top_p}
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                pad_token_id=tok.pad_token_id,
                **kw,
            )
            for row in out:
                gen_ids = row[in_len:]
                # 截到第一个 eos / pad
                stop = [tok.eos_token_id, tok.pad_token_id]
                cut = len(gen_ids)
                for idx, tid in enumerate(gen_ids.tolist()):
                    if tid in stop:
                        cut = idx
                        break
                gen_ids = gen_ids[:cut]
                results.append((tok.decode(gen_ids, skip_special_tokens=True).strip(), len(gen_ids)))
    finally:
        tok.padding_side = orig_side
        tok.pad_token_id = orig_pad
    return results


def match_contamination_pairs(per_form=15, seed=32):
    """按体裁与长度 1:1 配对《唐诗三百首》有名诗与冷门 test 诗（默认共 60 对）。"""
    rng = random.Random(seed)
    all_p = dedup_poems(load_poems())
    author_cnt = collections.Counter(p["author"] for p in all_p)
    forms = ("五绝", "七绝", "五律", "七律")

    famous_by_key = collections.defaultdict(list)
    obscure_by_key = collections.defaultdict(list)
    for p in all_p:
        if p["form"] not in forms or not p["lines"]:
            continue
        key = (p["form"], len(p["text"]))
        if p["lines"][0] in TANG300_FIRST_LINES:
            famous_by_key[key].append(p)
        elif p["split"] == "test" and author_cnt[p["author"]] <= 20:
            obscure_by_key[key].append(p)

    famous, obscure = [], []
    for form in forms:
        keys = sorted(k for k in famous_by_key if k[0] == form and obscure_by_key[k])
        f_pool, o_pool = [], []
        for k in keys:
            fs = list(famous_by_key[k])
            os_ = list(obscure_by_key[k])
            rng.shuffle(fs)
            rng.shuffle(os_)
            m = min(len(fs), len(os_))
            f_pool.extend(fs[:m])
            o_pool.extend(os_[:m])
        pairs = list(zip(f_pool, o_pool))
        rng.shuffle(pairs)
        for fp, op in pairs[:per_form]:
            famous.append(fp)
            obscure.append(op)
    return famous, obscure
