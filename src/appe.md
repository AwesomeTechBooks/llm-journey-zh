# 附录 E 术语中英对照

同一个东西在论文、代码和中文文章里常常有三个名字：论文写 attention，代码里是 `attn`，中文文章里叫“注意力”。这个附录把本书用到的术语排成一张表，给出中文、English、一句话解释和第一次讲它的章节。

表里现在有 120 条，覆盖 35 章，另有 12 组容易混的术语单列在 E.3。

## E.1 术语表怎么读

{{#fig appe/term_map}}

{{#figref appe/term_map}} 用“注意力”走了一遍：图里画了中文名、English、第一次讲它的章节；解释在表里，第五列“易混项”不画进表，单独连到 E.3。

`terms.tsv` 是五列：中文、English、解释、首次出现、易混项。页面上的表按中文、English、首次出现、解释排，解释放最后是为了不被长英文名挤断；易混项是一串用 `|` 分开的术语名。

- 没有通行中文译名的词保留英文，例如 token、logits、softmax；`token` 在中文列也写 token。
- “首次出现”填本书第一次系统讲这条术语的章节，不是字符串第一次冒出来的地方；只在举例里顺带提到、没有解释的词不收。
- 英文名以论文和代码里的主写法为准，中文名以本书第一次讲它的章节为准；术语只从正文各章收，其他附录不另收词。

{{#viz appe/0_1_terms terms}}

表按首次出现排序。[第 2 章](ch02.md)和[第 5 章](ch05.md)各 7 条最多；[第 8 章](ch08.md)、[第 10 章](ch10.md)、[第 29 章](ch29.md)、[第 30 章](ch30.md)各 6 条；最少的章 1 条。

`0_1` 读同一份 TSV，做十一项检查。输出第一行是 120 条、35 章、12 组；下面的检查表全是 0 才算通过。

<details class="code-pop"><summary>完整代码和输出：0_1_terms.py</summary>

```python
{{#include code/appe/0_1_terms.py}}
```

```text
{{#include code/appe/0_1_terms.out}}
```

</details>

检查里最有用的是“术语不在所标章节”：改了正文、删了一个词，它会立刻指出来。空解释、重复、排序也在同一张表里，改表时一起看。

## E.2 术语的章节分布

{{#fig appe/index_flow}}

{{#figref appe/index_flow}} 是两步聚合：先按首次出现归并到章，再数条数；条数一路进部分柱，一路进逐章表。

{{#viz appe/0_2_index by_part}}

第三部分（注意力和 Transformer）22 条最多；第四部分 13 条，第二、五、七部分各 12 条；第六、九、十部分各 9 条最少。

单章最多的是[第 2 章](ch02.md)和[第 5 章](ch05.md)，各 7 条；[第 8 章](ch08.md)、[第 10 章](ch10.md)、[第 29 章](ch29.md)、[第 30 章](ch30.md)各 6 条。第 2 章讲把字变成向量，第 5 章讲编码器-解码器，第 30 章讲量化原理。

{{#viz appe/0_2_index index}}

表按正文顺序，每章都至少 1 条。查“这一章我该先知道什么”时，先看这一章有几条，再回 E.1 找那一章的行。

<details class="code-pop"><summary>完整代码和输出：0_2_index.py</summary>

```python
{{#include code/appe/0_2_index.py}}
```

```text
{{#include code/appe/0_2_index.out}}
```

</details>

## E.3 容易混的几组

同名检查找两种碰撞：同一个 English 对应两个中文，或同一个中文对应两个 English。干净的表里两种都是 0 组；一旦不是 0，`0_3` 会列出撞在一起的术语，提示要么统一译名，要么在解释里区分。

- **token / 字 / 词**：字是汉字字符，词是语言学单位，token 是分词器切出来的单位。一个 token 可能是一个字、半个字（一个字节）、几个字或一个词；[第 10 章](ch10.md)量了同一句话在三个分词器下的切法。
- **困惑度 / 交叉熵**：\( \mathrm{PPL} = \exp(\mathrm{CE}) \)，CE 是每个 token 的平均负对数概率。分词器不同，一条文本切出的 token 数不同，平均的分母也不同，所以 PPL 不能直接比；[第 32 章](ch32.md)改成按字归一化。
- **量化 / 蒸馏 / 剪枝**：量化改数值精度，蒸馏改训练信号（学生模型学教师），剪枝改结构。目标都是更小或更快，损失的来源不同。本书[第 5 章](ch05.md)的“剪枝”指束搜索丢掉前缀，模型剪枝没有展开。
- **预训练 / 微调 / 后训练**：预训练在海量无标注文本上学通用表示，微调把模型接到具体任务上，后训练改的是行为。SFT 在[第 24 章](ch24.md)，RLHF/PPO 和 DPO 在[第 26 章](ch26.md)，GRPO 在[第 27 章](ch27.md)。

{{#fig appe/confusables}}

{{#figref appe/confusables}} 用困惑度和交叉熵走了一遍：两个术语并排，各自标出第一次讲它的章节，中间写差别 `PPL = exp(CE)`。

{{#viz appe/0_3_pairs pairs}}

表里是 12 组、28 条，组内按概念顺序排；组名写在每组第一行前面，每个术语的中文和 English 放在同一格。

`0_3` 最后有一段自检：把“自注意力”的 English 改成 `attention`，再跑同一个检查。输出是 1 组、2 条，列出“注意力 / 自注意力”，并提示要么统一译名，要么在解释里区分。

这也是改表时最该先跑的一步。同名不是格式问题，是同一个词在不同章指了不同东西；术语表最怕的就是这个。

<details class="code-pop"><summary>完整代码和输出：0_3_pairs.py</summary>

```python
{{#include code/appe/0_3_pairs.py}}
```

```text
{{#include code/appe/0_3_pairs.out}}
```

</details>

## 速查

| 名字 | 是什么 | 注意 |
|---|---|---|
| 首次出现 | 第一次系统讲这条术语的章 | 不是字符串第一次出现；延伸阅读不算 |
| 易混项 | 同一 English 或同一中文的碰撞 | `0_1` 查重名，`0_3` 连组 |
| 术语上限 | 只收正文第一次讲的概念 | 表会随正文改动过时 |
| token / 字 / 词 | 三种切分单位 | 一个 token 可能半个字、几个字或一个词 |
| 困惑度 | \(\exp(\mathrm{CE})\) | 分词器不同，平均的分母不同 |
| 量化 / 蒸馏 / 剪枝 | 精度 / 训练信号 / 结构 | 都更小更快，损失来源不同 |
| 英文名 / 中文名 | 论文和代码的主写法 / 本书第一次讲 | 变体写进解释 |
| 维护 | 改章后重跑 `0_1` | 章节号、空解释、排序一起查 |

## 思考题

1. 同一句中文，用字表和 GPT-2 的字节级 BPE 切，token 数会差多少？如果困惑度按 token 算，为什么不能直接和 Qwen3 比？要换成什么分母？

   <details><summary>提示</summary>

   [第 10 章](ch10.md)量过：GPT-2 的 token/字是 Qwen3 的两倍多，BERT 基本一字一 token。按 token 算时，一条文本切出的 token 数不同，平均的分母就不同；先按字符或字节归一化，再比。[第 32 章](ch32.md)会给出同一个模型换分母后的两个数。

   </details>

2. 显存不够、又不想重训，量化、蒸馏、剪枝先动哪个？各要付什么代价？

   <details><summary>提示</summary>

   量化通常最省事，但要校准，低比特会掉精度；剪枝改结构，往往要再训或微调；蒸馏要教师和训练，不是免训练。三者可以叠加，但省显存不是免费的。选哪个取决于你手上有没有教师、能不能再跑训练、精度能掉多少。

   </details>

3. 动手：把 `terms.tsv` 里“自注意力”的 English 改成 `attention`，再删掉某条易混项的一半。先猜 `0_1` 和 `0_3` 各会报什么，再跑。

   <details><summary>提示</summary>

   `0_1` 会报英文重复和易混链接不对称；`0_3` 的自检会多出 1 组同名。删半边链接时，组还连得上，但两条不再互指——这正是 `0_1` 的对称检查要抓的。

   </details>

## 延伸阅读

下面四篇用来核对词的用法，本附录不引用它们的结论。

- [Brown 等 2020：Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)：token、few-shot、in-context learning 这些词在论文里的用法。
- [Hoffmann 等 2022：Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)：compute-optimal 训练，以及模型参数量与训练 token 数按比例同步放大的出处。
- [DeepSeek-AI 2024：DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)：MLA、MoE、auxiliary-loss-free 这些术语的现代用法。
- [Hinton、Vinyals、Dean 2015：Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531)：软目标蒸馏的原始论文，E.3 的“蒸馏”一条对应它。
