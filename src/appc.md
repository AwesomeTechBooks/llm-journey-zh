# 附录 C 模型录像：格式和在自己的模型上用

[第 6 章](ch06.md)里的注意力热力图和逐字回放不是截图，而是示例运行时写下的一份 JSON 录像。浏览器拿到这份数据再画成可悬停、可切换样本的实测图，深浅色主题都能自动适配。

{{#fig appc/rec_flow}}

下面把这份录像文件拆开，讲清字段约定、怎么在自己的 PyTorch 模型上用 `Rec` 录制、300 KB 预算怎么花，以及构建前要过哪些检查。

## C.1 录像文件的结构

每个录制示例在同目录写出同名的 `<示例>.rec.json`（由 `common.rec.Rec` 生成）。文件顶层只有三个键：`version`（目前固定为 `1`）、`example`（相对 `src/code/` 的示例路径，不含后缀）和 `views`（视图字典，键是英文 snake_case 视图名）。

`views` 里的每一项对应一张实测图，都必须包含 `kind`（视图类型）和 `title`（图题，不超过 30 字），可选 `note`（图下方的小字说明，不超过 80 字）。`title` 和 `note` 只描述画的是什么以及数据来源，结论留在正文里写。

全书支持九种视图，各自的核心必填字段和预处理器检查的规模上限整理如下：

| `kind` | 用途 | 专有必填字段 | 主要上限 |
|---|---|---|---|
| `heat` | 矩阵热力图 | `samples`（每项含 `name`、`rows`、`cols`、`values`），可选 `slices` | 1–12 样本，1–16 切片，行、列各 ≤ 64 |
| `curve` | 折线曲线 | `x`、`y`、`series`（每项含 `name`、`x`、`y`） | 1–8 条线，每条 ≤ 2000 点 |
| `bar` | 分组柱状图 | `categories`、`series`（每项含 `name`、`values`） | 1–24 类，1–6 系列 |
| `gen` | 逐步生成回放 | `prompt`、`steps`（含 `chosen` 和 `cands` 或 `logits`） | `cands` ≤ 20，`logits` ≤ 50 |
| `strip` | 逐字底色条 | `tokens`、`tracks`（含 `name`，以及 `values` 或 `cats`+`catNames`） | ≤ 1500 字，1–12 轨，≤ 16 类 |
| `tokens` | 分词切块 | `samples`（每项含 `name`、`pieces`，含 `text`、`id`） | 非空样本与切块 |
| `hist` | 分布直方图 | `edges`、`series`（含 `name`、`counts`）、`x`、`y` | 1–4 系列，`edges` 比 `counts` 多 1 |
| `table` | 实测数据表 | `columns`、`rows`，可选 `align` | 每行列数等于 `columns` |
| `scatter` | 二维散点图 | `x`、`y`、`points`（含 `x`、`y`、`label`），可选 `groups` | 1–3000 点，1–8 组 |

此外，两个视图各有容易混淆的可选字段：`heat` 的 `play` 开关只是把算好的静态矩阵逐行显现出来，一般不用；而 `gen` 支持可选的 `src` 原文列表和每步的 `attn` 权重，用来展示每生成一字时模型在看原文的哪里。

拿[第 6 章](ch06.md)的 `ch06/6_2_recite_attention.rec.json` 直接拆开看一眼。下面这段代码只读这份文件，校验全部字段并统计每个视图占用的字节数：

```python
{{#include code/appc/0_1_anatomy.py:inspect}}
```

{{#viz appc/0_1_anatomy anatomy}}

看“字节数”和“占比”两列：整份文件共 18713 字节（18.27 KB），只用到 `Rec` 300000 字节上限的 6.2%。两条曲线 `acc_by_len` 和 `val_loss` 合起来才 902 字节（4.8%），外层包装只占 96 字节（0.5%），真正吃空间的是 `align` 这张热力图——仅三个样本（最大 32×32），就占了 17715 字节（94.7%）。

<details class="code-pop"><summary>完整代码和输出：0_1_anatomy.py</summary>

```python
{{#include code/appc/0_1_anatomy.py}}
```

```text
{{#include code/appc/0_1_anatomy.out}}
```

</details>

这份 JSON 一律由示例程序自动写出，**不能手改**。一方面，构建流程按示例源码哈希追踪输出和录像是否过期，重跑会直接覆盖手改内容，手改也会让页面数字和 `.out` 脱节；另一方面，JSON 里只要多删一个逗号或一格数值，长度就对不上，C.4 节会直接演示校验器怎么把它拦下来。

## C.2 在自己的模型上用 `Rec`

想把自己模型里的损失、隐状态或单个神经元录成同样的实测图，不需要改动模型主体的 `forward` 结构。标准做法是在感兴趣的子模块上挂 PyTorch 的前向钩子（forward hook），把中间张量旁路取出来，切小后再交给 `Rec`。

{{#fig appc/toy_model}}

下面构造一个 2 层字符级 GRU 玩具模型（隐藏维度 32，约 402K 参数），在全唐诗语料上固定种子训练 50 步。前向钩子这样挂：

```python
{{#include code/appc/0_2_toy_rec.py:hook}}
```

这里有三个小细节：一是兼容返回值可能是元组（如 `nn.GRU` 和多数 Transformer 层返回 `(hidden, state)`）；二是立刻 `.detach().float().cpu()`，避免把计算图留在显存里；三是录完后调用 `handle.remove()` 摘掉钩子。

拿到训练损失和两首测试五绝的隐状态后，用 `Rec` 一次录下 `curve`、`heat`、`strip` 三种视图：

```python
{{#include code/appc/0_2_toy_rec.py:record}}
```

注意不要在传给 `Rec` 之前手动 `round()`：`Rec` 会把所有浮点数统一保留 4 位有效数字，提前舍入会造成二次取整，导致图里的数和 `.out` 对不上。另外，传入的数组形状和长度必须与标签严格一致——`heat` 的 `values` 要和 `rows`、`cols` 对应，`strip` 的轨道长度要等于 `tokens` 的长度。

先看训练曲线：

{{#viz appc/0_2_toy_rec loss}}

50 步里，验证交叉熵从第 0 步的 8.704 nat 降到第 50 步的 6.657 nat，训练损失也同步从第 1 步的 8.703 nat 降到第 50 步的 6.643 nat。玩具模型虽然很小，但确实在真实学习语料分布。

再看从嵌入层、第 1 层和第 2 层抽出的隐状态均方根幅值（RMS 范数）：

{{#viz appc/0_2_toy_rec hidden}}

看第 1 层和第 2 层的最左一列：五绝 1 首字“雪”的幅值只有 0.3752 和 0.727（五绝 2 首字“昔”是 0.2993 和 0.5344）。往右读入时，第 1 层经前几个字逐步爬升后多停在 0.86–0.92（句号处达 0.93–0.96），第 2 层则从第 2 个字起就跳升到 0.95–0.98。这是因为 GRU 的初始隐状态是全零向量，状态幅值随序列推进逐步累积；而嵌入行不受历史影响，各字在 0.7568–1.325 之间起伏。

最后把两首诗拼成一段 49 字的文本，按方差自动挑出两层变化最剧烈的单个神经元，画成逐字着色条：

{{#viz appc/0_2_toy_rec neuron}}

切换查看“第 1 层 #5”（方差 0.390）和“第 2 层 #0”（方差 0.458）：每到句号“。”处都猛跌到深负值（最低 -0.9547 和 -0.9846，常延续到下句首字），逗号“，”处落到 -0.26 至 -0.55；多数分句临近标点时升至高正值（最高 0.9807 和 0.9656），但仅训 50 步并不稳定，如“梅”在句号前已提前转负（-0.5981 和 -0.7208）。模型还写不出诗意，最先抓住的就是五言诗每五字出现标点的节律。

<details class="code-pop"><summary>完整代码和输出：0_2_toy_rec.py</summary>

```python
{{#include code/appc/0_2_toy_rec.py}}
```

```text
{{#include code/appc/0_2_toy_rec.out}}
```

</details>

整份 `0_2_toy_rec.rec.json` 包含三张实测图，总共只有 3854 字节（`loss` 828 字节、`hidden` 1630 字节、`neuron` 1316 字节）。需要提醒的是，这个 402K 参数的 2 层玩具只是为了演示录制流程，它的神经元响应格外干净；真实大模型里的注意力与隐状态要复杂得多，可以对照[第 6 章](ch06.md)和[第 33 章](ch33.md)的录像来看。

若要把 `Rec` 搬到自己的项目里独立使用，`common/rec.py` 只依赖 Python 标准库；复制到项目后去掉 `common.paths.CODE`（把 `Rec.__init__` 里的 `self.example` 改成直接传入示例名）即可生成同格式的 `.rec.json`。

## C.3 录什么、不录什么；300 KB 上限

为什么 C.2 节只录每层的 RMS 标量和两个神经元，而不是把整块隐状态张量直接存进 JSON？算一笔字节账就清楚了：`Rec.save()` 把单个录制文件限制在 300000 字节以内，页面构建预处理器也设了 307200 字节（300 KB）的硬上限，超过就直接报错。

{{#fig appc/slice}}

一个批大小 64、长度 128、隐藏维度 384 的常规隐状态张量，共有 3,145,728 个数，哪怕按 bf16 二进制存也要 6.00 MB。退一步，只切出 1 个样本 `[128, 384]` 写成 JSON，经 4 位有效数字取整后仍有 343.87 KB（不取整的原始 float64 高达 942.88 KB），单个样本就已经撞破上限。

下面从九种视图里挑出五种大体积视图，分别生成不同规模的合成数据，实测 4 位有效数字紧凑 JSON 与原始 float64 JSON 的确切字节数：

{{#viz appc/0_3_budget budget}}

把每种视图里偏大的代表配置抽出来，对比取整前后的文件大小：

{{#viz appc/0_3_budget bytes}}

从表和柱状图里能看出三条直接影响录制设计的结论：

- **`heat` 最先撞上 300 KB 墙**：按 `Rec` 300,000 字节（约 292.97 KB，1 KB = 1024 B）上限算，虽然预处理器在结构上允许 64×64 热力图带 16 个切片，但 64×64×16 序列化后高达 540.96 KB（占上限 184.6%），一定会被拒。单样本合成数据下，64×64 最多约装下 8 个切片（270.83 KB，92.4%），多样本或含大量负值时还会更少；如果要跨很多层或头对比，应把序列长度切到 32×32（单切片仅 8.59 KB）。
- **4 位有效数字取整救了 `strip` 和 `curve`**：满配的 `strip`（1500 字×12 轨）和 `curve`（8 线×2000 点）取整后分别是 140.59 KB（48.0%）和 161.78 KB（55.2%），都能安全放进单文件；如果不取整直接写原始 float64，两者会膨胀到 355.25 KB 和 356.47 KB，全都超限。
- **`scatter` 和 `gen` 空间充裕**：3000 个散点占 112.37 KB（38.4%），32 步带 top-50 logits 的生成回放仅占 23.89 KB（8.2%）。

<details class="code-pop"><summary>完整代码和输出：0_3_budget.py</summary>

```python
{{#include code/appc/0_3_budget.py}}
```

```text
{{#include code/appc/0_3_budget.out}}
```

</details>

落到日常录制，原则很简单：**只录页面上真要给读者看的那一小片**。训练曲线按固定间隔（例如每 50 步或 200 步）采样；热力图只选 1–3 个代表样本、少量层或头；生成回放只留前 10–50 个候选而不是整个词表；序列化一律去掉缩进和多余空格（`Rec.save()` 已经默认用 `separators=(",", ":")`）。

## C.4 检查清单

写好录制代码后，数据要连过两道关：运行示例时 `Rec` 先做一次即时检查，页面构建时预处理器再按“章节:行号”把每个被引用的视图完整校验一遍，任何一项不通过都会中止构建。

{{#fig appc/check_flow}}

一套完整的离线检查清单包含七项：

1. **文件存在且是合法 UTF-8 JSON**：路径与 `{{#viz}}` 引用一致，文件能正常解析。
2. **文件大小不超限**：不超过 300 KB（`Rec` 限 300000 字节，预处理器限 307200 字节）。
3. **顶层字段正确**：`version` 必须是整数 `1`，`views` 是非空对象。
4. **视图存在且 `kind` 已知**：`kind` 属于九种约定类型之一，`title` 非空且不超过 30 字，`note` 不超过 80 字。
5. **必填字段齐全、数组等长**：`heat` 的 `values` 形状严格匹配 `rows`/`cols`（有 `slices` 时匹配 `[切片][行][列]`）；`curve` 的 `x` 与 `y` 等长；`strip` 的轨道长度等于 `tokens`；`hist` 的 `edges` 比 `counts` 多 1；`table` 每行列数等于 `columns`。
6. **无 `NaN` 或 `inf`**：所有数值必须有限；注意 Python 标准库的 `json.loads` 默认会放行非标准的 `NaN` 和 `Infinity`，可以传 `parse_constant` 在解析阶段直接拒绝，或在校验数值字段时用 `math.isfinite()` 逐项拦截。
7. **不超各项规模上限**：例如热力图行列 ≤ 64、切片 ≤ 16，曲线 ≤ 8 线×2000 点，条带 ≤ 1500 字×12 轨。

把这七项写进独立校验模块 `validator.py`，核心入口和热力图形状检查如下：

```python
{{#include code/appc/validator.py:check_core}}
```

其中热力图有二维和带 `slices` 的三维两种形状，单独拆成 `_check_heat` 逐层核对维度与数值类型：

```python
{{#include code/appc/validator.py:check_heat}}
```

用 `0_4_check.py` 扫描本附录的录制目录，前面三个示例的录像全部通过校验：

{{#viz appc/0_4_check check}}

接下来故意**弄坏它**，验证为什么录像绝不能手改。脚本在内存里构造了两个反例：

- **把一个候选概率改成 `NaN`**：传给 `Rec` 时立刻被拒（“录制的数据里有 NaN 或 inf”）；即便绕过 `Rec` 直接把 `NaN` 写进 JSON 文本，校验器的 `parse_constant` 也会报错拦下（“JSON 里出现非法数值常量 'NaN'”）。
- **把 `0_2_toy_rec.rec.json` 里 `hidden` 矩阵第 0 行删掉一格**：不捕获异常再跑校验，程序直接以非零退出码终止，报错 `values[0] 长度（23）和 cols（24）不一致`。放到书稿构建里，预处理器同样会报出对应的章节和行号并让构建失败。

<details class="code-pop"><summary>完整代码和输出：0_4_check.py</summary>

```python
{{#include code/appc/0_4_check.py}}
```

```text
{{#include code/appc/0_4_check.out}}
```

</details>

如果实测图里发现数字不对或想换样本，正确做法是修改示例源码再重新运行，让 `.out`、`.rec.json` 和校验哈希同步更新，而不是打开 JSON 文件手动修补。

## 速查

| 名字 | 是什么 | 注意 |
|---|---|---|
| `<示例>.rec.json` | 示例运行生成的模型录像 JSON | 顶层含 `version`、`example`、`views`，严禁手改 |
| `common.rec.Rec` | 录制器类，提供九种视图方法与 `save()` | 统一保留 4 位有效数字，拒收 `NaN`/`inf`，限 300000 字节 |
| `register_forward_hook` | PyTorch 模块前向钩子 | 回调里立刻 `.detach().float().cpu()`，用完调用 `remove()` |
| 300 KB 上限 | 单个录制文件的体积硬限制 | 单样本合成数据下 64×64 热力图最多约 8 切片；`strip`/`curve` 靠 4 位取整过关 |
| `parse_constant` | `json.loads` 拒绝非标准常量的回调 | 用来拦截手改或异常写出的 `NaN`、`Infinity` |
| 预处理器报错 | 构建时校验 `.rec.json` 失败 | 直接指出“章节:行号”和具体错位字段并中止构建 |

## 思考题

1. 为什么不能把整个隐状态张量都录下来？如果一定要录，应该怎么切？

   <details><summary>提示</summary>

   以 `[64, 128, 384]` 的张量为例，共有 3,145,728 个数，bf16 二进制就占 6.00 MB，序列化成 4 位有效数字 JSON 更是远超 300 KB 上限几十倍（C.3 节实测单样本 `[128, 384]` 已达 343.87 KB）。要录隐状态，必须沿批次、层/头、位置和通道降维或切片：例如只取 1 个样本、少数几层或几个头、截短到 32–64 个位置，或者像 C.2 节那样对通道求 RMS 范数、挑少数高方差神经元，训练过程则每 N 步采样一次。

   </details>

2. 下面这行调用想给 2 个注意力头画 3×4 的热力图，却同时把 `values` 写成了 `[4, 3]`，又在加上 `slices` 后忘了多包一层切片维度。不运行代码，对照 `Rec.heat()` 和 `validator.py` 的 `_check_heat`，判断两者分别会在哪一步报错、如何把 `values` 改对？

   ```python
   # rows 有 3 项，cols 有 4 项，mat 是 4×3 矩阵
   rec.heat("attn", "注意力", [{"name": "s0", "rows": rows, "cols": cols, "values": mat}], slices=["头 0", "头 1"])
   ```

   <details><summary>提示</summary>

   加上 `slices` 后，`values` 必须是三维列表 `[切片][行][列]`，正确形状应为 `[2, 3, 4]`。把 `[4, 3]` 传给 `Rec.heat()` 时，函数把最外层长度 4 当成切片循环，取出第 0 项（长度 3 的一维数表）刚好通过 `len(m) == len(rows)`，但对内层数字执行 `len(r)` 时会直接触发 `TypeError`；交给 `validator.py` 的 `_check_heat` 则会在最外层先拦下 `values 切片数和 slices（2）不一致`。把两个头各转置成 `[3, 4]` 再装进长度 2 的外层列表即可通过。

   </details>

3. 如果一个视图在页面上要显示“每一步看了哪里”，应该用 `heat` 的 `play` 还是 `gen`？为什么？

   <details><summary>提示</summary>

   应该用 `gen`。`heat` 的 `play` 只是把已经算好的矩阵按行依次显示出来，既看不出这一步有哪些候选字和概率，也没有逐步生成的上下文推进感；而 `gen` 本身就是为逐步生成设计的，每一步同时展示已生成的字、当前候选分布（或温度/top-p 采样滑块），以及 `src` 上对应这一步的 `attn` 注意力高亮，最适合表达“每生成一步看了哪里”。

   </details>

## 延伸阅读

- [Karpathy、Johnson、Fei-Fei 2015：Visualizing and Understanding Recurrent Networks](https://arxiv.org/abs/1506.02078)：把字符级 LSTM 的单个单元激活沿文本着色可视化的早期经典工作，能直接看出追踪引号、括号和行长的神经元。
- [Olsson 等 2022：In-context Learning and Induction Heads](https://arxiv.org/abs/2209.11895)：系统展示如何从注意力权重录像和训练曲线里提炼出 induction head 的机制性结论。
- [Belrose 等 2023：Eliciting Latent Predictions from Transformers with the Tuned Lens](https://arxiv.org/abs/2303.08112)：说明把中间层隐状态读出来看时为什么会出现基偏移，以及如何通过每层仿射校准来读出更可靠的中间预测。
