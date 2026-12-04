"""字节对编码（BPE）的最小实现：反复把出现次数最多的相邻符号对并成一个新符号。

    bpe = BPE(words)          # words: [(符号列表, 出现次数)]
    bpe.merge_one()           # 合并一次；bpe.merges 里记下 (左, 右, 新符号)
    ids = bpe.encode(text)    # 按学到的合并顺序切分新文本

符号用整数 id，itos 是 id 到字符串的对照表；一个合并只增加一个 id，
所以词表大小 = 初始符号数 + 合并次数。计数用“词频 × 词内出现次数”，
每次只改动含这一对符号的那些词，不重扫整个语料。
"""
import heapq
from collections import Counter, defaultdict


class BPE:
    def __init__(self, words):
        self.words = [list(w) for w, _ in words]
        self.freq = [f for _, f in words]
        self.itos, self.stoi = [], {}
        for w in self.words:
            for ch in w:
                if ch not in self.stoi:
                    self.stoi[ch] = len(self.itos)
                    self.itos.append(ch)
        self.words = [[self.stoi[ch] for ch in w] for w in self.words]
        self.initial = len(self.itos)
        self.n_tokens = sum(len(w) * f for w, f in zip(self.words, self.freq))
        self.merges = []                       # [(左 id, 右 id, 新 id)]
        self.pc = Counter()                    # 相邻对 -> 出现次数
        self.pw = defaultdict(set)             # 相邻对 -> 含它的词的下标
        for wi, (w, f) in enumerate(zip(self.words, self.freq)):
            for pair in zip(w, w[1:]):
                self.pc[pair] += f
                self.pw[pair].add(wi)
        self.heap = [(-count, pair) for pair, count in self.pc.items()]
        heapq.heapify(self.heap)

    def _best_pair(self):
        """出现次数最多的一对；堆里可能留着旧计数，弹到对得上为止。"""
        while self.heap:
            neg_count, pair = heapq.heappop(self.heap)
            if self.pc.get(pair, 0) == -neg_count:
                return pair
        return None

    def _bump(self, wi, sign):
        """把第 wi 个词里所有相邻对的计数加上 sign × 词频，并维护堆。"""
        f = self.freq[wi] * sign
        for pair, count in Counter(zip(self.words[wi], self.words[wi][1:])).items():
            self.pc[pair] += count * f
            if self.pc[pair] <= 0:
                del self.pc[pair]
                self.pw[pair].discard(wi)
            else:
                self.pw[pair].add(wi)
                heapq.heappush(self.heap, (-self.pc[pair], pair))

    @staticmethod
    def _replace(w, a, b, new):
        """把 w 里所有的 a b 换成 new（一次扫描，不重叠）。"""
        out, i = [], 0
        while i < len(w):
            if i + 1 < len(w) and w[i] == a and w[i + 1] == b:
                out.append(new)
                i += 2
            else:
                out.append(w[i])
                i += 1
        return out

    # ANCHOR: merge
    def merge_one(self):
        pair = self._best_pair()
        if pair is None:
            return None
        a, b = pair
        new = len(self.itos)                   # 新符号的 id
        self.itos.append(self.itos[a] + self.itos[b])
        for wi in list(self.pw.pop(pair, ())):  # 只改含这一对的词
            self._bump(wi, -1)                 # 先减掉旧的相邻对计数
            self.pw[pair].discard(wi)          # _bump 可能把它加回来，这里再拿掉
            w = self.words[wi]
            self.words[wi] = self._replace(w, a, b, new)
            self.n_tokens -= (len(w) - len(self.words[wi])) * self.freq[wi]
            self._bump(wi, +1)                 # 再加上新的相邻对计数
        self.merges.append((a, b, new))
        return pair
    # ANCHOR_END: merge

    def train(self, n_merges):
        for _ in range(n_merges):
            if self.merge_one() is None:
                break
        return self

    def encode(self, text, n_merges=None):
        """按前 n_merges 个合并切分 text，返回符号 id 列表；没见过的字各自成一个符号。"""
        ids = [self.stoi.get(ch, -1) for ch in text]
        for a, b, new in self.merges[:n_merges]:
            ids = self._replace(ids, a, b, new)
        return ids
