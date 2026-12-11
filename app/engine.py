"""
混批语义码束搜索预占配额 —— 核心引擎（纯 Python 标准库）。

语义:
  L   码长, 1..8
  V   词表大小 (码位取值 0..V-1), V >= 2
  D   语义维度, D >= 1
  W   [V][D] 有限实数词表矩阵
  tau 正实数温度
  上架商品: 唯一号 sku、不重 L 位码 (每位 0..V-1)、正整数配额, 或下架

解码: 逐位以 全表 h W^T / tau 的指数归一 (log-softmax) 累加对数概率,
      以 h <- 0.5 h + W[x] 更新隐状态; 初始隐状态 h = q。
      只保留“在架且该前缀仍有可售余量 > 0”的前缀, 取前 K 条
      (同分小码先)。softmax 永远在全表 V 个词上归一化,
      售罄/下架前缀仅在剪枝阶段被剔除, 不改变概率本身。

存储: 商品以紧凑 tuple 保存; 可售前缀用增量前缀树 (trie) 维护,
      建单/释单/配额跨界仅 O(L) 次节点计数增减, 不全量重建;
      解码沿 trie 下钻判活, 与商品总数解耦 (2 万商品 L=6 远低于 64 MiB)。
"""

from __future__ import annotations

import threading
from array import array
from math import log, exp

# 规格允许的缩放下/上限
SCALE_MIN = 1e-150
SCALE_MAX = 1e150


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) \
        and x == x and x not in (float("inf"), float("-inf"))


# 商品记录字段 (紧凑 tuple, 避免 dataclass/字典开销)
P_SKU, P_CODE, P_QUOTA, P_REMAIN, P_ACTIVE, P_ORDERS = range(6)


class Engine:
    def __init__(self):
        self.lock = threading.RLock()
        self.reset(1, 2, 1, [[0.0], [0.0]], 1.0)

    # ------------------------------------------------------------------ config
    def reset(self, L: int, V: int, D: int, W, tau: float):
        """全量重置配置并清空全部商品/订单/余量。"""
        if not isinstance(L, int) or isinstance(L, bool) or not (1 <= L <= 8):
            raise ValueError("L 必须为 [1,8] 内整数")
        if not isinstance(V, int) or isinstance(V, bool) or V < 2:
            raise ValueError("V 必须为 >=2 的整数")
        if not isinstance(D, int) or isinstance(D, bool) or D < 1:
            raise ValueError("D 必须为 >=1 的整数")
        if not isinstance(W, list) or len(W) != V:
            raise ValueError("W 必须是 V 行的矩阵")
        flat = []
        for row in W:
            if not isinstance(row, list) or len(row) != D:
                raise ValueError("W 每行必须有 D 个有限实数")
            for x in row:
                if not _finite(x):
                    raise ValueError("W 只允许有限实数")
                flat.append(float(x))
        if not _finite(tau) or tau <= 0:
            raise ValueError("tau 必须为正有限实数")

        with self.lock:
            self.L, self.V, self.D = L, V, D
            self.tau = float(tau)
            self.W = flat                                 # 扁平 [V*D]
            self.Wrows = [flat[v * D:(v + 1) * D] for v in range(V)]
            self.products: dict[str, tuple] = {}          # sku -> 商品 tuple
            self.code_index: dict[tuple, str] = {}        # code -> sku (仅在架)
            self.orders: dict[str, list] = {}             # order_id -> [[sku, qty]]
            # 可售前缀树: 经典“左孩子-右兄弟”扁平定长数组 (每节点 5 个 int32),
            # 避免嵌套 Python 对象的内存开销, 插入/删除均 O(分支数) 且无元素移位。
            #   trie_head[node]  首个孩子边; trie_next[edge] 下一条兄弟边
            #   trie_sib[edge]   边指向的子节点; trie_tok[edge] 边上 token
            #   trie_count[node] 该前缀下“在架且余量>0”的商品数; 节点 0 为根
            self.trie_count = array("i", [0])
            self.trie_head = array("i", [-1])
            self.trie_next = array("i")
            self.trie_sib = array("i")
            self.trie_tok = array("i")
            return self.snapshot()

    def snapshot(self):
        with self.lock:
            return {
                "L": self.L, "V": self.V, "D": self.D, "tau": self.tau,
                "W": [self.Wrows[v][:] for v in range(self.V)],
                "n_products": len(self.products),
                "n_orders": len(self.orders),
            }

    # ------------------------------------------------------------- prefix trie
    def _trie_add_node(self):
        idx = len(self.trie_count)
        self.trie_count.append(0)
        self.trie_head.append(-1)
        return idx

    def _trie_child(self, node, token):
        """node 下 token 对应子节点, 不存在返回 -1 (兄弟边按 token 升序)。"""
        e = self.trie_head[node]
        nxt, tok, sib = self.trie_next, self.trie_tok, self.trie_sib
        while e != -1 and tok[e] < token:
            e = nxt[e]
        if e != -1 and tok[e] == token:
            return sib[e]
        return -1

    def _trie_get_or_create(self, node, token):
        """取或建 node 下的 token 子节点, 维持兄弟边按 token 升序。"""
        nxt, tok, sib, head = (self.trie_next, self.trie_tok,
                               self.trie_sib, self.trie_head)
        e = head[node]
        prev = -1
        while e != -1 and tok[e] < token:
            prev, e = e, nxt[e]
        if e != -1 and tok[e] == token:
            return sib[e]
        child = self._trie_add_node()
        new_e = len(nxt)
        nxt.append(e)                 # 新边插到 prev 与 e 之间, 无元素移位
        sib.append(child)
        tok.append(token)
        if prev == -1:
            head[node] = new_e        # 成为首孩子
        else:
            nxt[prev] = new_e
        return child

    def _trie_apply(self, code, delta):
        """沿整条码对各深度前缀计数增量 delta (+1 变可售 / -1 失可售)。"""
        node = 0
        self.trie_count[node] += delta
        for x in code:
            if delta > 0:
                node = self._trie_get_or_create(node, x)
            else:
                nxt = self._trie_child(node, x)
                if nxt == -1:        # 防御性: 理论上 -1 路径必已存在
                    break
                node = nxt
            self.trie_count[node] += delta

    # ---------------------------------------------------------------- products
    @staticmethod
    def _view(p):
        return {
            "sku": p[P_SKU], "code": list(p[P_CODE]), "quota": p[P_QUOTA],
            "remaining": p[P_REMAIN], "active": p[P_ACTIVE],
            "locked": sum(q for _, q in p[P_ORDERS]),
            "orders": dict(p[P_ORDERS]),
        }

    def list_products(self):
        with self.lock:
            out = [self._view(p) for p in self.products.values()]
            out.sort(key=lambda r: r["sku"])
            return out

    def add_product(self, sku, code, quota):
        if not isinstance(sku, str) or not sku:
            raise ValueError("上架唯一号必须为非空字符串")
        if not isinstance(code, list) or len(code) != self.L:
            raise ValueError(f"码必须是长度 L={self.L} 的数组")
        tcode = []
        for x in code:
            if not isinstance(x, int) or isinstance(x, bool) or not (0 <= x < self.V):
                raise ValueError(f"码位必须是 0..{self.V - 1} 的整数")
            tcode.append(x)
        tcode = tuple(tcode)
        if not isinstance(quota, int) or isinstance(quota, bool) or quota <= 0:
            raise ValueError("配额必须为正整数")

        with self.lock:
            if sku in self.products:
                raise ValueError(f"唯一号 {sku} 已存在, 禁止重复上架/复活")
            if tcode in self.code_index:
                raise ValueError(f"码 {list(tcode)} 已被在架商品占用, 码不可重复")
            p = (sku, tcode, quota, quota, True, ())
            self.products[sku] = p
            self.code_index[tcode] = sku
            self._trie_apply(tcode, +1)            # 新品有余量, 前缀变可售
            return self._view(p)

    def delist(self, sku):
        """下架: 禁新选且不复活; 已锁订单保留, 剩余可售作废。"""
        with self.lock:
            p = self.products.get(sku)
            if p is None:
                raise ValueError(f"商品 {sku} 不存在")
            if not p[P_ACTIVE]:
                raise ValueError(f"商品 {sku} 已下架, 不可重复下架/复活")
            was_sellable = p[P_REMAIN] > 0
            self.products[sku] = (p[P_SKU], p[P_CODE], p[P_QUOTA], 0, False,
                                  p[P_ORDERS])
            del self.code_index[p[P_CODE]]
            if was_sellable:
                self._trie_apply(p[P_CODE], -1)    # 下架即失可售
            return self._view(self.products[sku])

    def adjust_quota(self, sku, quota):
        """在架商品配额调整为新的正整数 (已锁部分必须保留)。"""
        if not isinstance(quota, int) or isinstance(quota, bool) or quota <= 0:
            raise ValueError("配额必须为正整数")
        with self.lock:
            p = self.products.get(sku)
            if p is None:
                raise ValueError(f"商品 {sku} 不存在")
            if not p[P_ACTIVE]:
                raise ValueError(f"商品 {sku} 已下架, 不可调整")
            locked = sum(q for _, q in p[P_ORDERS])
            if quota < locked:
                raise ValueError(f"新配额 {quota} 小于已锁定 {locked}, 拒收")
            remain = p[P_REMAIN] + quota - p[P_QUOTA]
            self.products[sku] = (p[P_SKU], p[P_CODE], quota, remain, True,
                                  p[P_ORDERS])
            # 余量在 0 <-> 正 之间跨界时才改动前缀可售计数
            if p[P_REMAIN] <= 0 and remain > 0:
                self._trie_apply(p[P_CODE], +1)
            elif p[P_REMAIN] > 0 and remain <= 0:
                self._trie_apply(p[P_CODE], -1)
            return self._view(self.products[sku])

    def query(self, sku=None):
        with self.lock:
            if sku is None:
                return self.list_products()
            p = self.products.get(sku)
            if p is None:
                raise ValueError(f"商品 {sku} 不存在")
            return self._view(p)

    # ------------------------------------------------------------------ orders
    def list_orders(self):
        with self.lock:
            return [{"order_id": oid, "items": dict(it)}
                    for oid, it in sorted(self.orders.items())]

    def release(self, order_id):
        with self.lock:
            if order_id not in self.orders:
                raise ValueError(f"单号 {order_id} 不存在")
            items = self.orders.pop(order_id)
            for sku, qty in items:
                p = self.products[sku]
                new_orders = tuple((o, q) for o, q in p[P_ORDERS] if o != order_id)
                if p[P_ACTIVE]:
                    # 下架品不复活: 仅在架品返还余量并恢复可售前缀
                    remain = p[P_REMAIN] + qty
                    if p[P_REMAIN] <= 0 and remain > 0:
                        self._trie_apply(p[P_CODE], +1)
                else:
                    remain = p[P_REMAIN]
                self.products[sku] = (p[P_SKU], p[P_CODE], p[P_QUOTA], remain,
                                      p[P_ACTIVE], new_orders)
            return {"released": order_id, "items": dict(items)}

    # ------------------------------------------------------------ beam decoding
    def _normalize_batch(self, batch):
        """校验批: [{mask:0/1 长 D, order_id, q: 长 D 有限}], 略去全 0 掩。"""
        if not isinstance(batch, list) or not batch:
            raise ValueError("批必须为非空数组")
        seen = set()
        clean = []
        for item in batch:
            if not isinstance(item, dict):
                raise ValueError("批元素必须为对象")
            oid = item.get("order_id")
            if not isinstance(oid, str) or not oid:
                raise ValueError("单号必须为非空字符串")
            if oid in seen:
                raise ValueError(f"批内单号 {oid} 重复")
            seen.add(oid)
            mask = item.get("mask")
            q = item.get("q")
            if not isinstance(mask, list) or len(mask) != self.D:
                raise ValueError(f"mask 必须是长度 D={self.D} 的 0/1 数组")
            if not isinstance(q, list) or len(q) != self.D:
                raise ValueError(f"q 必须是长度 D={self.D} 的有限实数数组")
            m, qq = [], []
            for x in mask:
                if x not in (0, 1):
                    raise ValueError("mask 只允许 0/1")
                m.append(x)
            for x in q:
                if not _finite(x):
                    raise ValueError("q 只允许有限实数")
                qq.append(float(x))
            if sum(m) == 0:
                continue                                 # 略 0 掩
            clean.append({"order_id": oid, "mask": m, "q": qq})
        if not clean:
            raise ValueError("批内全部为 0 掩, 无可解码项")
        return clean

    def beam_search(self, batch, K, commit=False):
        if not isinstance(K, int) or isinstance(K, bool) or K <= 0:
            raise ValueError("K 必须为正整数")
        clean = self._normalize_batch(batch)

        with self.lock:
            if commit:
                # 前置全量校验: 任一冲突非法 -> 整批拒收, 保原态
                for item in clean:
                    if item["order_id"] in self.orders:
                        raise ValueError(
                            f"单号 {item['order_id']} 已存在, 拒收冲突单")
                snapshot = self._snapshot_state()
                results = []
                try:
                    # 按批内顺序逐条解码; 前单预占即时生效,
                    # 售罄/下架前缀对后续单实时不可见
                    for item in clean:
                        beams = self._decode(item["mask"], item["q"], K)
                        if not beams:
                            results.append({"order_id": item["order_id"],
                                            "beams": [], "committed": None})
                            continue
                        top = beams[0]                     # 锁首选 1 额
                        sku = self.code_index.get(tuple(top["code"]))
                        p = self.products[sku]
                        if not p[P_ACTIVE] or p[P_REMAIN] <= 0:
                            results.append({"order_id": item["order_id"],
                                            "beams": [], "committed": None})
                            continue
                        oid = item["order_id"]
                        new_remain = p[P_REMAIN] - 1
                        self.products[sku] = (
                            p[P_SKU], p[P_CODE], p[P_QUOTA],
                            new_remain, p[P_ACTIVE],
                            p[P_ORDERS] + ((oid, 1),))
                        self.orders[oid] = [[p[P_SKU], 1]]
                        if new_remain == 0:
                            self._trie_apply(p[P_CODE], -1)   # 售罄移出可售
                        results.append({
                            "order_id": oid, "beams": [top],
                            "committed": {"sku": p[P_SKU], "qty": 1,
                                          "code": list(p[P_CODE]),
                                          "logprob": top["logprob"]}})
                except Exception:
                    self._restore_state(snapshot)         # 意外回滚保原态
                    raise
                return {"mode": "commit", "results": results}

            # 试算模式: 只读, 不改任何状态
            results = []
            for item in clean:
                beams = self._decode(item["mask"], item["q"], K)
                results.append({"order_id": item["order_id"], "beams": beams,
                                "committed": None})
            return {"mode": "trial", "results": results}

    def _snapshot_state(self):
        import copy
        return copy.deepcopy((self.products, self.code_index, self.orders,
                              self.trie_count, self.trie_head,
                              self.trie_next, self.trie_sib, self.trie_tok))

    def scale_check(self, batch, K, c):
        """
        在独立临时引擎上验证缩放不变性, 完全不触碰本引擎的线上状态。
        变换: q'=cq, W'=cW, τ'=c²τ; 对数概率应逐位一致 (差≤1e-9)。
        返回 {c, max_diff, pass, baseline, scaled}。
        """
        if not _finite(c) or not (SCALE_MIN <= abs(c) <= SCALE_MAX):
            raise ValueError(f"c 必须在 {SCALE_MIN:g}..{SCALE_MAX:g} 内且有限")
        clean = self._normalize_batch(batch)
        if not isinstance(K, int) or isinstance(K, bool) or K <= 0:
            raise ValueError("K 必须为正整数")

        # 复制当前在架商品到两个临时引擎 (只读本引擎, 不修改)
        with self.lock:
            L, V, D, tau = self.L, self.V, self.D, self.tau
            W = [r[:] for r in self.Wrows]
            catalog = [(p[P_SKU], list(p[P_CODE]), p[P_QUOTA])
                       for p in self.products.values() if p[P_ACTIVE]]

        base_eng = Engine()
        base_eng.reset(L, V, D, W, tau)
        scaled_eng = Engine()
        scaled_eng.reset(L, V, D, [[x * c for x in row] for row in W], tau * c * c)
        for sku, code, quota in catalog:
            base_eng.add_product(sku, code, quota)
            scaled_eng.add_product(sku, code, quota)

        scaled_batch = [{"order_id": it["order_id"], "mask": it["mask"],
                         "q": [x * c for x in it["q"]]} for it in clean]
        rb = {r["order_id"]: r for r in base_eng.beam_search(clean, K)["results"]}
        rs = {r["order_id"]: r for r in scaled_eng.beam_search(scaled_batch, K)["results"]}

        max_diff = 0.0
        detail = []
        for oid, r0 in rb.items():
            r1 = rs[oid]
            local = 0.0
            for x, y in zip(r0["beams"], r1["beams"]):
                local = max(local, abs(x["logprob"] - y["logprob"]))
            max_diff = max(max_diff, local)
            detail.append({"order_id": oid, "max_diff": local,
                           "same_codes": [x["code"] for x in r0["beams"]]
                           == [y["code"] for y in r1["beams"]]})
        return {"c": c, "max_diff": max_diff, "pass": max_diff <= 1e-9,
                "tol": 1e-9, "detail": detail}

    def _restore_state(self, snap):
        import copy
        (self.products, self.code_index, self.orders,
         self.trie_count, self.trie_head,
         self.trie_next, self.trie_sib, self.trie_tok) = copy.deepcopy(snap)

    def _decode(self, mask, q, K):
        """单条束搜索。返回 [{code, sku, logprob}] 前 K 条, 同分小码先。"""
        L, V, D, Wf, tau = self.L, self.V, self.D, self.W, self.tau

        # 掩码后的查询向量
        qm = [q[d] if mask[d] else 0.0 for d in range(D)]

        # 数值稳定化 (数学上逐位严格等价, 防止 c∈[1e-150,1e150] 时溢/下溢):
        #   令 a = max|W| (>0), Ŵ=W/a, 隐状态同尺度 ĥ=h/a (初值 ĥ0=qm/a)。
        #   真实 logits = hW/τ; 而 ĥŴ = (h/a)(W/a) = hW/a²,
        #   故 logits = ĥŴ · (a²/τ)。系数一次算出;
        #   递推 ĥ <- 0.5ĥ + Ŵ[x] = (0.5h+W[x])/a 闭合。
        #   参与运算的量均在 O(1) 邻域, softmax 再做 max 平移保证稳定。
        a = max((abs(x) for x in Wf), default=0.0)
        if a <= 0.0:
            Wn = [0.0] * len(Wf)
            gain = 0.0
            h0 = [0.0] * D
        else:
            inv_a = 1.0 / a
            Wn = [x * inv_a for x in Wf]
            gain = (a * a) / tau
            h0 = [x * inv_a for x in qm]
        # beam: (trie_node_id, score, hidden[D], code_tuple)
        beams = [(0, 0.0, h0, ())]
        for _depth in range(L):
            cands = []
            for node, score, h, code in beams:
                # 全表 V 词 logits 与 log-softmax (softmax 始终全表归一)
                logits = [0.0] * V
                for v in range(V):
                    base = v * D
                    acc = 0.0
                    for d in range(D):
                        acc += h[d] * Wn[base + d]
                    logits[v] = acc * gain
                m = max(logits)
                lse = m + log(sum(exp(z - m) for z in logits))
                logp = [z - lse for z in logits]

                for x in range(V):
                    # 只留在架且前缀下仍有可售余量 > 0 的前缀
                    child = self._trie_child(node, x)
                    if child == -1 or self.trie_count[child] <= 0:
                        continue
                    base = x * D
                    nh = [0.5 * h[d] + Wn[base + d] for d in range(D)]
                    cands.append((child, score + logp[x], nh, code + (x,)))
            if not cands:
                return []
            # 同分小码先: 分数降序, 码序升序 (码 tuple 字典序)
            cands.sort(key=lambda c: (-c[1], c[3]))
            if len(cands) > K:
                del cands[K:]
            beams = cands

        return [{"code": list(code),
                 "sku": self.code_index.get(code),
                 "logprob": score} for _node, score, _h, code in beams]


ENGINE = Engine()
