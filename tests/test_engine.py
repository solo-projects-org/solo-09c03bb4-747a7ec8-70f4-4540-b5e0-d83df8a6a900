#!/usr/bin/env python3 -I
"""
规格验收测试: 直接驱动 engine.Engine, 覆盖题面全部条款。
运行: python3 -I tests/test_engine.py
"""
import os
import random
import resource
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))

from engine import Engine  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    tag = "PASS" if cond else "FAIL"
    print(f"[{tag}] {name}" + (f"  -- {detail}" if detail and not cond else ""))
    if not cond:
        FAILS.append(name)


def approx(a, b, tol=1e-9):
    return abs(a - b) <= tol


# ------------------------------------------------ 1. 题面算例
def test_worked_example():
    e = Engine()
    e.reset(L=2, V=3, D=1, W=[[2.0], [1.0], [-3.0]], tau=1.0)
    e.add_product("a", [0, 2], 1)
    e.add_product("b", [1, 0], 2)
    batch = [
        {"order_id": "1", "mask": [1], "q": [1.0]},
        {"order_id": "2", "mask": [1], "q": [1.0]},
    ]
    r = e.beam_search(batch, K=1, commit=True)
    r1, r2 = r["results"]
    check("算例 单1 锁首选 a×1", r1["committed"] == {"sku": "a", "qty": 1,
          "code": [0, 2], "logprob": r1["committed"]["logprob"]})
    check("算例 单1 logprob=-12.897", approx(r1["committed"]["logprob"], -12.897068607490118))
    check("算例 单2 锁首选 b×1", r2["committed"]["sku"] == "b" and r2["committed"]["qty"] == 1)
    check("算例 单2 logprob=-1.520", approx(r2["committed"]["logprob"], -1.520040792688389, 1e-3))

    # 余量与单
    pa, pb = e.query("a"), e.query("b")
    check("算例 a 余量0/锁1", pa["remaining"] == 0 and pa["locked"] == 1)
    check("算例 b 余量1/锁1", pb["remaining"] == 1 and pb["locked"] == 1)

    # 下 a 释 1 再算 b
    e.delist("a")
    e.release("1")
    pa = e.query("a")
    check("下架不复活: a 仍 inactive 且余量0", (not pa["active"]) and pa["remaining"] == 0)
    r = e.beam_search([{"order_id": "3", "mask": [1], "q": [1.0]}], K=1)
    b3 = r["results"][0]["beams"][0]
    check("释单后 b 首选分不变(≤1e-3)", approx(b3["logprob"], -1.520040792688389, 1e-3)
          and b3["sku"] == "b")
    check("下架前缀已剪枝: 结果不含 a", all(x["sku"] != "a" for x in r["results"][0]["beams"]))


# ------------------------------------------------ 2. 售罄剪枝 + 全表归一
def test_soldout_prune():
    e = Engine()
    e.reset(L=2, V=2, D=1, W=[[1.0], [-1.0]], tau=1.0)
    e.add_product("x", [0, 0], 1)
    e.add_product("y", [1, 1], 1)
    # 锁掉 x 的唯一额度
    e.beam_search([{"order_id": "o1", "mask": [1], "q": [1.0]}], K=1, commit=True)
    r = e.beam_search([{"order_id": "o2", "mask": [1], "q": [1.0]}], K=2)
    skus = [b["sku"] for b in r["results"][0]["beams"]]
    check("售罄前缀被避开, 只剩 y", skus == ["y"])

    # 无可用留空: 全下架
    e.delist("y")
    r = e.beam_search([{"order_id": "o3", "mask": [1], "q": [1.0]}], K=2)
    check("无可用留空", r["results"][0]["beams"] == [])

    # 提交时无可用 -> 不建单, 且后续同号可再用
    r = e.beam_search([{"order_id": "o4", "mask": [1], "q": [1.0]}], K=1, commit=True)
    check("无可用提交留空不建单", r["results"][0]["committed"] is None)
    check("留空不占用单号", "o4" not in e.orders)


# ------------------------------------------------ 3. K 试算 / 同分小码先
def test_topk_tiebreak():
    e = Engine()
    e.reset(L=1, V=3, D=1, W=[[0.0], [0.0], [0.0]], tau=1.0)
    for v in range(3):
        e.add_product(f"s{v}", [v], 5)
    r = e.beam_search([{"order_id": "o", "mask": [1], "q": [1.0]}], K=2)
    beams = r["results"][0]["beams"]
    check("K 截断为 2 条", len(beams) == 2)
    check("同分时小码先", beams[0]["code"] == [0] and beams[1]["code"] == [1])
    check("同分时对数概率相等", approx(beams[0]["logprob"], beams[1]["logprob"]))
    # log(1/3)
    import math
    check("全表三分类均匀 logp=ln(1/3)", approx(beams[0]["logprob"], math.log(1 / 3)))


# ------------------------------------------------ 4. 冲突非法拒收保原态
def test_conflict_atomic():
    e = Engine()
    e.reset(L=1, V=2, D=1, W=[[1.0], [0.0]], tau=1.0)
    e.add_product("p0", [0], 3)
    e.add_product("p1", [1], 3)
    # 先建一单 z, 再用同号提交触发整批拒收
    e.beam_search([{"order_id": "z", "mask": [1], "q": [1.0]}], 1, commit=True)
    before = {p["sku"]: p["remaining"] for p in e.list_products()}
    try:
        e.beam_search([
            {"order_id": "z", "mask": [1], "q": [1.0]},
            {"order_id": "w", "mask": [1], "q": [1.0]},
        ], 1, commit=True)
        check("重复单号必须拒收", False)
    except ValueError:
        check("重复单号必须拒收", True)
    check("拒收后保原态: w 未建单", "w" not in e.orders)
    after = {p["sku"]: p["remaining"] for p in e.list_products()}
    check("拒收后余量原态", before == after)

    # 非法输入
    check("L=0 拒收", _raises(lambda: e.reset(0, 2, 1, [[0.0], [0.0]], 1.0)))
    check("L=9 拒收", _raises(lambda: e.reset(9, 2, 1, [[0.0], [0.0]], 1.0)))
    check("tau<=0 拒收", _raises(lambda: e.reset(2, 2, 1, [[0.0], [0.0]], -1.0)))
    check("W 非有限 拒收", _raises(lambda: e.reset(2, 2, 1, [[0.0], [float("inf")]], 1.0)))
    def dup_code():
        e.add_product("dup", [0], 1)
        e.add_product("dup2", [0], 1)
    check("重码上架 拒收", _raises(dup_code))
    check("重号上架 拒收", _raises(lambda: e.add_product("p0", [1], 1)))
    check("码位越界 拒收", _raises(lambda: e.add_product("bad", [0, 9], 1)))
    check("配额非正 拒收", _raises(lambda: e.add_product("bad2", [1], 0)))
    check("释不存在单 拒收", _raises(lambda: e.release("nope")))
    check("K 非正 拒收", _raises(lambda: e.beam_search(
        [{"order_id": "k", "mask": [1], "q": [1.0]}], 0)))


def _raises(fn):
    try:
        fn()
        return False
    except (ValueError, KeyError, TypeError):
        return True


# ------------------------------------------------ 5. 0 掩码略去
def test_mask():
    e = Engine()
    e.reset(L=1, V=2, D=2, W=[[1.0, 0.0], [0.0, 1.0]], tau=1.0)
    e.add_product("p0", [0], 2)
    e.add_product("p1", [1], 2)
    r = e.beam_search([
        {"order_id": "zero", "mask": [0, 0], "q": [5.0, 5.0]},
        {"order_id": "one", "mask": [1, 0], "q": [9.0, 0.0]},
    ], K=1)
    ids = [x["order_id"] for x in r["results"]]
    check("全 0 掩码行略去", ids == ["one"])
    # mask[1]=0 时第二维不参与: h=(9,0), logits=(9,0) -> 首选码 0
    check("掩码后按有效维解码", r["results"][0]["beams"][0]["code"] == [0])
    try:
        e.beam_search([{"order_id": "z", "mask": [0, 0], "q": [1.0, 1.0]}], 1)
        check("整批全 0 掩 拒收", False)
    except ValueError:
        check("整批全 0 掩 拒收", True)


# ------------------------------------------------ 6. 不变性: 拆合换序 + 缩放
def test_invariance():
    rng = random.Random(42)
    L, V, D = 4, 6, 5
    e = Engine()
    W = [[rng.uniform(-3, 3) for _ in range(D)] for _ in range(V)]
    e.reset(L, V, D, W, tau=1.7)
    codes = set()
    while len(codes) < 40:
        codes.add(tuple(rng.randrange(V) for _ in range(L)))
    for i, c in enumerate(codes):
        e.add_product(f"s{i}", list(c), rng.randint(1, 4))
    batch = [{"order_id": f"o{i}", "mask": [rng.randint(0, 1) or 1 for _ in range(D)],
              "q": [rng.uniform(-2, 2) for _ in range(D)]} for i in range(6)]
    K = 5
    base = e.beam_search(batch, K)["results"]

    # 换序
    rev = e.beam_search(list(reversed(batch)), K)["results"]
    d = _max_diff({r["order_id"]: r for r in base},
                  {r["order_id"]: r for r in rev})
    check("换序不变 (差≤1e-9)", d <= 1e-9, f"diff={d}")

    # 拆批 + 合批
    parts = [e.beam_search([it], K)["results"][0] for it in batch]
    d = max(abs(parts[i]["beams"][j]["logprob"] - base[i]["beams"][j]["logprob"])
            for i in range(len(batch)) for j in range(len(parts[i]["beams"])))
    check("拆/合批不变 (差≤1e-9)", d <= 1e-9, f"diff={d}")

    # 缩放 c: q,W 乘 c, tau 乘 c^2
    for c in (1e-150, 1e-7, 1.0, 1e7, 1e150):
        W2 = [[x * c for x in row] for row in W]
        e2 = Engine()
        e2.reset(L, V, D, W2, tau=1.7 * c * c)
        for i, code in enumerate(codes):
            e2.add_product(f"s{i}", list(code), 99)
        b2 = [{"order_id": it["order_id"], "mask": it["mask"],
               "q": [x * c for x in it["q"]]} for it in batch]
        scaled = e2.beam_search(b2, K)["results"]
        d = _max_diff({r["order_id"]: r for r in base},
                      {r["order_id"]: r for r in scaled})
        check(f"缩放 c={c:g} 不变 (差≤1e-9)", d <= 1e-9, f"diff={d}")

    # 0 掩语义等价: mask 置 0 的维度, 与把该维 q 直接清零完全等价
    b_mask0, b_q0 = [], []
    for it in batch:
        m = it["mask"][:]
        m[0] = 0                                        # 掩掉第 0 维
        b_mask0.append({"order_id": it["order_id"], "mask": m, "q": it["q"][:]})
        q = it["q"][:]
        q[0] = 0.0                                      # 等价做法: q 清零
        b_q0.append({"order_id": it["order_id"], "mask": it["mask"][:], "q": q})
    rm = {r["order_id"]: r for r in e.beam_search(b_mask0, K)["results"]}
    rq = {r["order_id"]: r for r in e.beam_search(b_q0, K)["results"]}
    d = _max_diff(rm, rq)
    check("mask=0 与该维 q=0 语义等价 (差≤1e-9)", d <= 1e-9, f"diff={d}")


def _max_diff(a, b):
    m = 0.0
    for oid, ra in a.items():
        rb = b[oid]
        for x, y in zip(ra["beams"], rb["beams"]):
            m = max(m, abs(x["logprob"] - y["logprob"]))
    return m


# ------------------------------------------------ 7. 性能: 32 维 512 词 2 万条 L=6
def _perf_worker():
    """独立进程: 仅承载 2 万商品工作集, 打印峰值 RSS(MiB) 与解码耗时。"""
    import json
    rng = random.Random(7)
    L, V, D = 6, 512, 32
    e = Engine()
    W = [[rng.uniform(-1, 1) for _ in range(D)] for _ in range(V)]
    e.reset(L, V, D, W, tau=1.0)
    codes = set()
    while len(codes) < 20000:
        codes.add(tuple(rng.randrange(V) for _ in range(L)))
    for i, c in enumerate(codes):
        e.add_product(f"sku{i}", list(c), rng.randint(1, 3))
    batch = [{"order_id": f"o{i}", "mask": [1] * D,
              "q": [rng.uniform(-1, 1) for _ in range(D)]} for i in range(20)]
    e.beam_search(batch[:1], 10)                       # 预热
    t1 = time.perf_counter()
    r1 = e.beam_search(batch, 10)
    t_20 = time.perf_counter() - t1

    # 再加 2 万 (总数翻倍), 解码耗时不应随总数变慢
    extra = []
    seen = set(codes)
    while len(extra) < 20000:
        c = tuple(rng.randrange(V) for _ in range(L))
        if c not in seen:
            seen.add(c)
            extra.append(c)
    for i, c in enumerate(extra):
        e.add_product(f"x{i}", list(c), rng.randint(1, 3))
    t2 = time.perf_counter()
    r2 = e.beam_search(batch, 10)
    t_40k = time.perf_counter() - t2

    # 总数翻倍后: 共同前缀的对数概率必须精确一致;
    # 新商品可合法挤进前 K (候选集变大), 不视为回归
    same = True
    for i in range(len(batch)):
        b1 = {tuple(x["code"]): x["logprob"] for x in r1["results"][i]["beams"]}
        b2 = {tuple(x["code"]): x["logprob"] for x in r2["results"][i]["beams"]}
        for code in set(b1) & set(b2):
            if not approx(b1[code], b2[code], 1e-9):
                same = False
        # 新进入前 K 的码必须真实存在且在架
        for code in set(b2) - set(b1):
            if code not in e.code_index:
                same = False
    mem_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    print(json.dumps({"t20_ms": t_20 * 1000, "t40k_ms": t_40k * 1000,
                      "ratio": t_40k / max(t_20, 1e-9),
                      "mem_mib": mem_mib, "same": same}))


def test_perf_memory():
    import json
    import subprocess
    code = ("import sys; sys.path.insert(0, %r); "
            "import test_engine as t; t._perf_worker()" % os.path.dirname(__file__))
    proc = subprocess.run([sys.executable, "-I", "-c", code],
                          capture_output=True, text=True, cwd=os.path.dirname(__file__))
    if proc.returncode != 0:
        check("性能子进程启动", False, proc.stderr)
        return
    m = json.loads(proc.stdout.strip().splitlines()[-1])
    print(f"    20条解码(2万品)={m['t20_ms']:.1f}ms  (4万品)={m['t40k_ms']:.1f}ms  "
          f"耗时比={m['ratio']:.2f}  峰值RSS={m['mem_mib']:.1f}MiB")
    check("解码不随商品总数变慢 (耗时比<2)", m["ratio"] < 2.0, f"ratio={m['ratio']:.2f}")
    check("总数翻倍: 共同前缀对数概率精确一致, 新进入项均为在架真码", m["same"])
    check("内存 ≤ 64MiB", m["mem_mib"] <= 64.0, f"{m['mem_mib']:.1f}MiB")


# ------------------------------------------------ 8. 释单返还 + 配额调整
def test_release_quota():
    e = Engine()
    e.reset(L=1, V=2, D=1, W=[[1.0], [0.0]], tau=1.0)
    e.add_product("p0", [0], 2)
    e.add_product("p1", [1], 5)
    e.beam_search([{"order_id": "a", "mask": [1], "q": [1.0]}], 1, commit=True)
    check("锁后余量=1", e.query("p0")["remaining"] == 1)
    e.release("a")
    check("释单余量返还=2", e.query("p0")["remaining"] == 2)
    e.adjust_quota("p1", 3)
    check("配额下调 5→3 余量同步", e.query("p1")["remaining"] == 3)
    e.beam_search([{"order_id": "b", "mask": [1], "q": [1.0]}], 1, commit=True)
    try:
        e.adjust_quota("p0", 0)
        check("配额必须正整数", False)
    except ValueError:
        check("配额必须正整数", True)


if __name__ == "__main__":
    for fn in [test_worked_example, test_soldout_prune, test_topk_tiebreak,
               test_conflict_atomic, test_mask, test_invariance,
               test_release_quota, test_perf_memory]:
        print(f"\n=== {fn.__name__} ===")
        fn()
    print("\n" + ("全部通过 ✓" if not FAILS else f"{len(FAILS)} 项失败: {FAILS}"))
    sys.exit(1 if FAILS else 0)
