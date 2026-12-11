#!/usr/bin/env python3 -I
"""端到端 HTTP 验收: 复刻题面操作流, 经真实 HTTP 接口验证。"""
import json
import os
import urllib.request
import urllib.error

BASE = "http://127.0.0.1:" + os.environ.get("TEST_PORT", "8000")


def call(path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data=data,
                                 headers={"Content-Type": "application/json"},
                                 method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req) as r:
            raw = r.read()
            ctype = r.headers.get("Content-Type", "")
            parsed = json.loads(raw) if "application/json" in ctype else raw
            return r.status, parsed
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


ok = True


def expect(name, cond, detail=""):
    global ok
    ok = ok and cond
    print(("PASS" if cond else "FAIL"), name, "" if cond else f"-- {detail}")


# 健康检查与静态资源
s, _ = call("/api/health")
expect("health 200", s == 200)
for path in ("/", "/app.js", "/styles.css"):
    s, _ = call(path)
    expect(f"静态 {path} 200", s == 200)

# 题面配置
s, cfg = call("/api/config", {"L": 2, "V": 3, "D": 1, "tau": 1,
                              "W": [[2], [1], [-3]]})
expect("配置重置", s == 200 and cfg["L"] == 2, str(cfg))

# 上架 a([0,2],1) b([1,0],2)
expect("上架 a", call("/api/products", {"sku": "a", "code": [0, 2], "quota": 1})[0] == 200)
expect("上架 b", call("/api/products", {"sku": "b", "code": [1, 0], "quota": 2})[0] == 200)
s, err = call("/api/products", {"sku": "a2", "code": [0, 2], "quota": 1})
expect("重码拒收", s == 400, str(err))
s, err = call("/api/products", {"sku": "a", "code": [1, 1], "quota": 1})
expect("重号拒收", s == 400, str(err))

batch = [
    {"order_id": "1", "mask": [1], "q": [1]},
    {"order_id": "2", "mask": [1], "q": [1]},
]
# K=1 预占: 提交建单
s, r = call("/api/commit", {"batch": batch, "K": 1})
r1, r2 = r["results"]
expect("单1 建 a", r1["committed"]["sku"] == "a", str(r1))
expect("单1 分 -12.897", abs(r1["committed"]["logprob"] + 12.897068607490118) < 1e-9)
expect("单2 建 b", r2["committed"]["sku"] == "b", str(r2))
expect("单2 分 -1.520", abs(r2["committed"]["logprob"] + 1.520040792688389) < 1e-3)

# 查余量与单
_, prods = call("/api/products")
pa = next(p for p in prods["products"] if p["sku"] == "a")
pb = next(p for p in prods["products"] if p["sku"] == "b")
expect("a 余量0", pa["remaining"] == 0 and pa["locked"] == 1)
expect("b 余量1", pb["remaining"] == 1 and pb["locked"] == 1)

# 试算只读: 不改变余量
s, trial = call("/api/trial", {"batch": [{"order_id": "9", "mask": [1], "q": [1]}], "K": 1})
expect("试算不建单", trial["results"][0]["committed"] is None)
_, prods2 = call("/api/products")
pb2 = next(p for p in prods2["products"] if p["sku"] == "b")
expect("试算不改余量", pb2["remaining"] == 1)

# 冲突单号拒收保原态
s, err = call("/api/commit", {"batch": [{"order_id": "1", "mask": [1], "q": [1]}], "K": 1})
expect("冲突单号 400", s == 400 and "已存在" in err["error"], str(err))

# 下 a, 释 1, 再算 b
expect("下架 a", call("/api/delist", {"sku": "a"})[0] == 200)
expect("释单 1", call("/api/release", {"order_id": "1"})[0] == 200)
s, err = call("/api/delist", {"sku": "a"})
expect("下架不复活/重复下架拒收", s == 400)
s, r = call("/api/trial", {"batch": [{"order_id": "3", "mask": [1], "q": [1]}], "K": 2})
beams = r["results"][0]["beams"]
expect("释单后 b 分不变 ≤1e-3", abs(beams[0]["logprob"] + 1.520040792688389) < 1e-3
       and beams[0]["sku"] == "b", str(beams))
expect("下架 a 不出现在结果", all(x["sku"] != "a" for x in beams))

# 全售罄 -> 留空
call("/api/delist", {"sku": "b"})
s, r = call("/api/trial", {"batch": [{"order_id": "4", "mask": [1], "q": [1]}], "K": 1})
expect("无可用留空", r["results"][0]["beams"] == [])
s, r = call("/api/commit", {"batch": [{"order_id": "4", "mask": [1], "q": [1]}], "K": 1})
expect("无可用提交留空", r["results"][0]["committed"] is None)

# 非法参数
s, err = call("/api/config", {"L": 9, "V": 3, "D": 1, "tau": 1, "W": [[1], [1], [1]]})
expect("L=9 拒收 400", s == 400)
s, err = call("/api/config", {"L": 2, "V": 3, "D": 1, "tau": -1, "W": [[1], [1], [1]]})
expect("τ 非正拒收", s == 400)
s, err = call("/api/config", {"L": 2, "V": 3, "D": 1, "tau": 1, "W": [[1], [1]]})
expect("W 行数不符拒收", s == 400)

print("\n" + ("端到端全部通过 ✓" if ok else "存在失败 ✗"))
raise SystemExit(0 if ok else 1)
