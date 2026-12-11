# 混批语义码束搜索 · 预占配额解码台

逐位对齐全表概率的束搜索（beam search）解码服务，实时避开售罄 / 下架前缀，
并按单号预占配额、建单 / 释单。纯 Python 标准库实现，**零第三方运行时依赖**，
可通过 Docker Compose 一键启动。

## 1. 语义与规格映射

| 规格要素 | 实现 |
| --- | --- |
| `L ∈ [1,8]`、正 `τ`、有限 `W[V][D]` 可重置 | `POST /api/config`，越界 / 非有限 / `τ≤0` 一律拒收 |
| 上架唯一号、不重 `L` 位码（`0..V-1`）、正整数配额，或下架 | `POST /api/products`、`/api/delist`；重号、重码、越界、配额非正均拒收 |
| 查余量与单 | `GET /api/products`、`GET /api/orders`、`POST /api/query` |
| 批含 0/1 掩码、单号与 q，略去 0 掩 | 全 0 掩码行自动剔除；整批全 0 掩拒收 |
| 自 `h=q` 逐位加全表 `hWᵀ/τ` 指数归一对数概率 | 每步对**全表 V 个词**做 log-softmax，剪枝不重归一（对齐全表概率）|
| 以 `0.5h + W[x]` 更新 h | 见 `engine.Engine._decode` |
| 留余量 `>0` 的在架前缀，取前 K 条（同分小码先）| 排序键 `(-logprob, 前缀整数键)`；前缀键同深度内与码字典序同序 |
| 按正整数 K 试算 / 按单号序锁首选 1 额建单 / 释单 | `/api/trial`（只读）、`/api/commit`、`/api/release` |
| 无可用留空 | beam 为空时返回 `beams: []`，提交时不建单、不占单号 |
| 下架禁新选且不复活 | 下架即移出可售索引，重复下架 / 重新上架同号均拒收 |
| 冲突非法拒收、保原态 | 提交前全量校验；执行期异常用深拷贝快照回滚 |

### 数值不变性

`q、W 同乘 c，τ 乘 c²`（`c ∈ [1e-150, 1e150]`）时，由递推的线性性
`h' = c·h`，故 `h'W'ᵀ/τ' = c²hWᵀ/(c²τ) = hWᵀ/τ`，对数概率逐位不变。
解码内部把 `W` 归一到单位尺度（`Ŵ=W/a`、`ĥ=h/a`，logits 系数 `a²/τ`），
所有中间量处于 O(1) 邻域，softmax 再做 max 平移，杜绝上 / 下溢。
拆批 / 合批 / 换序、改 0 掩（等价于对应 q 清零）同样不变，误差 ≤ 1e-9。

### 性能与内存

- 解码复杂度只与 `L、V、D、K` 有关，与商品总数无关：可售前缀用
  **扁平数组前缀树（左孩子-右兄弟，定长 int32 数组）** 维护，
  建单 / 释单 / 配额跨界仅做 `O(L·分支数)` 的增量计数增减，不全量重建；
  解码沿 trie 下钻判活，不随商品数变慢。
- 32 维 / 512 词 / 2 万商品（L=6）实测峰值 RSS 约 45 MiB（≤ 64 MiB）。

## 2. 目录结构

```
app/
  engine.py        # 核心引擎: 校验、商品/订单、前缀索引、束搜索
  server.py        # 标准库 http.server 线程化 HTTP 服务
  static/          # 原生 HTML/CSS/JS 解码台 (无构建步骤)
tests/
  test_engine.py   # 引擎级规格验收 (含性能/内存独立子进程)
  test_http.py     # 真实 HTTP 端到端验收 (题面操作流)
Dockerfile
docker-compose.yml
```

## 3. 启动

### Docker Compose（推荐）

```bash
docker compose up --build
# 打开 http://localhost:8000
```

容器以只读根文件系统、`no-new-privileges` 运行，并带健康检查。

### 本地直接运行

```bash
python3 -I app/server.py        # 默认 0.0.0.0:8000, 可用 PORT 覆盖
```

## 4. HTTP 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/health` | 健康检查 |
| GET/POST | `/api/config` | 读取 / 重置 `{L,V,D,W,tau}` |
| GET/POST | `/api/products` | 列出 / 上架 `{sku,code,quota}` |
| POST | `/api/delist` | 下架 `{sku}`（不复活）|
| POST | `/api/quota` | 调整在架配额 `{sku,quota}` |
| POST | `/api/query` | 查单商品 `{sku}` |
| GET | `/api/orders` | 列出订单 |
| POST | `/api/trial` | 试算 `{batch,K}`，只读返回前 K 条 |
| POST | `/api/commit` | 按批内单号序锁首选 1 额建单 |
| POST | `/api/release` | 释单 `{order_id}`（在架品余量返还，下架品不复活）|

`batch` 元素：`{"order_id": "...", "mask": [0/1,...D], "q": [数,...D]}`。

## 5. 验收测试

```bash
python3 -I tests/test_engine.py     # 引擎规格 + 不变性 + 性能/内存
python3 -I tests/test_http.py       # 需先启动服务 (TEST_PORT 可改端口)
```

### 题面算例（L=2, τ=1, W=[[2],[1],[-3]]）

上架 `a([0,2],1)`、`b([1,0],2)`，K=1 预占两单得：

- 单 1 → `a`，对数概率 **-12.897**
- 单 2 → `b`，对数概率 **-1.520**

下架 `a`、释单 1 后再算，`b` 的对数概率保持 -1.520（差 ≤ 1e-3），
且结果中不再出现 `a`。
