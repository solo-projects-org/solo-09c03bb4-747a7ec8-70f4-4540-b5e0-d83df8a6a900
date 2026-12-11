"use strict";

const $ = (id) => document.getElementById(id);
let CFG = { L: 2, V: 3, D: 1, tau: 1, W: [] };

async function api(path, body) {
  const opt = body === undefined
    ? { method: "GET" }
    : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const r = await fetch(path, opt);
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || ("HTTP " + r.status));
  return data;
}

function setStatus(el, msg, isErr) {
  el.textContent = msg;
  el.className = "status" + (isErr ? " err" : "");
}

// ------------------------------------------------------------- W 矩阵解析
function parseMatrix(text, V, D) {
  const rows = text.split(/[;\n]/).map(s => s.trim()).filter(Boolean);
  if (rows.length !== V) throw new Error(`W 应有 ${V} 行, 实际 ${rows.length} 行`);
  return rows.map(row => {
    const nums = row.split(/[\s,]+/).filter(Boolean).map(Number);
    if (nums.length !== D || nums.some(x => !Number.isFinite(x)))
      throw new Error(`每行须为 ${D} 个有限实数: "${row}"`);
    return nums;
  });
}

// ------------------------------------------------------------- 配置
async function refreshConfig() {
  CFG = await api("/api/config");
  $("cfg-L").value = CFG.L; $("cfg-V").value = CFG.V;
  $("cfg-D").value = CFG.D; $("cfg-tau").value = CFG.tau;
  $("cfg-W").value = CFG.W.map(r => r.join(", ")).join("\n");
  await refreshAll();
}

$("btn-reset").onclick = async () => {
  try {
    const L = +$("cfg-L").value, V = +$("cfg-V").value, D = +$("cfg-D").value;
    const tau = +$("cfg-tau").value;
    const W = parseMatrix($("cfg-W").value, V, D);
    CFG = await api("/api/config", { L, V, D, tau, W });
    setStatus($("cfg-status"), "已重置: L=" + L + " V=" + V + " D=" + D + " τ=" + tau);
    await refreshAll();
  } catch (e) { setStatus($("cfg-status"), e.message, true); }
};

$("btn-demo").onclick = async () => {
  $("cfg-L").value = 2; $("cfg-V").value = 3; $("cfg-D").value = 1;
  $("cfg-tau").value = 1; $("cfg-W").value = "2\n1\n-3";
  await $("btn-reset").onclick();
  await api("/api/products", { sku: "a", code: [0, 2], quota: 1 });
  await api("/api/products", { sku: "b", code: [1, 0], quota: 2 });
  await refreshAll();
  addBatchRow("1", [1], [1]);
  addBatchRow("2", [1], [1]);
};

// ------------------------------------------------------------- 商品
async function refreshProducts() {
  const { products } = await api("/api/products");
  const tb = $("prod-table").querySelector("tbody");
  tb.innerHTML = "";
  for (const p of products) {
    const tr = document.createElement("tr");
    let state;
    if (!p.active) state = '<span class="tag-off">已下架(不复活)</span>';
    else if (p.remaining <= 0) state = '<span class="tag-empty">售罄</span>';
    else state = '<span class="tag-on">在架</span>';
    tr.innerHTML = `<td>${p.sku}</td><td>[${p.code.join(",")}]</td>
      <td>${p.quota}</td><td>${p.locked}</td><td>${p.remaining}</td><td>${state}</td>
      <td><button class="mini" data-del="${p.sku}" ${!p.active ? "disabled" : ""}>下架</button></td>`;
    tb.appendChild(tr);
  }
  tb.querySelectorAll("button[data-del]").forEach(b => b.onclick = async () => {
    try { await api("/api/delist", { sku: b.dataset.del }); await refreshAll(); }
    catch (e) { alert(e.message); }
  });
}

$("btn-add").onclick = async () => {
  try {
    const code = $("p-code").value.split(",").map(s => s.trim()).map(Number);
    await api("/api/products", {
      sku: $("p-sku").value.trim(),
      code, quota: +$("p-quota").value,
    });
    await refreshAll();
  } catch (e) { alert(e.message); }
};

$("btn-adjust").onclick = async () => {
  try {
    await api("/api/quota", { sku: $("adj-sku").value.trim(), quota: +$("adj-quota").value });
    await refreshAll();
  } catch (e) { alert(e.message); }
};

$("btn-refresh").onclick = refreshAll;

// ------------------------------------------------------------- 批次行
function addBatchRow(oid = "", mask = null, q = null) {
  const D = CFG.D || 1;
  mask = mask || Array(D).fill(1);
  q = q || Array(D).fill(1);
  const tr = document.createElement("tr");
  tr.innerHTML = `
    <td><input value="${oid}" placeholder="单号"></td>
    <td><input value="${mask.join(",")}" class="mask"></td>
    <td><input value="${q.join(",")}" class="q"></td>
    <td><button class="mini" data-rm>删</button></td>`;
  $("batch-table").querySelector("tbody").appendChild(tr);
  tr.querySelector("[data-rm]").onclick = () => tr.remove();
}

$("btn-row-add").onclick = () => addBatchRow();

function readBatch() {
  const D = CFG.D;
  const rows = [...$("batch-table").querySelector("tbody").children];
  if (!rows.length) throw new Error("批为空");
  const batch = rows.map(tr => {
    const ins = tr.querySelectorAll("input");
    const mask = ins[1].value.split(",").map(s => s.trim()).map(Number);
    const q = ins[2].value.split(",").map(s => s.trim()).map(Number);
    if (mask.length !== D || mask.some(x => x !== 0 && x !== 1))
      throw new Error("mask 须为 D 个 0/1");
    if (q.length !== D || q.some(x => !Number.isFinite(x)))
      throw new Error("q 须为 D 个有限实数");
    return { order_id: ins[0].value.trim(), mask, q };
  });
  return batch;
}

function fmtBeams(beams) {
  if (!beams.length) return "    (无可用 —— 留空)";
  return beams.map((b, i) =>
    `    #${i + 1} 码[${b.code.join(",")}] → ${b.sku ?? "-"}  logprob=${b.logprob.toFixed(6)}`
  ).join("\n");
}

async function runDecode(commit) {
  try {
    const batch = readBatch(), K = +$("beam-K").value;
    const res = await api(commit ? "/api/commit" : "/api/trial", { batch, K });
    $("decode-out").textContent =
      `模式: ${res.mode === "commit" ? "提交建单(锁首选1额)" : "试算(只读)"}\n` +
      res.results.map(r =>
        `单号 ${r.order_id}:\n` + fmtBeams(r.beams) +
        (r.committed ? `\n    ✓ 已建单: ${r.committed.sku} ×${r.committed.qty}` : "")).join("\n\n");
    await refreshProducts(); await refreshOrders();
  } catch (e) { $("decode-out").textContent = "拒收: " + e.message; }
}
$("btn-trial").onclick = () => runDecode(false);
$("btn-commit").onclick = () => runDecode(true);

// ------------------------------------------------------------- 订单
async function refreshOrders() {
  const { orders } = await api("/api/orders");
  const tb = $("order-table").querySelector("tbody");
  tb.innerHTML = "";
  for (const o of orders) {
    const detail = Object.entries(o.items).map(([s, q]) => `${s} ×${q}`).join(", ");
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${o.order_id}</td><td>${detail}</td>
      <td><button class="mini" data-rel="${o.order_id}">释单</button></td>`;
    tb.appendChild(tr);
  }
  tb.querySelectorAll("button[data-rel]").forEach(b => b.onclick = async () => {
    try { await api("/api/release", { order_id: b.dataset.rel }); await refreshAll(); }
    catch (e) { alert(e.message); }
  });
}
$("btn-release").onclick = async () => {
  try {
    await api("/api/release", { order_id: $("rel-oid").value.trim() });
    await refreshAll();
  } catch (e) { alert(e.message); }
};

// ------------------------------------------------------------- 缩放自检
$("btn-scale-check").onclick = async () => {
  try {
    const c = +$("scale-c").value;
    if (!(c >= 1e-150 && c <= 1e150)) throw new Error("c 须在 1e-150..1e150");
    const batch = readBatch();
    const K = Math.max(1, +$("beam-K").value);
    // 后端在独立临时引擎上校验, 不改动当前配置/商品/订单
    const r = await api("/api/scale-check", { batch, K, c });
    const lines = r.detail.map(d =>
      `单号 ${d.order_id}: 最大差=${d.max_diff.toExponential(3)} 码序${d.same_codes ? "一致" : "不一致"}`);
    $("check-out").textContent =
      `c=${r.c}: q·c, W·c, τ·c² (独立临时引擎, 线上状态不变)\n` +
      lines.join("\n") +
      `\n总体最大差 = ${r.max_diff.toExponential(3)}  ` +
      (r.pass ? "✓ ≤1e-9 不变性成立" : "✗ 超差");
  } catch (e) {
    $("check-out").textContent = "自检失败: " + e.message;
  }
};

async function refreshAll() {
  await refreshProducts();
  await refreshOrders();
}

// 初始化
(async function init() {
  addBatchRow();
  try { await refreshConfig(); } catch (e) { alert(e.message); }
})();
