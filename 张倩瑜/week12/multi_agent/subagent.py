"""
派生国家 Subagent（彼此完全隔离、互不影响）。

每个国家由主 Agent 通过 LangGraph `Send("country_subagent", SubagentState)` 动态派生：
  1. 上下文隔离：仅接收本国的 SubagentState，看不到主 Agent 的全局草稿，也看不到其他 11 个国家的数据；
  2. 故障隔离：单国检索或 DeepSeek API 异常被封装在自身 try/except 内，不会拖垮其他国家 Subagent；
  3. 结论回传：只向主 Agent 返回结构化的提炼结论与媒体出处，不把原始 RSS XML / 冗长网页塞爆主上下文；
  4. 默认所有 Subagent 均调用 DeepSeek API 对本国新闻进行四维（AI安全、AI国防应用、AI民生就业、AI建设）研判。
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor

from common import llm_client
from common.countries import COUNTRY_BY_NAME, DIMENSION_BY_KEY
from multi_agent.state import SubagentState
from tools import news_tools

SUBAGENT_SYSTEM_PROMPT = """你是负责【{country}（{en_name}）】AI 新闻调研的独立派生 Subagent。
你与其他国家的 Subagent 完全隔离、互不影响，只负责研判本国公开新闻，并将结构化结论回传给主 Agent。

严格遵守以下原则：
1. 只能基于下面提供的真实检索新闻条目进行提炼，禁止编造新闻事件、数字、日期或媒体名称；
2. 逐一覆盖以下重点维度：{focus_labels}；
3. 如果某个维度本次检索返回 0 条新闻或相关性很弱，必须在对应维度将 status 设为 "gap"，并明确写「本次检索未命中该维度最新公开报道」，同时写入 gaps 列表；
4. 每条 finding 必须简洁明了（中文撰写），并在末尾用「（来源：媒体名，YYYY-MM-DD）」标注出处；
5. 只输出合法 JSON，不要输出 Markdown 代码块以外的解释文字：
{{
  "summary": "2-3句概括{country}近期在AI领域的核心动态与政策/产业特征",
  "dimensions": {{
    "ai_safety": {{"headline": "一句话概括", "findings": ["结论1（来源：媒体，日期）"], "status": "ok"}},
    "ai_defense": {{"headline": "一句话概括", "findings": ["结论1（来源：媒体，日期）"], "status": "ok"}},
    "ai_employment": {{"headline": "一句话概括", "findings": ["结论1（来源：媒体，日期）"], "status": "ok"}},
    "ai_infrastructure": {{"headline": "一句话概括", "findings": ["结论1（来源：媒体，日期）"], "status": "ok"}}
  }},
  "key_signals": ["最值得用于跨国对比的1-3个关键信号（来源：媒体，日期）"],
  "gaps": ["如实说明未命中或信息较少的维度"]
}}"""


def _parse_json(text: str | None) -> dict | None:
    if not text:
        return None
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _search_dimensions_for_country(
    country: str,
    focus_keys: list[str],
    top_k: int,
) -> tuple[dict[str, list[dict]], list[str]]:
    """在本 Subagent 私有范围内并发检索各维度新闻。"""
    by_dim: dict[str, list[dict]] = {k: [] for k in focus_keys}
    search_errors: list[str] = []

    def _one(dim_key: str) -> tuple[str, dict]:
        return dim_key, news_tools.search_country_news(country, dim_key, top_k=top_k)

    with ThreadPoolExecutor(max_workers=min(4, max(1, len(focus_keys)))) as pool:
        for dim_key, res in pool.map(_one, focus_keys):
            if res["ok"]:
                by_dim[dim_key] = res.get("data", [])
            else:
                search_errors.append(res["content"])
                by_dim[dim_key] = []
    return by_dim, search_errors


def _format_news_for_prompt(by_dim: dict[str, list[dict]], focus_keys: list[str]) -> str:
    sections: list[str] = []
    for k in focus_keys:
        dim = DIMENSION_BY_KEY[k]
        items = by_dim.get(k, [])
        if not items:
            sections.append(f"### {dim.label} ({k})\n（本次检索 0 条命中）")
            continue
        lines = []
        for idx, it in enumerate(items, 1):
            snippet = f" | 摘要：{it['snippet']}" if it.get("snippet") else ""
            lines.append(
                f"{idx}. [{it['pub_date']} | {it['source']}] {it['title']}{snippet}"
            )
        sections.append(f"### {dim.label} ({k})\n" + "\n".join(lines))
    return "\n\n".join(sections)


def _heuristic_distill(
    country: str,
    focus_keys: list[str],
    by_dim: dict[str, list[dict]],
) -> dict:
    """离线测试或模型 JSON 解析兜底时的确定性提炼器，只使用真实检索结果。"""
    dimensions: dict[str, dict] = {}
    gaps: list[str] = []
    key_signals: list[str] = []

    for k in focus_keys:
        dim = DIMENSION_BY_KEY[k]
        items = by_dim.get(k, [])
        if not items:
            dimensions[k] = {
                "headline": "本次检索未命中该维度最新公开报道",
                "findings": [f"本次检索未命中{country}在{dim.label}维度的最新公开报道（来源：实时新闻检索）"],
                "status": "gap",
            }
            gaps.append(f"{dim.label}：未命中公开报道")
            continue
        findings = [
            f"{it['title']}（来源：{it['source']}，{it['pub_date']}）"
            for it in items[:2]
        ]
        dimensions[k] = {
            "headline": items[0]["title"][:70],
            "findings": findings,
            "status": "ok",
        }
        key_signals.append(f"[{dim.label}] {items[0]['title'][:65]}（来源：{items[0]['source']}，{items[0]['pub_date']}）")

    covered = [DIMENSION_BY_KEY[k].label for k in focus_keys if by_dim.get(k)]
    summary = (
        f"{country}本次在{'、'.join(covered)}等 {len(covered)}/{len(focus_keys)} 个核心维度检索到公开 AI 动态。"
        if covered
        else f"{country}本次在全部重点维度均未检索到公开 AI 新闻。"
    )
    return {
        "summary": summary,
        "dimensions": dimensions,
        "key_signals": key_signals[:3],
        "gaps": gaps,
    }


def _collect_citations(by_dim: dict[str, list[dict]], focus_keys: list[str]) -> list[dict]:
    """保留精简出处清单，供前端展示与主 Agent 核查（不塞冗长正文）。"""
    out: list[dict] = []
    seen: set[str] = set()
    for k in focus_keys:
        dim = DIMENSION_BY_KEY[k]
        for it in by_dim.get(k, [])[:3]:
            key = f"{it['source']}|{it['title']}"
            if key in seen:
                continue
            seen.add(key)
            out.append({
                "dimension": k,
                "dimension_label": dim.label,
                "title": it["title"],
                "source": it["source"],
                "pub_date": it["pub_date"],
                "link": it.get("link", ""),
            })
    return out


def country_subagent(state: SubagentState) -> dict:
    """
    单个国家的派生 Subagent 节点。
    完全在隔离的 SubagentState 中执行，只返回该国的一条结构化报告、Token 用量与日志。
    """
    t0 = time.perf_counter()
    country = state["country"]
    profile = COUNTRY_BY_NAME[country]
    focus_keys = state["focus_keys"]
    live = bool(state.get("live", True))
    top_k = int(state.get("top_k") or 4)
    focus_labels = "、".join(DIMENSION_BY_KEY[k].label for k in focus_keys)

    token_records: list[dict] = []
    try:
        # Step 1: 独立检索本国四维最新 AI 新闻
        by_dim, search_errors = _search_dimensions_for_country(country, focus_keys, top_k=top_k)
        news_count = sum(len(v) for v in by_dim.values())
        citations = _collect_citations(by_dim, focus_keys)

        # Step 2: 默认调用 DeepSeek API 独立提炼本国报告；离线模式走确定性规则
        if live and news_count > 0:
            news_text = _format_news_for_prompt(by_dim, focus_keys)
            sys_prompt = SUBAGENT_SYSTEM_PROMPT.format(
                country=profile.name,
                en_name=profile.en_name,
                focus_labels=focus_labels,
            )
            user_prompt = (
                f"用户总问题：{state['question']}\n"
                f"主 Agent 分派任务：{state['task_brief']}\n\n"
                f"以下为【{profile.name}】本次实时检索到的公开新闻（仅本国范围）：\n\n{news_text}"
            )
            msg, usage = llm_client.chat(
                [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,
                timeout=60.0,
            )
            token_records.append({
                "agent": f"subagent:{country}",
                "country": country,
                "model": usage["model"],
                "prompt": usage["prompt"],
                "completion": usage["completion"],
            })
            distilled = _parse_json(msg.content)
            if not distilled or not isinstance(distilled.get("dimensions"), dict):
                distilled = _heuristic_distill(country, focus_keys, by_dim)
                distilled["gaps"] = list(distilled.get("gaps", [])) + ["模型输出未严格遵循 JSON，已启用确定性兜底整理"]
        else:
            distilled = _heuristic_distill(country, focus_keys, by_dim)

        # 补齐任何缺失的维度键，保证主 Agent 拿到统一结构
        dims_clean: dict[str, dict] = {}
        for k in focus_keys:
            raw_dim = (distilled.get("dimensions") or {}).get(k)
            if isinstance(raw_dim, dict) and raw_dim.get("findings"):
                dims_clean[k] = {
                    "label": DIMENSION_BY_KEY[k].label,
                    "headline": str(raw_dim.get("headline") or "")[:120],
                    "findings": [str(f).strip() for f in raw_dim.get("findings", []) if str(f).strip()][:3],
                    "status": raw_dim.get("status", "ok" if by_dim.get(k) else "gap"),
                    "news_count": len(by_dim.get(k, [])),
                }
            else:
                dims_clean[k] = {
                    "label": DIMENSION_BY_KEY[k].label,
                    "headline": "本次检索未命中该维度最新公开报道",
                    "findings": [f"本次检索未命中{country}在{DIMENSION_BY_KEY[k].label}维度的公开报道（来源：实时新闻检索）"],
                    "status": "gap",
                    "news_count": len(by_dim.get(k, [])),
                }

        gaps = [str(g) for g in (distilled.get("gaps") or []) if str(g).strip()]
        if search_errors:
            gaps.extend(search_errors[:2])

        latency_ms = int((time.perf_counter() - t0) * 1000)
        report = {
            "country": profile.name,
            "code": profile.code,
            "en_name": profile.en_name,
            "region": profile.region,
            "status": "ok" if news_count > 0 else "empty",
            "mode": "deepseek" if live else "offline",
            "summary": str(distilled.get("summary") or "").strip(),
            "dimensions": dims_clean,
            "key_signals": [str(s).strip() for s in (distilled.get("key_signals") or []) if str(s).strip()][:3],
            "citations": citations,
            "gaps": list(dict.fromkeys(gaps)),
            "news_count": news_count,
            "latency_ms": latency_ms,
            "error": None,
        }
        mode_tag = "DeepSeek 提炼完成" if live else "离线规则整理完成"
        return {
            "subagent_reports": [report],
            "token_usage": token_records,
            "log": [f"Subagent[{country}]：独立检索 {news_count} 条新闻，{mode_tag}（{latency_ms} ms）"],
        }

    except Exception as e:
        # 故障隔离：单国异常只写进本国报告，绝对不中断其他 11 个国家 Subagent
        latency_ms = int((time.perf_counter() - t0) * 1000)
        err_msg = f"{type(e).__name__}: {str(e)[:180]}"
        report = {
            "country": profile.name,
            "code": profile.code,
            "en_name": profile.en_name,
            "region": profile.region,
            "status": "error",
            "mode": "deepseek" if live else "offline",
            "summary": f"{country} Subagent 执行异常，未影响其他国家调研。",
            "dimensions": {
                k: {
                    "label": DIMENSION_BY_KEY[k].label,
                    "headline": "子代理执行失败",
                    "findings": [],
                    "status": "error",
                    "news_count": 0,
                }
                for k in focus_keys
            },
            "key_signals": [],
            "citations": [],
            "gaps": [f"执行异常：{err_msg}"],
            "news_count": 0,
            "latency_ms": latency_ms,
            "error": err_msg,
        }
        return {
            "subagent_reports": [report],
            "token_usage": token_records,
            "log": [f"Subagent[{country}]：执行异常已隔离（{err_msg}），不影响其他国家"],
        }
