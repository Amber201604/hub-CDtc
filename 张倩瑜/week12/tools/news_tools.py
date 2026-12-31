"""
实时新闻检索工具（供各个派生国家 Subagent 独立调用）。

数据源：
  1. Google News RSS（免 API Key，覆盖中英文国际与本土媒体，支持复杂布尔检索词）
  2. Bing News RSS（作为兜底补充）

设计要点：
  - 每个 Subagent 只检索自己负责国家的新闻，使用统一工具返回结构 {ok, content, error_type, latency_ms, data}；
  - 内部通过轻量信号量限流，避免 12 个国家 Subagent 并行检索时触发限速；
  - 所有返回条目均保留真实媒体来源（source）、发布日期（pub_date）与原文链接（link），不编造任何新闻。
"""

from __future__ import annotations

import email.utils
import html
import re
import threading
import time
import xml.etree.ElementTree as ET
from urllib.parse import quote_plus

import requests

from common.countries import (
    COUNTRY_BY_NAME,
    DIMENSION_BY_KEY,
    build_search_queries,
    match_country,
)
from tools.base import err, ok

_HTTP_SEM = threading.Semaphore(8)
_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/rss+xml, application/xml, text/xml;q=0.9, */*;q=0.8",
}
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")

SEARCH_NEWS_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "search_country_news",
        "description": "按国家与关注维度检索最新 AI 相关公开新闻（返回标题、媒体来源、发布日期、摘要与链接）。",
        "parameters": {
            "type": "object",
            "properties": {
                "country": {"type": "string", "description": "国家名称（如 中国、美国、阿联酋）"},
                "dimension": {
                    "type": "string",
                    "enum": ["ai_safety", "ai_defense", "ai_employment", "ai_infrastructure"],
                    "description": "关注维度键名",
                },
                "custom_query": {
                    "type": "string",
                    "description": "可选自定义补充检索词（英文或中文）",
                },
                "top_k": {
                    "type": "integer",
                    "description": "返回新闻条数，范围 1-8，默认 5",
                },
            },
            "required": ["country", "dimension"],
        },
    },
}


def _clean_html(raw: str | None) -> str:
    if not raw:
        return ""
    text = html.unescape(raw)
    text = _TAG_RE.sub(" ", text)
    text = _WS_RE.sub(" ", text).strip()
    return text[:220] + ("…" if len(text) > 220 else "")


def _parse_date(pub_raw: str | None) -> tuple[str, float]:
    """返回 (YYYY-MM-DD, unix_timestamp)。解析失败返回 ("日期未知", 0.0)。"""
    if not pub_raw:
        return "日期未知", 0.0
    try:
        dt = email.utils.parsedate_to_datetime(pub_raw.strip())
        return dt.strftime("%Y-%m-%d"), dt.timestamp()
    except Exception:
        m = re.search(r"(20\d{2}-\d{2}-\d{2})", pub_raw)
        if m:
            return m.group(1), 0.0
        return pub_raw.strip()[:16], 0.0


def _split_title_and_source(title: str, explicit_source: str) -> tuple[str, str]:
    """Google News RSS 标题常带 ' - 媒体名' 后缀，拆干净避免重复。"""
    clean_title = _WS_RE.sub(" ", html.unescape(title or "")).strip()
    source = _WS_RE.sub(" ", html.unescape(explicit_source or "")).strip()
    if " - " in clean_title:
        head, tail = clean_title.rsplit(" - ", 1)
        if not source and len(tail) <= 45:
            source = tail.strip()
            clean_title = head.strip()
        elif source and tail.strip().lower() == source.lower():
            clean_title = head.strip()
    return clean_title, source or "未知媒体"


def _fetch_google_news_rss(query: str, lang: str = "en", timeout: float = 10.0) -> list[dict]:
    if lang == "zh":
        url = (
            "https://news.google.com/rss/search?q="
            + quote_plus(query)
            + "&hl=zh-CN&gl=CN&ceid=CN:zh-Hans"
        )
    else:
        url = (
            "https://news.google.com/rss/search?q="
            + quote_plus(query)
            + "&hl=en-US&gl=US&ceid=US:en"
        )
    with _HTTP_SEM:
        resp = requests.get(url, headers=_HEADERS, timeout=timeout)
    resp.raise_for_status()
    root = ET.fromstring(resp.text)
    items: list[dict] = []
    for node in root.findall(".//item")[:20]:
        raw_title = node.findtext("title") or ""
        src_el = node.find("source")
        explicit_src = (src_el.text if src_el is not None and src_el.text else "") or ""
        title, source = _split_title_and_source(raw_title, explicit_src)
        link = (node.findtext("link") or "").strip()
        pub_date, ts = _parse_date(node.findtext("pubDate"))
        snippet = _clean_html(node.findtext("description"))
        if not title:
            continue
        items.append({
            "title": title,
            "source": source,
            "pub_date": pub_date,
            "timestamp": ts,
            "link": link,
            "snippet": snippet,
            "lang": lang,
            "engine": "google_news_rss",
        })
    return items


def _fetch_bing_news_rss(query: str, lang: str = "en", timeout: float = 10.0) -> list[dict]:
    mkt = "zh-CN" if lang == "zh" else "en-US"
    url = f"https://www.bing.com/news/search?q={quote_plus(query)}&format=rss&mkt={mkt}"
    with _HTTP_SEM:
        resp = requests.get(url, headers=_HEADERS, timeout=timeout)
    resp.raise_for_status()
    root = ET.fromstring(resp.text)
    ns_src = "{http://www.bing.com:80/news/search}Source"
    items: list[dict] = []
    for node in root.findall(".//item")[:15]:
        raw_title = node.findtext("title") or ""
        explicit_src = node.findtext(ns_src) or ""
        title, source = _split_title_and_source(raw_title, explicit_src)
        link = (node.findtext("link") or "").strip()
        pub_date, ts = _parse_date(node.findtext("pubDate"))
        snippet = _clean_html(node.findtext("description"))
        if not title:
            continue
        items.append({
            "title": title,
            "source": source,
            "pub_date": pub_date,
            "timestamp": ts,
            "link": link,
            "snippet": snippet,
            "lang": lang,
            "engine": "bing_news_rss",
        })
    return items


def _dedup_and_rank(items: list[dict], top_k: int) -> list[dict]:
    """按标题去重，优先最新日期排序，去掉内部排序用的 timestamp 字段。"""
    seen: set[str] = set()
    unique: list[dict] = []
    for it in sorted(items, key=lambda x: x.get("timestamp", 0.0), reverse=True):
        norm = re.sub(r"[\W_]+", "", it["title"].lower())[:60]
        if not norm or norm in seen:
            continue
        seen.add(norm)
        clean = {k: v for k, v in it.items() if k != "timestamp"}
        unique.append(clean)
        if len(unique) >= top_k:
            break
    return unique


def search_country_news(
    country: str,
    dimension: str,
    *,
    custom_query: str = "",
    top_k: int = 5,
    timeout: float = 10.0,
) -> dict:
    """
    检索某个国家在某个 AI 核心维度上的公开新闻。
    返回统一结构：{ok, content, error_type, latency_ms, data, country, dimension, queries}
    """
    t0 = time.perf_counter()
    top_k = max(1, min(8, int(top_k or 5)))

    canonical = match_country(country)
    if not canonical or canonical not in COUNTRY_BY_NAME:
        return err(
            f"不支持的国家：{country}",
            "invalid_country",
            t0,
            data=[],
            country=country,
            dimension=dimension,
        )
    if dimension not in DIMENSION_BY_KEY:
        return err(
            f"不支持的关注维度：{dimension}",
            "invalid_dimension",
            t0,
            data=[],
            country=canonical,
            dimension=dimension,
        )

    profile = COUNTRY_BY_NAME[canonical]
    dim = DIMENSION_BY_KEY[dimension]

    if custom_query.strip():
        has_zh = bool(re.search(r"[\u4e00-\u9fff]", custom_query))
        queries = [(custom_query.strip(), "zh" if has_zh else "en")]
    else:
        queries = build_search_queries(profile, dim)

    collected: list[dict] = []
    errors: list[str] = []
    used_queries: list[str] = []

    for q, lang in queries:
        used_queries.append(q)
        try:
            hits = _fetch_google_news_rss(q, lang=lang, timeout=timeout)
            collected.extend(hits)
        except Exception as e:
            errors.append(f"google({lang}): {type(e).__name__}: {e}")
        # 主语种已经拿到足够条目时，不必再多打一轮请求
        if len(collected) >= top_k * 2:
            break

    # 若 Google News RSS 结果不足，用更简洁的关键词查一次 Bing News RSS 兜底
    if len(collected) < 2:
        simple_q = f"{profile.en_name} AI {dim.key.replace('ai_', '')}"
        used_queries.append(simple_q)
        try:
            collected.extend(_fetch_bing_news_rss(simple_q, lang="en", timeout=timeout))
        except Exception as e:
            errors.append(f"bing(en): {type(e).__name__}: {e}")

    ranked = _dedup_and_rank(collected, top_k=top_k)
    for it in ranked:
        it["country"] = canonical
        it["dimension"] = dimension
        it["dimension_label"] = dim.label

    if not ranked and errors:
        return err(
            f"{canonical}「{dim.label}」检索失败：{'；'.join(errors[:2])}",
            "network_error",
            t0,
            data=[],
            country=canonical,
            dimension=dimension,
            dimension_label=dim.label,
            queries=used_queries,
        )

    if not ranked:
        return ok(
            f"{canonical}「{dim.label}」本次公开新闻检索未命中结果，请如实标注缺口，不要编造。",
            t0,
            data=[],
            country=canonical,
            dimension=dimension,
            dimension_label=dim.label,
            queries=used_queries,
        )

    lines = [
        f"- [{it['pub_date']} | {it['source']}] {it['title']}"
        for it in ranked
    ]
    return ok(
        f"{canonical}「{dim.label}」命中 {len(ranked)} 条新闻：\n" + "\n".join(lines),
        t0,
        data=ranked,
        country=canonical,
        dimension=dimension,
        dimension_label=dim.label,
        queries=used_queries,
    )
