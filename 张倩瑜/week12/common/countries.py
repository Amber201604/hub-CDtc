"""
国家清单与四大 AI 调研维度定义。

12 个目标国家：
  中国、美国、俄罗斯、日本、英国、法国、奥地利、肯尼亚、印度、土耳其、印度尼西亚、阿联酋

4 个核心关注维度：
  1. AI安全（治理、监管、安全评测、红队与风险控制）
  2. AI国防应用（军事智能化、自主武器、国防采购与战略）
  3. AI民生就业（就业替代与新增、技能再培训、教育与公共民生服务）
  4. AI建设（算力中心、芯片与大模型基础设施、能源保障与国家AI投资）
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FocusDimension:
    key: str
    label: str
    description: str
    en_terms: str
    zh_terms: str
    keywords: tuple[str, ...]


@dataclass(frozen=True)
class CountryProfile:
    code: str
    name: str
    en_name: str
    region: str
    aliases: tuple[str, ...]
    query_en: str
    query_zh: str
    prefer_zh: bool = False


FOCUS_DIMENSIONS: tuple[FocusDimension, ...] = (
    FocusDimension(
        key="ai_safety",
        label="AI安全",
        description="AI安全评测、监管法规、治理框架、深度伪造与内容安全、跨境出口与风险控制",
        en_terms='("AI safety" OR "AI regulation" OR "AI governance" OR "AI Act" OR "AI risk")',
        zh_terms="(人工智能安全 OR AI安全 OR AI治理 OR 人工智能监管)",
        keywords=("安全", "治理", "监管", "合规", "风险", "法案", "伦理", "safety", "governance", "regulation"),
    ),
    FocusDimension(
        key="ai_defense",
        label="AI国防应用",
        description="AI在国防与军事领域的应用、无人/自主系统、情报侦察、国防采购与军事AI原则",
        en_terms='(defense OR defence OR military OR army OR "autonomous weapons" OR "defense AI" OR drone OR Pentagon OR NATO) "AI"',
        zh_terms="(人工智能 国防 OR AI 军事 OR 军用AI OR 无人作战 OR 军事智能化)",
        keywords=("国防", "军事", "军队", "武器", "无人机", "作战", "defense", "defence", "military"),
    ),
    FocusDimension(
        key="ai_employment",
        label="AI民生就业",
        description="AI对就业市场与岗位结构的冲击、裁员与新增岗位、技能再培训、教育医疗等民生影响",
        en_terms='(jobs OR employment OR workforce OR labor OR workers OR layoff OR reskilling OR education) "AI"',
        zh_terms="(人工智能 就业 OR AI 就业 OR AI 民生 OR 劳动力 岗位)",
        keywords=("民生", "就业", "岗位", "裁员", "劳动力", "工资", "培训", "教育", "jobs", "employment", "workforce"),
    ),
    FocusDimension(
        key="ai_infrastructure",
        label="AI建设",
        description="AI算力基础设施、数据中心、芯片与半导体、主权大模型、能源电力与国家级AI投资计划",
        en_terms='("data center" OR "data centers" OR "AI infrastructure" OR "sovereign AI" OR "AI compute" OR "AI chips" OR supercomputer) "AI"',
        zh_terms="(人工智能 算力 OR AI 基础设施 OR 智算中心 OR 大模型 建设 OR 数据中心)",
        keywords=("建设", "算力", "基建", "基础设施", "数据中心", "芯片", "投资", "大模型", "infrastructure", "compute", "data center"),
    ),
)

DIMENSION_BY_KEY: dict[str, FocusDimension] = {d.key: d for d in FOCUS_DIMENSIONS}
DIMENSION_LABELS: tuple[str, ...] = tuple(d.label for d in FOCUS_DIMENSIONS)

COUNTRIES: tuple[CountryProfile, ...] = (
    CountryProfile(
        code="CN",
        name="中国",
        en_name="China",
        region="东亚",
        aliases=("中国", "China", "PRC", "中方"),
        query_en="China",
        query_zh="中国",
        prefer_zh=True,
    ),
    CountryProfile(
        code="US",
        name="美国",
        en_name="United States",
        region="北美",
        aliases=("美国", "United States", "USA", "U.S.", "美方"),
        query_en='("United States" OR "U.S.")',
        query_zh="美国",
    ),
    CountryProfile(
        code="RU",
        name="俄罗斯",
        en_name="Russia",
        region="欧亚",
        aliases=("俄罗斯", "俄国", "Russia", "俄方"),
        query_en="Russia",
        query_zh="俄罗斯",
    ),
    CountryProfile(
        code="JP",
        name="日本",
        en_name="Japan",
        region="东亚",
        aliases=("日本", "Japan", "日方"),
        query_en="Japan",
        query_zh="日本",
    ),
    CountryProfile(
        code="GB",
        name="英国",
        en_name="United Kingdom",
        region="欧洲",
        aliases=("英国", "United Kingdom", "UK", "Britain", "英方"),
        query_en='("UK" OR "Britain" OR "United Kingdom")',
        query_zh="英国",
    ),
    CountryProfile(
        code="FR",
        name="法国",
        en_name="France",
        region="欧洲",
        aliases=("法国", "France", "法方"),
        query_en="France",
        query_zh="法国",
    ),
    CountryProfile(
        code="AT",
        name="奥地利",
        en_name="Austria",
        region="欧洲",
        aliases=("奥地利", "Austria", "维也纳"),
        query_en="Austria",
        query_zh="奥地利",
    ),
    CountryProfile(
        code="KE",
        name="肯尼亚",
        en_name="Kenya",
        region="非洲",
        aliases=("肯尼亚", "Kenya", "内罗毕"),
        query_en="Kenya",
        query_zh="肯尼亚",
    ),
    CountryProfile(
        code="IN",
        name="印度",
        en_name="India",
        region="南亚",
        aliases=("印度", "India", "印方"),
        query_en="India",
        query_zh="印度",
    ),
    CountryProfile(
        code="TR",
        name="土耳其",
        en_name="Turkey",
        region="西亚/欧亚",
        aliases=("土耳其", "Turkey", "Türkiye", "Turkiye"),
        query_en='(Turkey OR Turkiye)',
        query_zh="土耳其",
    ),
    CountryProfile(
        code="ID",
        name="印度尼西亚",
        en_name="Indonesia",
        region="东南亚",
        aliases=("印度尼西亚", "印尼", "Indonesia"),
        query_en="Indonesia",
        query_zh="印度尼西亚",
    ),
    CountryProfile(
        code="AE",
        name="阿联酋",
        en_name="United Arab Emirates",
        region="中东",
        aliases=("阿联酋", "阿拉伯联合酋长国", "UAE", "United Arab Emirates", "阿布扎比", "迪拜"),
        query_en='(UAE OR "United Arab Emirates")',
        query_zh="阿联酋",
    ),
)

COUNTRY_BY_NAME: dict[str, CountryProfile] = {c.name: c for c in COUNTRIES}
ALL_COUNTRY_NAMES: list[str] = [c.name for c in COUNTRIES]


def match_country(raw: str) -> str | None:
    """把用户输入或模型输出的国家名映射到 12 国标准中文名。"""
    text = (raw or "").strip()
    if not text:
        return None
    low = text.lower()
    for c in COUNTRIES:
        if text == c.name or low == c.code.lower() or low == c.en_name.lower():
            return c.name
        for alias in c.aliases:
            if low == alias.lower():
                return c.name
    return None


def detect_countries(question: str) -> list[str]:
    """从问题文本中识别提到的国家，顺序按 COUNTRIES 固定排列。"""
    q_low = (question or "").lower()
    found: list[str] = []
    for c in COUNTRIES:
        if any(alias.lower() in q_low for alias in c.aliases):
            found.append(c.name)
    return found


def detect_focus_keys(question: str) -> list[str]:
    """从问题文本中识别关注维度；都没单独点名时返回全部 4 个核心维度。"""
    q_low = (question or "").lower()
    found: list[str] = []
    for d in FOCUS_DIMENSIONS:
        if any(kw.lower() in q_low for kw in d.keywords):
            found.append(d.key)
    return found or [d.key for d in FOCUS_DIMENSIONS]


def build_search_queries(country: CountryProfile, dim: FocusDimension) -> list[tuple[str, str]]:
    """
    为「指定国家 × 指定维度」生成检索词列表：[(query, lang), ...]
    lang 取 "zh" 或 "en"。
    """
    queries: list[tuple[str, str]] = []
    if country.prefer_zh:
        queries.append((f"{country.query_zh} {dim.zh_terms}", "zh"))
        queries.append((f"{country.query_en} {dim.en_terms}", "en"))
    else:
        queries.append((f"{country.query_en} {dim.en_terms}", "en"))
        # 保留一条中文补充查询，方便某些小语种国家命中中文国际报道
        queries.append((f"{country.query_zh} {dim.zh_terms}", "zh"))
    return queries
