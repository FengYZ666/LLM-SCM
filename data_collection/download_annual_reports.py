import argparse
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import requests


DEFAULT_INPUT = Path("literature_review/chat/锂电供应链公司清单_修订版.xlsx")
DEFAULT_OUTPUT_DIR = Path("data/annual_reports/2024")
DEFAULT_YEAR = 2024

TOP_SEARCH_URL = "https://www.cninfo.com.cn/new/information/topSearch/query"
ANNOUNCEMENT_QUERY_URL = "https://www.cninfo.com.cn/new/hisAnnouncement/query"
DOWNLOAD_BASE_URL = "https://static.cninfo.com.cn/"

COMMON_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/javascript, */*; q=0.01",
    "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
    "X-Requested-With": "XMLHttpRequest",
}

CODE_PATTERN = re.compile(r"\b(\d{6})\.(SZ|SH|BJ)\b", re.IGNORECASE)
INVALID_FILENAME_CHARS = re.compile(r'[\\/:*?"<>|]+')

MARKET_CONFIG = {
    "SZ": {"column": "szse", "plate": "sz", "category_hint": "A股"},
    "SH": {"column": "sse", "plate": "sh", "category_hint": "A股"},
    "BJ": {"column": "bj", "plate": "bj", "category_hint": "三板"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="批量下载锂电供应链公司 2024 年报 PDF。")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="公司清单 Excel 路径。")
    parser.add_argument("--sheet", default=0, help="Excel sheet 名称或索引。")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="年报 PDF 输出目录。",
    )
    parser.add_argument("--year", type=int, default=DEFAULT_YEAR, help="目标年报年份。")
    parser.add_argument("--sleep", type=float, default=0.6, help="每家公司请求间隔秒数。")
    parser.add_argument("--timeout", type=int, default=25, help="单次请求超时时间（秒）。")
    parser.add_argument("--limit", type=int, default=None, help="仅处理前 N 家，用于调试。")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已存在文件。")
    return parser.parse_args()


def sanitize_filename(name: str) -> str:
    cleaned = INVALID_FILENAME_CHARS.sub("_", name).strip()
    return cleaned[:180]


def build_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(COMMON_HEADERS)
    return session


def load_company_targets(excel_path: Path, sheet) -> List[Dict[str, str]]:
    df = pd.read_excel(excel_path, sheet_name=sheet)
    targets: List[Dict[str, str]] = []
    seen = set()

    for _, row in df.iterrows():
        raw_code = str(row.get("股票代码", "")).strip()
        matches = CODE_PATTERN.findall(raw_code)
        if not matches:
            continue

        code, suffix = matches[0]
        suffix = suffix.upper()
        key = f"{code}.{suffix}"
        if key in seen:
            continue
        seen.add(key)

        targets.append(
            {
                "code": code,
                "suffix": suffix,
                "full_name": str(row.get("公司全称", "")).strip(),
                "short_name": str(row.get("简称", "")).strip(),
                "raw_code": raw_code,
                "exchange": str(row.get("上市交易所", "")).strip(),
            }
        )

    return targets


def lookup_org_id(session: requests.Session, code: str, suffix: str, timeout: int) -> Optional[str]:
    response = session.post(
        TOP_SEARCH_URL,
        data={"keyWord": code, "maxNum": "10"},
        timeout=timeout,
    )
    response.raise_for_status()
    items = response.json()

    category_hint = MARKET_CONFIG[suffix]["category_hint"]
    for item in items:
        if item.get("code") == code and category_hint in item.get("category", ""):
            return item.get("orgId")

    for item in items:
        if item.get("code") == code:
            return item.get("orgId")

    return None


def query_announcements(
    session: requests.Session,
    code: str,
    suffix: str,
    org_id: str,
    report_year: int,
    timeout: int,
) -> List[Dict]:
    config = MARKET_CONFIG[suffix]
    session.headers["Referer"] = (
        "https://www.cninfo.com.cn/new/commonUrl/pageOfSearch"
        "?url=disclosure/list/search&checkedCategory=category_ndbg_szsh"
    )

    disclosure_start = f"{report_year + 1}-01-01"
    disclosure_end = f"{report_year + 2}-12-31"
    response = session.post(
        ANNOUNCEMENT_QUERY_URL,
        data={
            "pageNum": 1,
            "pageSize": 30,
            "column": config["column"],
            "tabName": "fulltext",
            "plate": config["plate"],
            "stock": f"{code},{org_id}",
            "searchkey": "",
            "secid": "",
            "category": "category_ndbg_szsh;",
            "trade": "",
            "seDate": f"{disclosure_start}~{disclosure_end}",
            "sortName": "time",
            "sortType": "desc",
            "isHLtitle": "true",
        },
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()
    return payload.get("announcements") or []


def pick_annual_report(announcements: List[Dict], report_year: int) -> Optional[Dict]:
    target_title = f"{report_year}年年度报告"
    exclude_keywords = [
        "摘要",
        "英文",
        "更正",
        "修订",
        "取消",
        "问询函",
        "意见",
        "说明",
        "公告",
        "提示",
    ]

    exact_matches = []
    fallback_matches = []

    for item in announcements:
        title = str(item.get("announcementTitle", "")).strip()
        if target_title not in title:
            continue
        if any(keyword in title for keyword in exclude_keywords):
            continue
        if title == target_title:
            exact_matches.append(item)
        else:
            fallback_matches.append(item)

    if exact_matches:
        return sorted(exact_matches, key=lambda x: x.get("announcementTime", 0), reverse=True)[0]
    if fallback_matches:
        return sorted(
            fallback_matches,
            key=lambda x: (len(str(x.get("announcementTitle", ""))), -x.get("announcementTime", 0)),
        )[0]
    return None


def download_pdf(
    session: requests.Session,
    announcement: Dict,
    target_path: Path,
    timeout: int,
) -> int:
    adjunct_url = announcement.get("adjunctUrl", "").lstrip("/")
    if not adjunct_url:
        raise ValueError("公告缺少 adjunctUrl，无法下载 PDF。")

    url = DOWNLOAD_BASE_URL + adjunct_url
    with session.get(url, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        total_bytes = 0
        with target_path.open("wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                if not chunk:
                    continue
                f.write(chunk)
                total_bytes += len(chunk)

    if total_bytes < 50 * 1024:
        target_path.unlink(missing_ok=True)
        raise ValueError(f"下载文件过小，疑似异常页面: {total_bytes} bytes")

    return total_bytes


def write_manifest(output_dir: Path, report_year: int, results: List[Dict]) -> None:
    manifest_path = output_dir / f"manifest_{report_year}.json"
    manifest_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    targets = load_company_targets(args.input, args.sheet)
    if args.limit is not None:
        targets = targets[: args.limit]

    print(f"已加载 {len(targets)} 家目标公司")
    print(f"输出目录: {output_dir}")

    session = build_session()
    results: List[Dict] = []

    for index, company in enumerate(targets, start=1):
        code = company["code"]
        suffix = company["suffix"]
        short_name = company["short_name"] or company["full_name"] or code
        label = f"{code}.{suffix} {short_name}"
        print(f"\n[{index}/{len(targets)}] 处理 {label}")

        record = {
            **company,
            "report_year": args.year,
            "status": "pending",
        }

        try:
            org_id = lookup_org_id(session, code, suffix, args.timeout)
            if not org_id:
                raise ValueError("未查询到 orgId")
            record["org_id"] = org_id

            announcements = query_announcements(session, code, suffix, org_id, args.year, args.timeout)
            record["announcement_count"] = len(announcements)

            report = pick_annual_report(announcements, args.year)
            if not report:
                raise ValueError(f"未找到 {args.year} 年年度报告正文")

            title = str(report.get("announcementTitle", f"{args.year}年年度报告")).strip()
            publish_ts = report.get("announcementTime")
            pdf_name = sanitize_filename(f"{code}_{short_name}_{title}.pdf")
            pdf_path = output_dir / pdf_name

            record["announcement_title"] = title
            record["announcement_id"] = report.get("announcementId")
            record["adjunct_url"] = report.get("adjunctUrl")
            record["publish_time"] = publish_ts
            record["pdf_path"] = str(pdf_path)

            if pdf_path.exists() and not args.overwrite:
                size = pdf_path.stat().st_size
                record["status"] = "skipped_existing"
                record["bytes"] = size
                print(f"  已存在，跳过: {pdf_name}")
            else:
                size = download_pdf(session, report, pdf_path, args.timeout)
                record["status"] = "downloaded"
                record["bytes"] = size
                print(f"  下载完成: {pdf_name} ({size} bytes)")

        except Exception as exc:
            record["status"] = "failed"
            record["error"] = str(exc)
            print(f"  失败: {exc}")

        results.append(record)
        write_manifest(output_dir, args.year, results)
        time.sleep(args.sleep)

    downloaded = sum(item["status"] == "downloaded" for item in results)
    skipped = sum(item["status"] == "skipped_existing" for item in results)
    failed = sum(item["status"] == "failed" for item in results)

    print("\n处理完成")
    print(f"下载成功: {downloaded}")
    print(f"已存在跳过: {skipped}")
    print(f"失败: {failed}")
    print(f"结果清单: {output_dir / f'manifest_{args.year}.json'}")


if __name__ == "__main__":
    main()
