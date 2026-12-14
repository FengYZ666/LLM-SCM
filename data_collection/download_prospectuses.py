import os
import time
import requests
from tqdm import tqdm

import json

# Configure
DOWNLOAD_DIR = "data/prospectuses"
STOCK_LIST_FILE = "data/lithium_stock_list.json"

def get_stock_list():
    """Get list of stocks from the filtered local file."""
    try:
        if os.path.exists(STOCK_LIST_FILE):
             with open(STOCK_LIST_FILE, 'r', encoding='utf-8') as f:
                data = json.load(f)
                codes = [item['code'] for item in data]
                print(f"Loaded {len(codes)} stocks from {STOCK_LIST_FILE}.")
                return codes
        else:
             print(f"Stock list file not found: {STOCK_LIST_FILE}")
             return []

    except Exception as e:
        print(f"Error reading stock list file: {e}")
        return []

def fetch_notices(stock_code):
    """Fetch notices for a specific stock code using EastMoney API."""
    url = "https://np-anotice-stock.eastmoney.com/api/security/ann"
    # Search the first 100 financing notices in the specified date range.
    params = {
        "sr": "-1",
        "page_size": "100",
        "page_index": "1",
        "ann_type": "A",
        "client_source": "web",
        "f_node": "2",  # 2 = Fundraising / Financing (contains IPO)
        "s_node": "0",
        "stock_list": stock_code,
        "begin_time": "2000-01-01",
        "end_time": "2025-12-31"
    }

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    }

    try:
        r = requests.get(url, params=params, headers=headers, timeout=10)
        r.raise_for_status()
        data = r.json()
        if "data" in data and data["data"] and "list" in data["data"]:
            return data["data"]["list"]
    except Exception as e:
        print(f"Error fetching notices for {stock_code}: {e}")
    return []

def filter_prospectus(notices):
    """Filter notices to find IPO prospectus."""
    candidates = []
    for item in notices:
        title = item.get("title", "")
        # Prospectus usually contains "招股说明书"
        # STRICTER FILTERS: Exclude announcements, heavy summaries, foreign listings (GDR), etc.
        if "招股说明书" in title:
            # Exclude keywords
            exclude_keywords = [
                "摘要", "发行保荐书", "上市公告书", "提示性公告",
                "法律意见书", "反馈意见", "回复", "只", "GDR",
                "获得", "批准", "核查意见", "律师事务所",
                "会计师事务所", "评估报告", "承诺", "声明",
                "概要" # Fixed: added "概要"
            ]
            if any(k in title for k in exclude_keywords):
                continue

            # Exclude titles ending with "公告" (often "关于...的公告")
            if title.endswith("公告"):
                continue

            candidates.append(item)
    return candidates

def download_file(url, filepath):
    """Download file from url to filepath."""
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        }
        r = requests.get(url, headers=headers, stream=True, timeout=30)
        r.raise_for_status()

        # Check content type if possible, or just download and check size later.
        # EastMoney PDF server might return text/html for errors.

        total_size = 0
        with open(filepath, 'wb') as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
                total_size += len(chunk)

        # Validation: Check file size.
        # Prospectuses are usually > 200KB.
        # If less than 50KB, it's definitely corrupt or an error page.
        if total_size < 50 * 1024:
            print(f"File too small ({total_size} bytes). likely corrupted or error page. Deleting.")
            os.remove(filepath)
            return False

        return True
    except Exception as e:
        print(f"Error downloading {url}: {e}")
        if os.path.exists(filepath):
            os.remove(filepath)
        return False

def main():
    if not os.path.exists(DOWNLOAD_DIR):
        os.makedirs(DOWNLOAD_DIR)

    codes = get_stock_list()

    print(f"Processing {len(codes)} stocks...")

    for code in tqdm(codes):
        notices = fetch_notices(code)
        prospectuses = filter_prospectus(notices)

        if prospectuses:
            for item in prospectuses:
                title = item.get("title")
                date = item.get("notice_date", "")[:10]
                art_code = item.get("art_code")

                print(f"Found candidate: {title} ({date})")

                file_url = f"https://pdf.dfcfw.com/pdf/H2_{art_code}_1.pdf"

                filename = f"{code}_{date}_{title}.pdf".replace("/", "_")
                filepath = os.path.join(DOWNLOAD_DIR, filename)

                if os.path.exists(filepath):
                    print(f"Skipping {filename}, already exists.")
                    continue

                print(f"Downloading {filename}...")
                if download_file(file_url, filepath):
                    print("Done.")
                else:
                    print("Failed to download PDF. Trying fallback URL construction...")

                break
        else:
             pass

        time.sleep(1)

if __name__ == "__main__":
    main()
