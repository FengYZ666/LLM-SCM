import json
import os

def filter_lithium_companies(file_path):
    lithium_companies = []

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                company = json.loads(line)
                # Combine relevant fields for text search
                search_text = str(company.get('BusinessScope', '')) + \
                              str(company.get('MAINBUSSINESS', '')) + \
                              str(company.get('ShortName', '')) + \
                              str(company.get('FullName', ''))

                if '锂' in search_text:
                    lithium_companies.append({
                        'code': company.get('Symbol'),
                        'name': company.get('ShortName')
                    })
            except json.JSONDecodeError:
                continue

    return lithium_companies

if __name__ == "__main__":
    file_path = "data/上市公司基本信息/STK_LISTEDCOINFOANL_Latest.json"
    if os.path.exists(file_path):
        results = filter_lithium_companies(file_path)
        print(f"Found {len(results)} lithium-related companies.")
        # Save to a temporary file or just print the codes for the next script to use
        with open("data/lithium_stock_list.json", "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print("Saved list to data/lithium_stock_list.json")
    else:
        print(f"File not found: {file_path}")
