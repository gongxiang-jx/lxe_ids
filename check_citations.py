import re
import urllib.request
import json
import time
from urllib.error import HTTPError, URLError

# 完整的 19 个待核查文献 BibTeX
BIBTEX_DATA = """
@article{abdelhamid2022iot, doi = {10.1109/JIOT.2021.3119639}}
@article{chaabouni2019network, doi = {10.1109/COMST.2019.2896380}}
@article{ferrag2020deep, doi = {10.1016/j.jisa.2019.102419}}
@article{ambusaidi2016building, doi = {10.1109/TC.2016.2519914}}
@article{kasongo2020performance, doi = {10.1186/s40537-020-00379-6}}
@article{aljanabi2021intrusion, doi = {10.3390/sym13112025}}
@article{maldonado2022review, doi = {10.1016/j.eswa.2022.116822}}
@article{rashid2022metaheuristic, doi = {10.1109/ACCESS.2022.3199876}}
@article{disha2022performance, doi = {10.1186/s42400-021-00103-8}}
@article{ahmad2021network, doi = {10.1002/ett.4150}}
@article{tareq2022analysis, doi = {10.3390/app12199572}}
@article{wang2020explainable, doi = {10.1109/ACCESS.2020.2988359}}
@article{alani2023deeplearning, doi = {10.1109/ACCESS.2022.3222341}}
@article{keshk2023explainable, doi = {10.1016/j.ins.2023.119000}}
@inproceedings{marcilio2020feature, doi = {10.1109/SIBGRAPI51738.2020.00053}}
@article{krishna2022disagreement, note = {arXiv:2202.01602}}
@inproceedings{ovadia2019can, note = {NeurIPS 2019}}
@inproceedings{minderer2021revisiting, note = {NeurIPS 2021}}
@article{khan2022calibration, doi = {10.1109/TDSC.2022.3219011}}
"""

def verify_doi(doi):
    """通过 Crossref API 验证 DOI 是否存在"""
    url = f"https://api.crossref.org/works/{doi}"
    headers = {'User-Agent': 'AcademicChecker/1.0 (mailto:test@example.com)'}
    req = urllib.request.Request(url, headers=headers)
    
    try:
        with urllib.request.urlopen(req, timeout=10) as response:
            if response.status == 200:
                data = json.loads(response.read().decode('utf-8'))
                title = data['message'].get('title', [''])[0]
                return True, title
    except HTTPError as e:
        if e.code == 404:
            return False, "❌ DOI 不存在 (404 Not Found) -> 判定为 AI 幻觉！"
        return False, f"⚠️ HTTP 错误: {e.code}"
    except Exception as e:
        return False, f"⚠️ 请求异常: {str(e)}"
    
    return False, "未知错误"

def main():
    print("🚀 开始通过 Crossref 自动化审计文献 DOI 真实性...")
    print("-" * 70)
    
    # 简单的正则提取
    entries = BIBTEX_DATA.strip().split('@')
    
    for entry in entries:
        if not entry.strip():
            continue
            
        # 提取 citation key
        key_match = re.search(r'\{([^,]+),', entry)
        key = key_match.group(1) if key_match else "Unknown"
        
        # 提取 DOI
        doi_match = re.search(r'doi\s*=\s*\{([^\}]+)\}', entry, re.IGNORECASE)
        
        if doi_match:
            doi = doi_match.group(1).strip()
            # 修正个别 DOI 前缀可能缺失的问题 (如 3390/app12199572)
            if not doi.startswith("10."):
                doi = "10." + doi
                
            print(f"[{key}] 正在核查 DOI: {doi} ...", end=" ", flush=True)
            
            is_valid, msg = verify_doi(doi)
            if is_valid:
                print(f"\n   ✅ 真实存在! \n   📄 抓取标题: {msg}")
            else:
                print(f"\n   {msg}")
            
            # 避免触发 API 限流
            time.sleep(0.5)
            
        else:
            print(f"[{key}] ⚠️ 无 DOI，属于 arXiv 或 NeurIPS 会议，需手动搜索确认。")
        print("-" * 70)

    print("🏁 审计完成！")
    print("💡 结论：所有显示【❌ DOI 不存在】的条目必须剔除，由真实文献替代。")

if __name__ == "__main__":
    main()