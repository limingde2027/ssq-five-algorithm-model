#!/usr/bin/env python3
"""Incrementally synchronize SSQ draws from Shanghai Welfare Lottery + Sina cross-check."""
from __future__ import annotations
import csv, json, re, sqlite3, sys, time, urllib.parse
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen
from html.parser import HTMLParser

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data" / "ssq-history.csv"
DB_PATH = ROOT / "data" / "ssq-history.sqlite"
STATUS_PATH = ROOT / "data" / "sync-status.json"
SHANGHAI_URL = "https://www.swlc.net.cn/lottery/ssq.html?limit=100&view=previous"
# The official archive may be CDN-cached after a draw; cache-bust each run without changing the source.
CACHE_BUST = True
SINA_URL = "https://lotto.sina.cn/open/openReview.d.html?lottId=614"
UA = "Mozilla/5.0 (compatible; SSQHistorySync/1.0)"

def fetch(url: str) -> str:
    if CACHE_BUST:
        joiner = "&" if "?" in url else "?"
        url = f"{url}{joiner}_sync={int(time.time())}"
    req = Request(url, headers={"User-Agent": UA, "Accept-Language": "zh-CN,zh;q=0.9", "Cache-Control": "no-cache", "Pragma": "no-cache"})
    with urlopen(req, timeout=25) as response:
        raw = response.read()
        charset = response.headers.get_content_charset() or "utf-8"
    return raw.decode(charset, errors="replace")

def clean_html(html: str) -> str:
    html = re.sub(r"<script\b[^>]*>.*?</script>|<style\b[^>]*>.*?</style>", " ", html, flags=re.I|re.S)
    text = re.sub(r"<[^>]+>", " ", html)
    import html as htmlmod
    return re.sub(r"\s+", " ", htmlmod.unescape(text)).strip()

def valid_record(issue, date, red, blue, source):
    issue = str(issue).strip()
    date = str(date).strip()[:10]
    red = [int(x) for x in re.findall(r"\d{1,2}", str(red))]
    blue_match = re.search(r"\d{1,2}", str(blue))
    if not re.fullmatch(r"\d{7}", issue) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
        return None
    if len(red) != 6 or len(set(red)) != 6 or min(red) < 1 or max(red) > 33 or not blue_match:
        return None
    b = int(blue_match.group())
    if not 1 <= b <= 16:
        return None
    return {"issue":issue,"draw_date":date,**{f"red_{i+1:02d}":red[i] for i in range(6)},"blue":b,"source":source}

def parse_shanghai(html):
    # Table rows contain issue, date, concatenated six red balls, then one blue ball.
    rows = re.findall(r"<tr\b[^>]*>(.*?)</tr>", html, flags=re.I|re.S)
    found = {}
    for row in rows:
        cells = re.findall(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", row, flags=re.I|re.S)
        vals = [clean_html(x) for x in cells]
        if len(vals) < 4:
            continue
        issue_m = re.search(r"\b(20\d{5})\b", vals[0])
        date_m = re.search(r"(20\d{2}-\d{2}-\d{2})", vals[1])
        red_m = re.search(r"\b(\d{12})\b", vals[2].replace(" ", ""))
        blue_m = re.search(r"\b(\d{1,2})\b", vals[3])
        if issue_m and date_m and red_m and blue_m:
            rec = valid_record(issue_m.group(1),date_m.group(1),red_m.group(1),blue_m.group(1),"上海福彩")
            if rec: found[rec["issue"]] = rec
    if not found:
        # Text fallback for page renderings that do not expose table markup.
        text = clean_html(html)
        pat = re.compile(r"(20\d{5})\s+(20\d{2}-\d{2}-\d{2})\s+(\d{12})\s+(\d{1,2})")
        for m in pat.finditer(text):
            rec=valid_record(*m.groups(),"上海福彩")
            if rec: found[rec["issue"]]=rec
    if not found:
        raise RuntimeError("上海福彩页面未解析到有效开奖记录，停止更新以保护数据库")
    return found

def parse_sina(html):
    found={}
    text=clean_html(html)
    # Sina's history page displays entries such as: 第2026146期（2026-12-20）：红球 02 ... 31，蓝球 14
    pat=re.compile(r"(?:第\s*)?(20\d{5})\s*期?\s*[（(]\s*(20\d{2}-\d{2}-\d{2})[^）)]*[）)]\s*[:：]?\s*(?:开奖号码[：:]?\s*)?(?:红球\s*)?((?:\d{1,2}\s+){5}\d{1,2})\s*[，,;；]?\s*(?:蓝球\s*)?(\d{1,2})")
    for m in pat.finditer(text):
        rec=valid_record(*m.groups(),"新浪彩票")
        if rec: found[rec["issue"]]=rec
    # Alternate compact rendering.
    if not found:
        pat2=re.compile(r"(20\d{5})\s*[（(]\s*(20\d{2}-\d{2}-\d{2})[^）)]*[）)]\s*.*?((?:\d{2}\s+){5}\d{2}).{0,30}?蓝球\s*(\d{1,2})")
        for m in pat2.finditer(text):
            rec=valid_record(*m.groups(),"新浪彩票")
            if rec: found[rec["issue"]]=rec
    if not found:
        raise RuntimeError("新浪彩票页面未解析到有效开奖记录，停止更新以保护数据库")
    return found

def read_existing():
    with CSV_PATH.open("r",encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    return {r["issue"]:r for r in rows}

def write_database(records):
    cols=["issue","draw_date","red_01","red_02","red_03","red_04","red_05","red_06","blue"]
    ordered=sorted(records.values(),key=lambda x:(x["draw_date"],x["issue"]))
    with CSV_PATH.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader()
        for r in ordered:
            w.writerow({k:r[k] for k in cols})
    with sqlite3.connect(DB_PATH) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS draws (
          issue TEXT PRIMARY KEY, draw_date TEXT NOT NULL,
          red_01 INTEGER NOT NULL, red_02 INTEGER NOT NULL, red_03 INTEGER NOT NULL,
          red_04 INTEGER NOT NULL, red_05 INTEGER NOT NULL, red_06 INTEGER NOT NULL,
          blue INTEGER NOT NULL, verified INTEGER NOT NULL DEFAULT 1,
          source_primary TEXT NOT NULL, source_secondary TEXT NOT NULL)""")
        con.execute("DELETE FROM draws")
        con.executemany("""INSERT INTO draws
          (issue,draw_date,red_01,red_02,red_03,red_04,red_05,red_06,blue,verified,source_primary,source_secondary)
          VALUES (?,?,?,?,?,?,?,?,?,1,'上海福彩','新浪彩票')""",
          [(r["issue"],r["draw_date"],*[r[f"red_{i:02d}"] for i in range(1,7)],r["blue"]) for r in ordered])
        con.execute("CREATE INDEX IF NOT EXISTS idx_draw_date ON draws(draw_date)")

def main():
    existing=read_existing()
    sh=parse_shanghai(fetch(SHANGHAI_URL))
    si=parse_sina(fetch(SINA_URL))
    common=set(sh)&set(si)
    if not common:
        raise RuntimeError("两个数据源没有可交叉核对的共同期号，数据库未修改")
    disagreements=[]
    verified={}
    for issue in common:
        a,b=sh[issue],si[issue]
        fields=["draw_date",*[f"red_{i:02d}" for i in range(1,7)],"blue"]
        if any(str(a[k])!=str(b[k]) for k in fields):
            disagreements.append(issue)
        else:
            verified[issue]=a
    if not verified:
        raise RuntimeError("两个来源的数据均未能一致核验，数据库未修改")
    # Require the newest Shanghai record to be confirmed by Sina before adding it.
    newest_sh=max(sh)
    newest_si=max(si)
    if newest_sh not in verified:
        # Do not write Sina-only results. This is a normal publication lag, not a parser success.
        raise RuntimeError(f"双源未同步：上海福彩最新期 {newest_sh}，新浪彩票最新期 {newest_si}；暂不写入任何新记录")
    merged=dict(existing)
    added=0
    for issue,rec in verified.items():
        if issue not in merged:
            merged[issue]={k:str(rec[k]) for k in ["issue","draw_date",*[f"red_{i:02d}" for i in range(1,7)],"blue"]}
            added+=1
        else:
            old=merged[issue]
            keys=["draw_date",*[f"red_{i:02d}" for i in range(1,7)],"blue"]
            if any(int(old[k])!=int(rec[k]) if k!="draw_date" else old[k]!=rec[k] for k in keys):
                disagreements.append(issue)
    if disagreements:
        raise RuntimeError("发现来源分歧或与本地库不一致的期号："+",".join(sorted(set(disagreements))))
    # Keep only verified additions; never silently rewrite old historical rows.
    if added:
        write_database(merged)
    else:
        # Ensure the SQLite database exists even on the first no-op run.
        if not DB_PATH.exists(): write_database(merged)
    status={
      "checked_at_utc":datetime.now(timezone.utc).isoformat(),
      "primary_source":"上海福彩",
      "secondary_source":"新浪彩票",
      "primary_latest_issue":newest_sh,
      "secondary_latest_issue":max(si),
      "common_verified_issues":len(verified),
      "new_records_added":added,
      "total_records":len(merged),
      "status":"ok",
      "note":"仅在两个来源期号、日期、6个红球和蓝球全部一致时追加；旧记录不自动覆盖。"
    }
    STATUS_PATH.write_text(json.dumps(status,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(status,ensure_ascii=False))
if __name__=="__main__":
    try: main()
    except Exception as e:
        print(f"SYNC FAILED: {e}",file=sys.stderr)
        sys.exit(1)
