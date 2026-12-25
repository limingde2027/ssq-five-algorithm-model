from pathlib import Path
import json
import numpy as np
import pandas as pd

RED_COLS = [f'red_{i:02d}' for i in range(1, 7)]
MODEL_VERSION = 'SSQ-FIVE-ALGORITHM-V2.3-BLUE-RESEARCH'
RED_PICK_COUNT = 6
BLUE_PICK_COUNT = 1
PORTFOLIO_NAME = '五组合并（去重）'
ALGORITHMS = {
    'G1_近30期频率': '只看最近30期出现频率',
    'G2_近100期频率': '红球近100期频率；蓝球30期指数衰减',
    'G3_近300期频率': '只看最近300期出现频率',
    'G4_三窗口等权排名': '红球30/100/300排名；蓝球近60期频率',
    'G5_多窗口稳定性': '红球多窗口稳定性；蓝球近100期频率',
}

def load_data(path_or_buffer):
    if isinstance(path_or_buffer, pd.DataFrame):
        df = path_or_buffer.copy()
        df['issue'] = df['issue'].astype(str)
    else:
        df = pd.read_csv(path_or_buffer, dtype={'issue': str})
    required = ['issue', 'draw_date', *RED_COLS, 'blue']
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f'缺少必要字段：{missing}')
    df['draw_date'] = pd.to_datetime(df['draw_date'], errors='raise')
    for c in RED_COLS + ['blue']:
        df[c] = pd.to_numeric(df[c], errors='raise').astype(int)
    df = df.sort_values(['draw_date', 'issue']).reset_index(drop=True)
    if df['issue'].duplicated().any():
        raise ValueError('发现重复期号')
    for row in df.itertuples(index=False):
        reds = [getattr(row, c) for c in RED_COLS]
        if len(set(reds)) != 6 or min(reds) < 1 or max(reds) > 33:
            raise ValueError(f'{row.issue}期红球数据异常')
        if not 1 <= row.blue <= 16:
            raise ValueError(f'{row.issue}期蓝球数据异常')
    if len(df) < 300:
        raise ValueError('至少需要300期历史数据')
    return df

def _frequency(arr, n, window):
    x = arr[-window:]
    return np.bincount(x.ravel(), minlength=n+1)[1:].astype(float) / window

def _rank_pct(x):
    return pd.Series(x).rank(method='average', pct=True).to_numpy()

def _exp_frequency(arr, n, half_life=30):
    """Exponentially decay older draws; half_life is measured in draws."""
    x = arr[-max(half_life * 4, 60):]
    ages = np.arange(len(x) - 1, -1, -1, dtype=float)
    weights = np.power(0.5, ages / float(half_life))
    out = np.zeros(n, dtype=float)
    for row, weight in zip(x, weights):
        out[int(row[0]) - 1] += weight
    return out / weights.sum()

def score_all(history, red=True):
    arr = history[RED_COLS].to_numpy(dtype=int) if red else history[['blue']].to_numpy(dtype=int)
    n = 33 if red else 16
    f30, f100, f300 = (_frequency(arr, n, w) for w in (30, 100, 300))
    f60 = _frequency(arr, n, 60)
    if red:
        p30, p100, p300 = (_rank_pct(x) for x in (f30, f100, f300))
        rank30 = pd.Series(f30).rank(method='average', ascending=False).to_numpy()
        rank100 = pd.Series(f100).rank(method='average', ascending=False).to_numpy()
        rank300 = pd.Series(f300).rank(method='average', ascending=False).to_numpy()
        stable = np.mean([p30, p100, p300], axis=0) - 0.15*np.std([p30, p100, p300], axis=0)
        return {
            'G1_近30期频率': f30,
            'G2_近100期频率': f100,
            'G3_近300期频率': f300,
            'G4_三窗口等权排名': -np.mean([rank30, rank100, rank300], axis=0),
            'G5_多窗口稳定性': stable,
        }
    return {
        'G1_近30期频率': f30,
        'G2_近100期频率': _exp_frequency(arr, n, 30),
        'G3_近300期频率': f300,
        'G4_三窗口等权排名': f60,
        'G5_多窗口稳定性': f100,
    }

def select(scores, k):
    nums = np.arange(1, len(scores)+1)
    return nums[np.lexsort((nums, -np.asarray(scores)))[:k]]

def predict_five(history):
    red_scores = score_all(history, True)
    blue_scores = score_all(history, False)
    result = {}
    for name in ALGORITHMS:
        result[name] = {
            'red': [int(x) for x in select(red_scores[name], RED_PICK_COUNT)],
            'blue': [int(x) for x in select(blue_scores[name], BLUE_PICK_COUNT)],
            'red_scores': red_scores[name],
            'blue_scores': blue_scores[name],
        }
    return result

def coverage_counts(preds, kind):
    """Counts distinct groups containing each candidate, not ticket odds."""
    counts = {}
    for group in preds.values():
        for number in set(group[kind]):
            counts[number] = counts.get(number, 0) + 1
    return dict(sorted(counts.items()))

def run_backtest(df):
    reds = df[RED_COLS].to_numpy(dtype=int)
    blues = df['blue'].to_numpy(dtype=int)
    records = []
    for i in range(300, len(df)):
        groups = predict_five(df.iloc[:i])
        actual_red = set(reds[i].tolist())
        actual_blue = int(blues[i])
        issue, date = str(df.issue.iloc[i]), str(df.draw_date.iloc[i].date())
        def append(name, red, blue):
            records.append((i, issue, date, name, '红球', len(set(red)&actual_red), len(red), len(red)*6/33))
            records.append((i, issue, date, name, '蓝球', int(actual_blue in blue), len(blue), len(blue)/16))
        for name, picks in groups.items():
            append(name, picks['red'], picks['blue'])
        append(PORTFOLIO_NAME, set(coverage_counts(groups,'red')), set(coverage_counts(groups,'blue')))
    pred = pd.DataFrame(records, columns=['index','issue','date','algorithm','type','hits','covered_count','random_baseline'])
    windows = {
        '最近500期': (max(300, len(df)-500), len(df)),
        '最近1000期': (max(300, len(df)-1000), len(df)),
        '最近2000期': (max(300, len(df)-2000), len(df)),
        '最近3000期': (max(300, len(df)-3000), len(df)),
        '全部滚动测试期': (300, len(df)),
    }
    rows=[]
    for w,(a,b) in windows.items():
        for typ in ('红球','蓝球'):
            sub=pred[(pred['index']>=a)&(pred['index']<b)&(pred['type']==typ)]
            for name,g in sub.groupby('algorithm', sort=False):
                x=g.hits.to_numpy(dtype=float)
                rows.append({'窗口':w,'类别':typ,'算法':name,'测试期数':len(x),
                             '平均命中':float(x.mean()),
                             '至少命中1个比例':float((x>=1).mean()),
                             '命中3个及以上比例':float((x>=3).mean()) if typ=='红球' else np.nan,
                             '命中6个比例':float((x==6).mean()) if typ=='红球' else np.nan,
                             '平均覆盖号码数':float(g.covered_count.mean()),
                             '随机理论均值/率':float(g.random_baseline.mean())})
    return pred, pd.DataFrame(rows)

def create_outputs(df, out_dir):
    out=Path(out_dir); out.mkdir(parents=True,exist_ok=True)
    preds=predict_five(df)
    last=df.iloc[-1]
    latest={'version':MODEL_VERSION,'based_on_issue':str(last.issue),
            'based_on_date':str(last.draw_date.date()),'target_issue':'下一期',
            'algorithms':{k:{'red':[f'{x:02d}' for x in v['red']], 'blue':[f'{x:02d}' for x in v['blue']]} for k,v in preds.items()},
            'note':'每组独立计算；红球与蓝球分开；统计候选不代表实际中奖概率。'}
    (out/'latest-candidates.json').write_text(json.dumps(latest,ensure_ascii=False,indent=2),encoding='utf-8')
    back,metrics=run_backtest(df)
    back.to_csv(out/'rolling-backtest-predictions.csv',index=False,encoding='utf-8-sig')
    metrics.to_csv(out/'rolling-backtest-metrics.csv',index=False,encoding='utf-8-sig')
    return latest,back,metrics
