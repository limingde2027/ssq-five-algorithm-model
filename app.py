from pathlib import Path
import json
import sqlite3
import pandas as pd
import streamlit as st
import plotly.express as px
from model import load_data, predict_five, run_backtest, ALGORITHMS, RED_COLS, MODEL_VERSION, PORTFOLIO_NAME, coverage_counts

ROOT=Path(__file__).parent
DATA=ROOT/'data'/'ssq-history.csv'
DB=ROOT/'data'/'ssq-history.sqlite'
STATUS=ROOT/'data'/'sync-status.json'
st.set_page_config(page_title='双色球五算法独立模型 V2.3蓝球优化版',page_icon='🎯',layout='wide')
st.title('🎯 双色球五算法独立模型 V2.3蓝球优化版')
st.caption('红球每组6码 · 蓝球每组1码 · 五种算法独立预测 · 独立滚动回测')

@st.cache_data(show_spinner=False)
def read_default(csv_mtime, db_mtime):
    # SQLite is the primary runtime database; CSV is retained as a recovery fallback.
    if DB.exists():
        with sqlite3.connect(DB) as con:
            raw = pd.read_sql_query(
                "SELECT issue, draw_date, red_01, red_02, red_03, red_04, red_05, red_06, blue FROM draws WHERE verified=1 ORDER BY draw_date, issue",
                con
            )
        if not raw.empty:
            return load_data(raw)
    if DATA.exists():
        return load_data(DATA)
    raise FileNotFoundError('未找到 data/ssq-history.sqlite 或 data/ssq-history.csv。')

with st.sidebar:
    st.header('历史数据')
    uploaded=st.file_uploader('导入更新后的标准CSV',type=['csv'])
    if uploaded:
        try:
            df=load_data(uploaded)
            st.success(f'已载入 {len(df):,} 期（仅本次会话）')
        except Exception as e:
            st.error(str(e))
            st.stop()
    else:
        try:
            df=read_default(DATA.stat().st_mtime if DATA.exists() else 0, DB.stat().st_mtime if DB.exists() else 0)
        except Exception as e:
            st.error(str(e))
            st.info('数据字段：issue, draw_date, red_01..red_06, blue')
            st.stop()
    st.metric('历史期数',f'{len(df):,}')
    st.metric('最新期号',str(df.iloc[-1].issue))
    st.caption(str(df.iloc[-1].draw_date.date()))
    if STATUS.exists():
        try:
            sync=json.loads(STATUS.read_text(encoding='utf-8'))
            st.divider()
            st.subheader('自动开奖数据库（SQLite优先）')
            st.success('双来源核对正常' if sync.get('status')=='ok' else '数据同步待检查')
            st.caption(f"主来源：{sync.get('primary_source','上海福彩')}")
            st.caption(f"辅助来源：{sync.get('secondary_source','新浪彩票')}")
            st.caption(f"最近检查：{sync.get('checked_at_utc','尚无记录')}")
            st.caption(f"最近新增：{sync.get('new_records_added',0)} 期")
            st.caption(f"运行读取：{'SQLite正式数据库' if DB.exists() else 'CSV备用数据'}")
        except Exception:
            st.warning('同步状态文件暂时无法读取')
    else:
        st.info('自动更新任务首次运行后，将显示双来源核对状态。')

preds=predict_five(df)
t1,t2,t3,t4=st.tabs(['🎯 五组最新预测','📊 独立回测','🔎 覆盖与交集','📁 历史数据'])
with t1:
    st.subheader('五组独立算法预测')
    st.caption(f"根据 {df.iloc[-1].issue} 期（{df.iloc[-1].draw_date.date()}）之前的数据计算")
    cards=st.columns(2)
    for i,(name,desc) in enumerate(ALGORITHMS.items()):
        p=preds[name]
        with cards[i%2]:
            with st.container(border=True):
                st.markdown(f'**{name}**')
                st.caption(desc)
                for kind,label,color in [('red','红球6码','#b91c1c'),('blue','蓝球1码','#1d4ed8')]:
                    cells=''.join(f'<span style="display:inline-block;border:1px solid {color};color:{color};font-weight:bold;padding:8px;margin:3px;border-radius:4px">{x:02d}</span>' for x in sorted(p[kind]))
                    st.markdown(f'<b style="color:{color}">{label}</b><br>{cells}',unsafe_allow_html=True)
    st.subheader('五组合并去重覆盖')
    for kind,label,total in [('red','红球',33),('blue','蓝球',16)]:
        counts=coverage_counts(preds,kind)
        st.write(f'{label}：{sum(counts.values())}个号码位，去重 {len(counts)}/{total}（{len(counts)/total:.2%}）')
        st.write('各号码出现组数：'+'、'.join(f'{n:02d}（{k}组）' for n,k in counts.items()))
    export={'version':MODEL_VERSION,'based_on_issue':str(df.iloc[-1].issue),'algorithms':{k:{'red':v['red'],'blue':v['blue']} for k,v in preds.items()}}
    st.download_button('下载五组预测结果JSON',json.dumps(export,ensure_ascii=False,indent=2),file_name='ssq-five-groups-latest.json')
    st.warning('彩票开奖结果具有随机性。历史频率、排名和回测不能保证未来中奖，也不代表单个号码的真实中奖概率。')
with t2:
    st.subheader('严格时间顺序滚动回测')
    st.caption('每次预测只读取目标期之前的历史；前300期作为初始训练窗口，不计入测试成绩。')
    with st.spinner('正在计算回测，请稍候…'):
        back,metrics=run_backtest(df)
    win=st.selectbox('测试窗口',metrics['窗口'].drop_duplicates().tolist(),index=0)
    typ=st.radio('号码类别',['红球','蓝球'],horizontal=True)
    scoped=metrics[(metrics['窗口']==win)&(metrics['类别']==typ)]
    sub=scoped[scoped['算法']!=PORTFOLIO_NAME].sort_values('平均命中',ascending=False)
    combined=scoped[scoped['算法']==PORTFOLIO_NAME]
    st.dataframe(sub[['算法','测试期数','平均命中','至少命中1个比例','命中3个及以上比例','命中6个比例','随机理论均值/率']],hide_index=True,use_container_width=True)
    fig=px.bar(sub,x='算法',y='平均命中',title=f'{win} · {typ}五算法对比')
    fig.add_hline(y=36/33 if typ=='红球' else 1/16,line_dash='dash',annotation_text='随机理论基准')
    st.plotly_chart(fig,use_container_width=True)
    st.subheader('五组合并覆盖独立统计')
    st.dataframe(combined[['算法','测试期数','平均覆盖号码数','平均命中','随机理论均值/率']],hide_index=True,use_container_width=True)
    st.caption('合并随机基准按每期实际去重数计算，并非完整一注中奖概率。')
    st.caption('回测成绩是历史样本表现；比较多个算法会产生选择偏差，不能仅凭某个窗口领先就认定存在稳定优势。')
    st.download_button('下载本次滚动回测明细CSV',back.to_csv(index=False).encode('utf-8-sig'),file_name='ssq-rolling-backtest.csv')
with t3:
    st.subheader('五组预测覆盖与交集')
    for kind,label in [('red','红球'),('blue','蓝球')]:
        allnums=[n for p in preds.values() for n in p[kind]]
        unique=sorted(set(allnums)); total=33 if kind=='red' else 16
        st.markdown(f'### {label}')
        a,b,c=st.columns(3)
        a.metric('原始号码位',len(allnums))
        b.metric('去重不同号码',f'{len(unique)} / {total}')
        c.metric('号码覆盖率',f'{len(unique)/total:.2%}')
        st.write('覆盖号码：'+'、'.join(f'{n:02d}' for n in unique))
        counts=coverage_counts(preds,kind)
        st.dataframe(pd.DataFrame([{'号码':f'{n:02d}','出现组数':k} for n,k in counts.items()]),hide_index=True,use_container_width=True)
        missing=sorted(set(range(1,total+1))-set(unique))
        st.write('未覆盖号码：'+'、'.join(f'{n:02d}' for n in missing))
        rows=[]
        names=list(ALGORITHMS)
        for i in range(len(names)):
            for j in range(i+1,len(names)):
                inter=sorted(set(preds[names[i]][kind])&set(preds[names[j]][kind]))
                rows.append({'算法组合':f'{names[i]} × {names[j]}','交集数量':len(inter),'重复号码':'、'.join(f'{n:02d}' for n in inter)})
        st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
with t4:
    st.subheader('历史开奖数据')
    st.write(f"共 {len(df):,} 期；日期范围：{df.draw_date.min().date()} 至 {df.draw_date.max().date()}")
    st.dataframe(df.tail(30).sort_values('draw_date',ascending=False),hide_index=True,use_container_width=True)
    st.download_button('下载当前历史CSV',df.to_csv(index=False).encode('utf-8-sig'),file_name='ssq-history.csv')
st.divider()
st.caption('SSQ 五算法独立模型 V2.3蓝球优化版 · 统计研究用途，不提供中奖保证。')
