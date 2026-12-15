from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

P = Path(__file__).parent
st.set_page_config(page_title='Ames Property Analytics', page_icon='🏠', layout='wide')
st.markdown('''<style>
[data-testid="stMetric"] {border:1px solid #cbd5e1;border-radius:10px;padding:14px;}
h1,h2,h3 {color:#087f83;} .stTabs [data-baseweb="tab"] {font-weight:600;}
</style>''', unsafe_allow_html=True)
@st.cache_resource
def load(): return joblib.load(P/'model.joblib')
@st.cache_data
def data():
    return pd.read_csv(P/'train.csv'), json.loads((P/'metrics.json').read_text()), pd.read_csv(P/'importance.csv'), pd.read_csv(P/'predictions.csv')
df,m,imp,pred=data(); model=load()
labels={'OverallQual':'Overall quality','GrLivArea':'Above-ground living area','TotalBsmtSF':'Basement area','YearBuilt':'Year built','GarageCars':'Garage capacity','LotArea':'Lot area','FullBath':'Full bathrooms','Neighborhood':'Neighborhood'}
units={'OverallQual':' (1–10)','GrLivArea':' (sq ft)','TotalBsmtSF':' (sq ft)','LotArea':' (sq ft)','GarageCars':' (cars)'}
best=next(r for r in m['results'] if r['model']==m['best'])
hoods=sorted(df.Neighborhood.unique())
def money(x): return f'${x:,.0f}'
def inputs(prefix):
    vals={}
    for f,label in labels.items():
        if f=='Neighborhood': vals[f]=st.selectbox(label,hoods,index=hoods.index(df.Neighborhood.mode()[0]),key=prefix+f)
        else: vals[f]=st.number_input(label+units.get(f,''),int(df[f].min()),int(df[f].max()),int(df[f].median()),step=1,key=prefix+f)
    return vals

def estimate(vals): return float(model.predict(pd.DataFrame([vals]))[0])

st.title('Ames Property Analytics')
st.caption('QM 389 • Yash Utturkar | Historical residential sales, 2006–2010')
st.info('Research question: Which property characteristics have the strongest associations with residential sale prices? All estimates refer to historical Ames sales, not current appraisals.')
a,b,c,d,e=st.tabs(['Executive overview','Price & comparison','Value drivers','Market exploration','Model performance'])
with a:
    cols=st.columns(4)
    for col,(name,value) in zip(cols,[('Historical sales',f'{len(df):,}'),('Median sale price',money(df.SalePrice.median())),('Test R²',f"{best['r2']:.1%}"),('Test MAE',money(best['mae']))]): col.metric(name,value)
    st.subheader('Executive findings')
    st.write('Overall quality and above-ground living area are the strongest predictive drivers. Basement area and year built provide additional information. Use the comparison tool to explore model-based scenarios and the market tab to contextualize estimates.')
    st.write('**Decision benchmark:** proposed $20,000 MAE target; held-out MAE meets it, but cross-validation MAE is slightly higher. This is a project benchmark, not an industry standard.')
    st.caption('For agents, buyers and investors: use as a screening and comparison aid, not as a substitute for an appraisal.')
with b:
    st.subheader('Compare two property scenarios')
    st.write('Adjust either property to explore how the trained model responds. Change one input at a time to isolate a model-based scenario.')
    left,right=st.columns(2)
    with left:
        st.markdown('#### Property A'); va=inputs('a_'); pa=estimate(va); st.metric('Estimated historical price A',money(pa))
    with right:
        st.markdown('#### Property B'); vb=inputs('b_'); pb=estimate(vb); st.metric('Estimated historical price B',money(pb))
    st.metric('Difference (B − A)',money(pb-pa),f'{(pb-pa)/pa:.1%}' if pa else None,delta_color='off')
    st.caption(f"Held-out MAE: {money(best['mae'])}. This is an average error, not an individual prediction interval. Scenario differences are not causal renovation returns; unusual combinations may be unreliable.")
    report=pd.DataFrame([{'Scenario':'A',**va,'Estimated historical price':round(pa,2)},{'Scenario':'B',**vb,'Estimated historical price':round(pb,2)}]).rename(columns=labels)
    report['Model test MAE']=round(best['mae'],2); report['Scope']='Ames 2006–2010; not a current appraisal or causal estimate'
    st.download_button('Download comparison summary (CSV)',report.to_csv(index=False),'property_comparison.csv','text/csv')
with c:
    st.subheader('What drives predicted prices?')
    ranked=imp.assign(Characteristic=imp.feature.map(labels)).sort_values('importance',ascending=False)
    st.bar_chart(ranked,x='Characteristic',y='importance',horizontal=True,color='#087f83')
    st.dataframe(ranked[['Characteristic','importance','sd']].rename(columns={'importance':'MAE increase ($)','sd':'Shuffle SD ($)'}).round(0),hide_index=True)
    st.write('**Interpretation:** shuffling overall quality increases prediction error most, followed by living area. Prioritize reliable measurements of these attributes when comparing homes.')
    st.caption('Shuffle SD measures variability across permutation repeats, not a confidence interval. Correlated predictors may share importance; rankings are conditional on the selected model and features, not causal effects.')
with d:
    st.subheader('Explore historical neighborhoods')
    selected=st.multiselect('Filter neighborhoods (empty = all)',hoods)
    subset=df[df.Neighborhood.isin(selected)] if selected else df
    cols=st.columns(3); cols[0].metric('Sales',len(subset)); cols[1].metric('Median price',money(subset.SalePrice.median())); cols[2].metric('Median quality',f'{subset.OverallQual.median():g}/10')
    summary=subset.groupby('Neighborhood').agg(Sales=('SalePrice','size'),Median_price=('SalePrice','median'),Mean_price=('SalePrice','mean'),Median_quality=('OverallQual','median'),Median_living_area=('GrLivArea','median')).sort_values('Median_price',ascending=False)
    st.bar_chart(summary.Median_price,color='#087f83'); st.dataframe(summary.round(1))
    st.caption('Neighborhood codes are from the original dataset. Differences are descriptive and may reflect property mix and small samples.')
    st.subheader('Price distribution'); counts,edges=np.histogram(subset.SalePrice,bins=20,range=(df.SalePrice.min(),df.SalePrice.max())); st.bar_chart(pd.Series(counts,index=[money(x) for x in edges[:-1]],name='Sales'))
    st.subheader('Predictor correlations — full dataset'); st.dataframe(df[[f for f in labels if f!='Neighborhood']+['SalePrice']].corr().rename(index=labels,columns=labels).round(2))
    st.write(f"Full dataset: price skewness {m['skew']:.2f}; log-price skewness {m['log_skew']:.2f}. {m['outliers']} high-price IQR outliers above {money(m['cutoff'])} were retained as potentially legitimate sales.")
with e:
    st.subheader('Validation and model selection')
    st.dataframe(pd.DataFrame(m['results']).drop(columns='params').rename(columns={'model':'Model','cv_mae':'CV MAE ($)','mae':'Test MAE ($)','rmse':'Test RMSE ($)','r2':'Test R²'}).round(3),hide_index=True)
    st.write('Selected by lowest five-fold training CV MAE: **'+m['best']+'**. Test MAE measures typical absolute error; RMSE penalizes large errors; R² measures explained variation.')
    st.scatter_chart(pred,x='actual',y='predicted',color='#087f83')
    p=pred.assign(abs_error=(pred.actual-pred.predicted).abs())
    st.subheader('Error by actual price band'); bands=p.groupby(pd.cut(p.actual,[0,150000,250000,350000,float('inf')]),observed=True).abs_error.agg(['count','mean']); bands.index=bands.index.astype(str); st.dataframe(bands.rename(columns={'count':'Sales','mean':'MAE ($)'}).round(0))
    st.subheader('Error by neighborhood'); st.dataframe(p.groupby('Neighborhood').abs_error.agg(['count','mean']).rename(columns={'count':'Sales','mean':'MAE ($)'}).round(0))
    st.caption('Small subgroup counts limit reliability. The midterm used this same holdout, so it is not fresh external validation. Historical single-city data cannot establish current market accuracy.')
