from pathlib import Path
import json, joblib, pandas as pd, numpy as np, streamlit as st
P=Path(__file__).parent
st.set_page_config(page_title='Ames Property Analytics',layout='wide')
@st.cache_resource
def load(): return joblib.load(P/'model.joblib')
@st.cache_data
def data(): return pd.read_csv(P/'train.csv'),json.loads((P/'metrics.json').read_text()),pd.read_csv(P/'importance.csv'),pd.read_csv(P/'predictions.csv')
df,m,imp,pred=data(); model=load(); features=imp.feature.tolist()
st.title('Ames Property Analytics'); st.caption('Historical residential sales | 2006–2010 | QM 389 • Yash Utturkar')
st.info('Research question: Which property characteristics have the strongest associations with residential sale prices? Historical estimates are not current market appraisals.')
a,b,c,d=st.tabs(['Price estimator','Value drivers','Market exploration','Model performance'])
with a:
 st.subheader('Estimate a historical sale price'); vals={}
 labels={'OverallQual':'Overall quality (1–10)','GrLivArea':'Living area (sq ft)','TotalBsmtSF':'Basement area (sq ft)','YearBuilt':'Year built','GarageCars':'Garage capacity','LotArea':'Lot area (sq ft)','FullBath':'Full bathrooms'}
 with st.form('property'):
  cols=st.columns(2)
  for i,(f,label) in enumerate(labels.items()):
   with cols[i%2]: vals[f]=st.number_input(label,int(df[f].min()),int(df[f].max()),int(df[f].median()),step=1)
  vals['Neighborhood']=st.selectbox('Neighborhood',sorted(df.Neighborhood.unique()),index=sorted(df.Neighborhood.unique()).index(df.Neighborhood.mode()[0])); submitted=st.form_submit_button('Estimate price')
 if submitted:
  value=model.predict(pd.DataFrame([vals]))[0]; st.metric('Estimated historical sale price',f'${value:,.0f}'); st.caption('Held-out mean absolute error: $18,189. This is not an individual prediction interval.')
with b:
 st.subheader('Predictive importance'); st.bar_chart(imp.set_index('feature').importance,horizontal=True); st.dataframe(imp.rename(columns={'importance':'MAE increase ($)','sd':'Shuffle SD ($)'}),hide_index=True); st.write('Higher values indicate greater model reliance. Correlated predictors can share importance; these are not causal effects.')
with c:
 st.subheader('Neighborhood comparisons'); st.dataframe(df.groupby('Neighborhood').SalePrice.agg(['count','median','mean']).sort_values('median',ascending=False)); st.bar_chart(df.groupby('Neighborhood').SalePrice.median()); st.subheader('Price distribution'); counts,edges=np.histogram(df.SalePrice,bins=20); st.bar_chart(pd.Series(counts,index=[f'${x:,.0f}' for x in edges[:-1]],name='Sales')); st.subheader('Predictor correlations'); st.dataframe(df[[f for f in features if f!='Neighborhood']+['SalePrice']].corr().round(2)); st.write(f"High-price IQR outliers: {m['outliers']}; threshold ${m['cutoff']:,.2f}. Retained as potentially legitimate sales.")
with d:
 st.subheader('Validation results'); st.dataframe(pd.DataFrame(m['results']).drop(columns='params'),hide_index=True); st.write('Selected by lowest five-fold training CV MAE:',m['best']); st.scatter_chart(pred,x='actual',y='predicted'); p=pred.assign(abs_error=(pred.actual-pred.predicted).abs()); st.subheader('Error by actual price band'); st.dataframe(p.groupby(pd.cut(p.actual,[0,150000,250000,350000,float('inf')]),observed=True).abs_error.agg(['count','mean'])); st.subheader('Error by neighborhood'); st.dataframe(p.groupby('Neighborhood').abs_error.agg(['count','mean'])); st.caption('Small subgroup counts limit reliability. The original midterm used this same holdout, so it is not a completely fresh external validation set.')
