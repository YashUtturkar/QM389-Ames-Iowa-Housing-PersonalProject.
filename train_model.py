import pandas as pd, numpy as np, joblib, json
from pathlib import Path
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance
P=Path(__file__).parent
df=pd.read_csv(P/'train.csv'); features=['OverallQual','GrLivArea','GarageCars','TotalBsmtSF','FullBath','YearBuilt','LotArea','Neighborhood']; X=df[features]; y=df.SalePrice
assert not X.isna().any().any()
Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42)
prep=ColumnTransformer([('num',StandardScaler(),features[:-1]),('cat',OneHotEncoder(handle_unknown='ignore'),['Neighborhood'])]); cv=KFold(5,shuffle=True,random_state=42)
results=[]; models={}
for name,est,grid in [('Linear Regression',LinearRegression(),{}),('Random Forest',RandomForestRegressor(n_estimators=100,random_state=42,n_jobs=1),{'regressor__randomforestregressor__max_depth':[None,12],'regressor__randomforestregressor__min_samples_leaf':[1,2,4]})]:
 for log in [False,True]:
  label=name+(' (log target)' if log else ' (raw target)'); model=TransformedTargetRegressor(regressor=make_pipeline(prep,est),func=np.log1p if log else None,inverse_func=np.expm1 if log else None)
  search=GridSearchCV(model,grid,scoring='neg_mean_absolute_error',cv=cv,n_jobs=2); search.fit(Xtr,ytr); models[label]=search.best_estimator_; results.append({'model':label,'cv_mae':-search.best_score_,'params':search.best_params_})
best=min(results,key=lambda r:r['cv_mae'])['model']
for r in results:
 pred=models[r['model']].predict(Xte); r.update(mae=mean_absolute_error(yte,pred),rmse=mean_squared_error(yte,pred)**.5,r2=r2_score(yte,pred))
m=models[best]; pred=m.predict(Xte); imp=permutation_importance(m,Xte,yte,scoring='neg_mean_absolute_error',n_repeats=20,random_state=42,n_jobs=2)
importance=pd.DataFrame({'feature':features,'importance':imp.importances_mean,'sd':imp.importances_std}).sort_values('importance',ascending=False)
q1,q3=y.quantile([.25,.75]); cutoff=q3+1.5*(q3-q1); out=df[y>cutoff]
metrics={'best':best,'results':results,'skew':y.skew(),'log_skew':np.log1p(y).skew(),'cutoff':cutoff,'outliers':len(out),'outlier_median_quality':out.OverallQual.median(),'outlier_median_area':out.GrLivArea.median(),'median_area':df.GrLivArea.median(),'median_quality':df.OverallQual.median()}
(P/'metrics.json').write_text(json.dumps(metrics,indent=2)); importance.to_csv(P/'importance.csv',index=False); pd.DataFrame({'actual':yte,'predicted':pred,'Neighborhood':Xte.Neighborhood}).to_csv(P/'predictions.csv',index=False); joblib.dump(m,P/'model.joblib'); print(metrics); print(importance)
