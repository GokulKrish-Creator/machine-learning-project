from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title="AutoSelect ML", page_icon="📈", layout="wide")
st.title("AutoSelect ML — Sales Prediction")
st.caption("Upload sales history, compare algorithms, and select the best model for this evaluation.")
with st.sidebar:
    file=st.file_uploader("Upload CSV or Excel", type=["csv","xlsx"])
    use_sample=st.checkbox("Use included sample dataset",value=file is None)
try:
    if file: df=pd.read_csv(file) if file.name.lower().endswith(".csv") else pd.read_excel(file); source=file.name
    elif use_sample: df=pd.read_csv(ROOT/"data"/"sample_sales.csv"); source="Included sample dataset"
    else: st.info("Upload a file or select the sample dataset."); st.stop()
except Exception as e:
    st.error(f"Could not read file: {e}"); st.stop()

ren={}
for c in df.columns:
 k=str(c).strip().lower().replace(" ","_")
 if k in ["date","order_date","sales_date","month","invoice_date"]: ren[c]="Date"
 elif k in ["sales","sales_value","revenue","total_sales","amount"]: ren[c]="Sales_Value"
 elif k in ["units_sold","quantity","qty","units","sales_qty"]: ren[c]="Units_Sold"
 elif k in ["product","product_name","item"]: ren[c]="Product"
 elif k in ["region","area","territory"]: ren[c]="Region"
df=df.rename(columns=ren)
st.subheader("1. Dataset")
a,b,c=st.columns(3); a.metric("Rows",f"{len(df):,}"); b.metric("Columns",len(df.columns)); c.metric("Source",source)
st.dataframe(df.head(10),use_container_width=True)
if "Date" not in df.columns: st.error("A date column is required (e.g. Date or Order_Date)."); st.stop()
targets=[x for x in ["Sales_Value","Units_Sold"] if x in df.columns]
if not targets: st.error("Add a numeric Sales_Value/Revenue/Amount or Units_Sold/Quantity column."); st.stop()
target=st.selectbox("What should the model predict?",targets,index=0)
level=st.radio("Forecast level",["Total monthly sales","By product and region"],horizontal=True)
df["Date"]=pd.to_datetime(df["Date"],errors="coerce"); df[target]=pd.to_numeric(df[target],errors="coerce")
df=df.dropna(subset=["Date",target])
if df.empty: st.error("No valid date and target values."); st.stop()
cat_cols=[]
if level=="By product and region":
 cat_cols=[x for x in ["Product","Region"] if x in df.columns]
 if not cat_cols: st.warning("Product/Region columns not found. Using total monthly sales."); level="Total monthly sales"
if level=="By product and region":
 monthly=df.groupby([pd.Grouper(key="Date",freq="MS")]+cat_cols,dropna=False)[target].sum().reset_index()
 monthly["Series_ID"]=monthly[cat_cols].astype(str).agg("|".join,axis=1)
else:
 monthly=df.groupby(pd.Grouper(key="Date",freq="MS"))[target].sum().reset_index()
 monthly["Series_ID"]="Total"
monthly=monthly.sort_values(["Series_ID","Date"]).reset_index(drop=True)
monthly["Month"]=monthly.Date.dt.month; monthly["Year"]=monthly.Date.dt.year
monthly["Time_Index"]=monthly.groupby("Series_ID").cumcount()
for lag in [1,2,3,12]:
 monthly[f"Lag_{lag}"]=monthly.groupby("Series_ID")[target].shift(lag)
monthly["Rolling_Mean_3"]=monthly.groupby("Series_ID")[target].transform(lambda s:s.shift(1).rolling(3,min_periods=2).mean())
md=monthly.dropna(subset=["Lag_1","Lag_2","Lag_3","Rolling_Mean_3"]).copy()
if md["Date"].nunique()<6: st.error("Not enough monthly history. Aim for at least 24 months for total monthly sales."); st.stop()
dates=sorted(md.Date.unique()); ntest=max(2,int(np.ceil(len(dates)*.2))); test_dates=set(dates[-ntest:])
train=md[~md.Date.isin(test_dates)].copy(); test=md[md.Date.isin(test_dates)].copy()
features=["Month","Year","Time_Index","Lag_1","Lag_2","Lag_3","Rolling_Mean_3"]
if level=="By product and region": features+=cat_cols
Xtr=pd.get_dummies(train[features],columns=cat_cols,dummy_na=True); Xte=pd.get_dummies(test[features],columns=cat_cols,dummy_na=True)
Xtr,Xte=Xtr.align(Xte,join="left",axis=1,fill_value=0)
ytr=train[target].to_numpy(); yte=test[target].to_numpy()
models={
 "Linear Regression":make_pipeline(StandardScaler(),LinearRegression()),
 "Random Forest":RandomForestRegressor(n_estimators=150,random_state=42,min_samples_leaf=2,n_jobs=-1),
 "Extra Trees":ExtraTreesRegressor(n_estimators=150,random_state=42,min_samples_leaf=2,n_jobs=-1),
 "Gradient Boosting":GradientBoostingRegressor(n_estimators=100,learning_rate=.05,max_depth=2,random_state=42),
 "Hist. Gradient Boosting":HistGradientBoostingRegressor(max_iter=120,learning_rate=.08,random_state=42)
}
try:
 from xgboost import XGBRegressor
 models["XGBoost"]=XGBRegressor(n_estimators=150,max_depth=3,learning_rate=.05,subsample=.9,colsample_bytree=.9,objective="reg:squarederror",random_state=42,n_jobs=2)
except Exception: pass
st.subheader("2. Model tournament")
st.write("All models use the same chronological holdout. The winning model is the one with the lowest MAE.")
if st.button("Run model tournament",type="primary"):
 scores=[]; preds={}
 baseline=test["Lag_1"].to_numpy()
 scores.append({"Algorithm":"Previous-month baseline","MAE":mean_absolute_error(yte,baseline),"RMSE":np.sqrt(mean_squared_error(yte,baseline)),"Why included":"Simple benchmark to beat"})
 preds["Previous-month baseline"]=baseline
 with st.spinner("Training and evaluating models..."):
  for name,model in models.items():
   model.fit(Xtr,ytr); p=np.maximum(0,model.predict(Xte)); preds[name]=p
   scores.append({"Algorithm":name,"MAE":mean_absolute_error(yte,p),"RMSE":np.sqrt(mean_squared_error(yte,p)),"Why included":{"Linear Regression":"Simple, interpretable trend baseline","Random Forest":"Learns nonlinear patterns using many trees","Extra Trees":"Tree ensemble with additional randomization","Gradient Boosting":"Sequentially corrects earlier model errors","Hist. Gradient Boosting":"Efficient boosted-tree model","XGBoost":"Regularized gradient boosting for tabular data"}[name]})
 scores=sorted(scores,key=lambda r:r["MAE"])
 st.session_state["scores"]=scores; st.session_state["preds"]={k:list(map(float,v)) for k,v in preds.items()}
 st.session_state["winner"]=scores[0]["Algorithm"]; st.session_state["test"]=test.reset_index(drop=True); st.session_state["actual"]=list(map(float,yte))
if "scores" in st.session_state:
 scores=st.session_state["scores"]; winner=st.session_state["winner"]
 table=pd.DataFrame(scores); table["MAE"]=table.MAE.round(2); table["RMSE"]=table.RMSE.round(2)
 st.dataframe(table,use_container_width=True,hide_index=True)
 st.success(f"Selected model: {winner} — lowest MAE on this holdout.")
 st.write("**Selection reason:** This model had the lowest MAE among tested candidates on the same held-out months. It is the best for this evaluation, not guaranteed to be best on all future data.")
 result=st.session_state["test"].copy(); result["Actual"]=st.session_state["actual"]; result["Predicted"]=st.session_state["preds"][winner]
 chart=result.groupby("Date")[["Actual","Predicted"]].sum() if level=="By product and region" else result.set_index("Date")[["Actual","Predicted"]]
 st.subheader("3. Actual vs predicted on historical test period"); st.line_chart(chart)
 with st.expander("Detailed predictions"): st.dataframe(result,use_container_width=True,hide_index=True)
 st.download_button("Download model comparison CSV",pd.DataFrame(scores).to_csv(index=False).encode(),"model_comparison.csv","text/csv")
 st.download_button("Download winning-model test predictions",result.to_csv(index=False).encode(),"winning_model_predictions.csv","text/csv")
 st.info("This version compares historical holdout predictions. Generating future-month forecasts is a separate next step; these test predictions are not future forecasts.")
st.caption("Educational project using synthetic sample data. Validate on real data before making business decisions.")
