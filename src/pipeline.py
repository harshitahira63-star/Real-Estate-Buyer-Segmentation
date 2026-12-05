import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.cluster import KMeans,AgglomerativeClustering
from sklearn.metrics import silhouette_score

REQUIRED=["client_id","client_type","gender","country","region","date_of_birth","acquisition_purpose","loan_applied","referral_channel","satisfaction_score"]
CAT=["client_type","gender","country","region","acquisition_purpose","loan_applied","referral_channel"]
NUM=["age","satisfaction_score"]

def demo_data(n=650,seed=42):
    """Clearly synthetic records for testing the interface; not company/customer data."""
    r=np.random.default_rng(seed)
    country=r.choice(["United States","Canada","United Kingdom","India","Singapore","Australia"],n)
    region=[]
    opts={"United States":["North America","West","East"],"Canada":["North America","Ontario"],"United Kingdom":["Europe","England"],"India":["Asia","North","South"],"Singapore":["Asia","Southeast Asia"],"Australia":["Oceania","Victoria"]}
    for c in country: region.append(r.choice(opts[c]))
    years=r.integers(1950,2004,n); months=r.integers(1,13,n); days=r.integers(1,28,n)
    return pd.DataFrame({"client_id":[f"DEMO-{i:05}" for i in range(n)],"client_type":r.choice(["Individual","Corporate"],n,p=[.86,.14]),
    "gender":r.choice(["Female","Male","Other","Prefer not to say"],n),"country":country,"region":region,
    "date_of_birth":[f"{y}-{m:02}-{d:02}" for y,m,d in zip(years,months,days)],
    "acquisition_purpose":r.choice(["Investment","Personal use"],n),"loan_applied":r.choice(["Yes","No"],n,p=[.43,.57]),
    "referral_channel":r.choice(["Website","Referral","Broker","Social Media","Advertisement"],n),
    "satisfaction_score":np.clip(r.normal(7.2,1.5,n),1,10).round(1)})

def clean_data(raw):
    d=raw.copy(); original=len(d)
    for c in CAT: d[c]=d[c].astype("string").str.strip().replace({"":pd.NA,"nan":pd.NA,"None":pd.NA})
    d["date_of_birth"]=pd.to_datetime(d["date_of_birth"],errors="coerce")
    d["satisfaction_score"]=pd.to_numeric(d["satisfaction_score"],errors="coerce")
    before=len(d); d=d.drop_duplicates("client_id",keep="first"); dup=before-len(d)
    d["age"]=((pd.Timestamp.today().normalize()-d.date_of_birth).dt.days/365.2425).round().clip(18,100)
    missing=int(d[REQUIRED].isna().sum().sum())
    d["age"]=d.age.fillna(d.age.median() if d.age.notna().any() else 40)
    d["satisfaction_score"]=d.satisfaction_score.fillna(d.satisfaction_score.median() if d.satisfaction_score.notna().any() else 5)
    for c in CAT: d[c]=d[c].fillna("Unknown").astype(str)
    d=d.dropna(subset=["client_id"]).reset_index(drop=True)
    return d,{"original_rows":original,"duplicate_client_ids_removed":dup,"missing_required_cells_before_imputation":missing,"clean_rows":len(d),"categorical_missing":"Unknown","numeric_missing":"Median","age":"Derived from date_of_birth; original date retained"}

def transformer():
    return ColumnTransformer([("numeric",StandardScaler(),NUM),("categorical",OneHotEncoder(handle_unknown="ignore"),CAT)])

def train(df,k,algorithm):
    X=transformer().fit_transform(df[NUM+CAT])
    if algorithm=="K-Means":
        model=KMeans(n_clusters=k,random_state=42,n_init=10); labels=model.fit_predict(X)
        info={"Algorithm":"K-Means","Clusters":k,"Inertia":round(float(model.inertia_),3),"Records":len(df)}
        return df.copy(),labels,info
    work=df.sample(min(len(df),3000),random_state=42).copy() if len(df)>3000 else df.copy()
    X=transformer().fit_transform(work[NUM+CAT])
    model=AgglomerativeClustering(n_clusters=k,linkage="ward")
    labels=model.fit_predict(X.toarray() if hasattr(X,"toarray") else X)
    return work,labels,{"Algorithm":"Hierarchical / Agglomerative","Clusters":k,"Linkage":"Ward","Records":len(work),"Note":"Capped at 3,000 records for performance."}

def evaluate(df):
    X=transformer().fit_transform(df[NUM+CAT])
    if hasattr(X,"toarray"): X=X.toarray()
    if len(X)>2000: X=X[np.random.default_rng(42).choice(len(X),2000,replace=False)]
    rows=[]
    for k in range(2,min(9,len(X))):
        m=KMeans(n_clusters=k,random_state=42,n_init=10).fit(X)
        rows.append({"k":k,"inertia":m.inertia_,"silhouette":silhouette_score(X,m.labels_,sample_size=min(1200,len(X)),random_state=42)})
    return pd.DataFrame(rows)

def profiles(df):
    out=[]
    for seg,g in df.groupby("segment"):
        out.append({"segment":seg,"buyers":len(g),"avg_age":round(g.age.mean(),1),"avg_satisfaction":round(g.satisfaction_score.mean(),2),
        "common_client_type":g.client_type.mode().iat[0],"common_purpose":g.acquisition_purpose.mode().iat[0],
        "top_country":g.country.mode().iat[0],"loan_rate_%":round(g.loan_applied.astype(str).str.lower().isin(["yes","true","1","y"]).mean()*100,1)})
    return pd.DataFrame(out)

def insights(g):
    loan=g.loan_applied.astype(str).str.lower().isin(["yes","true","1","y"]).mean()*100
    return (f"Most common purpose: **{g.acquisition_purpose.mode().iat[0]}**. Most common client type: **{g.client_type.mode().iat[0]}**. "
    f"Most represented country: **{g.country.mode().iat[0]}**. Loan application rate: **{loan:.1f}%**. "
    f"Average age: **{g.age.mean():.1f}** years; average satisfaction: **{g.satisfaction_score.mean():.2f}**.")
