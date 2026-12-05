from pathlib import Path
import sys
import pandas as pd
import streamlit as st
import plotly.express as px

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from src.pipeline import REQUIRED, demo_data, clean_data, train, evaluate, profiles, insights

st.set_page_config(page_title="Real Estate Buyer Intelligence",page_icon="🏘️",layout="wide")
st.markdown("""<style>.block-container{padding-top:1.4rem}[data-testid="stMetric"]{background:white;border:1px solid #e5eaf2;padding:14px;border-radius:12px}section[data-testid="stSidebar"]{background:#f4f6fb}</style>""",unsafe_allow_html=True)
st.title("🏘️ Real Estate Buyer Intelligence")
st.caption("Machine Learning Based Buyer Segmentation & Investment Profiling | Unified Mentor × Parcl Co. Limited")
st.info("Demo mode uses synthetic sample records only. Upload the official project CSV in the sidebar to analyze real data. Original files are never overwritten.")

with st.sidebar:
    st.header("Dataset")
    upload=st.file_uploader("Upload official buyer CSV",type=["csv"])
    st.divider()
if upload is not None:
    try: raw=pd.read_csv(upload); source="Uploaded official dataset"
    except Exception as e: st.error(f"CSV error: {e}"); st.stop()
else:
    raw=demo_data(); source="Synthetic demo data"

raw.columns=[str(c).strip().lower() for c in raw.columns]
missing=[c for c in REQUIRED if c not in raw.columns]
if missing:
    st.error("Missing required PRD columns: "+", ".join(missing)); st.write("Required:",REQUIRED); st.stop()
df,log=clean_data(raw)
if df.empty: st.error("No usable records found."); st.stop()

with st.sidebar:
    st.header("Interactive filters")
    def multi(col):
        vals=sorted(df[col].astype(str).unique())
        return st.multiselect(col.replace("_"," ").title(),vals,default=vals)
    countries=multi("country"); regions=multi("region")
    purposes=multi("acquisition_purpose"); types=multi("client_type")
    st.divider()
    algo=st.selectbox("Clustering algorithm",["K-Means","Hierarchical"])
    k=st.slider("Number of clusters",2,8,4)

view=df[df.country.astype(str).isin(countries)&df.region.astype(str).isin(regions)&df.acquisition_purpose.astype(str).isin(purposes)&df.client_type.astype(str).isin(types)].copy()
if len(view)<max(10,k+1):
    st.warning(f"Only {len(view)} rows match. Widen filters to at least {max(10,k+1)} rows."); st.stop()
try: clustered,labels,model_info=train(view,k,algo)
except Exception as e: st.error(f"Model error: {e}"); st.stop()
clustered=clustered.copy(); clustered["segment"]=[f"Segment {x+1}" for x in labels]
st.caption(f"Source: **{source}** · {len(raw):,} original rows · {len(df):,} cleaned rows · {len(clustered):,} rows in current view")
a,b,c,d=st.columns(4)
a.metric("Buyers in view",f"{len(clustered):,}")
b.metric("Segments",clustered.segment.nunique())
c.metric("Investment purpose",(clustered.acquisition_purpose.str.lower()=="investment").sum())
loan=clustered.loan_applied.astype(str).str.lower().isin(["yes","true","1","y"]).mean()*100
d.metric("Loan application rate",f"{loan:.1f}%")

t1,t2,t3,t4,t5,t6=st.tabs(["Segmentation","Investor Behaviour","Geography","Segment Insights","Model Evaluation","Data Quality"])
with t1:
    st.subheader("Buyer Segmentation Overview")
    counts=clustered.segment.value_counts().rename_axis("segment").reset_index(name="buyers")
    x,y=st.columns(2)
    x.plotly_chart(px.pie(counts,names="segment",values="buyers",hole=.5,title="Buyer mix"),use_container_width=True)
    y.plotly_chart(px.bar(counts,x="segment",y="buyers",color="segment",text="buyers",title="Buyer count by segment"),use_container_width=True)
    st.plotly_chart(px.histogram(clustered,x="age",color="segment",barmode="overlay",title="Age distribution by segment"),use_container_width=True)
with t2:
    st.subheader("Investor Behaviour")
    x,y=st.columns(2)
    x.plotly_chart(px.histogram(clustered,x="acquisition_purpose",color="segment",barmode="group",title="Acquisition purpose"),use_container_width=True)
    y.plotly_chart(px.histogram(clustered,x="loan_applied",color="segment",barmode="group",title="Loan application behaviour"),use_container_width=True)
    st.plotly_chart(px.box(clustered,x="segment",y="satisfaction_score",color="segment",title="Satisfaction by segment"),use_container_width=True)
    ref=clustered.groupby(["referral_channel","segment"]).size().reset_index(name="buyers")
    st.plotly_chart(px.bar(ref,x="referral_channel",y="buyers",color="segment",barmode="group",title="Referral channel"),use_container_width=True)
with t3:
    st.subheader("Geographic Buyer Analysis")
    geo=clustered.groupby(["country","segment"]).size().reset_index(name="buyers")
    x,y=st.columns(2)
    x.plotly_chart(px.bar(geo,x="country",y="buyers",color="segment",barmode="stack",title="Buyer segments by country"),use_container_width=True)
    reg=clustered.groupby(["region","segment"]).size().reset_index(name="buyers")
    y.plotly_chart(px.bar(reg,x="region",y="buyers",color="segment",barmode="group",title="Buyer segments by region"),use_container_width=True)
    total=clustered.groupby("country").size().reset_index(name="buyers")
    try: st.plotly_chart(px.choropleth(total,locations="country",locationmode="country names",color="buyers",hover_name="country",title="Buyer distribution by country"),use_container_width=True)
    except Exception: st.info("Map not available for these country labels; see charts above.")
with t4:
    st.subheader("Segment Insights")
    p=profiles(clustered); st.dataframe(p,use_container_width=True,hide_index=True)
    for _,r in p.iterrows():
        with st.expander(f"{r['segment']} · {r['buyers']} buyers"):
            st.markdown(insights(clustered[clustered.segment==r["segment"]]))
    st.warning("The PRD suggests personas such as Global Investors, First-Time Buyers and Luxury Investors. The listed dataset fields do not include income, property value, unit count or first-time-buyer history, so these personas cannot be asserted as facts from this dataset.")
with t5:
    st.subheader("Model Evaluation")
    st.write(model_info)
    ev=evaluate(view)
    x,y=st.columns(2)
    x.plotly_chart(px.line(ev,x="k",y="inertia",markers=True,title="Elbow method"),use_container_width=True)
    y.plotly_chart(px.line(ev,x="k",y="silhouette",markers=True,title="Silhouette score"),use_container_width=True)
with t6:
    st.subheader("Data Quality")
    st.json(log)
    st.download_button("Download clustered data CSV",clustered.to_csv(index=False).encode(), "buyer_segments.csv","text/csv")
    st.download_button("Download cleaned data CSV",df.to_csv(index=False).encode(), "buyer_cleaned.csv","text/csv")
st.divider()
st.caption("Synthetic demo data is not real company data. Replace it with the official dataset before reporting or submission.")
