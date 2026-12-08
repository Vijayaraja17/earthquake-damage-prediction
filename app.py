import streamlit as st
import pandas as pd
import joblib
from model import ROOT, predict

st.set_page_config(page_title='Earthquake Damage Prediction',page_icon='🏠',layout='wide')
st.title('Earthquake Damage Prediction')
st.caption('Data Science capstone | Vijayaraja S | Ordinal Gradient Boosting')
st.warning('Educational demo based on the 2015 Nepal earthquake. Not an earthquake forecast, safety assessment or emergency decision tool. Geographic generalization is poor.')
@st.cache_resource
def load():
    return joblib.load(ROOT/'damage_model.joblib')
if not (ROOT/'damage_model.joblib').exists():
    st.error('Model artifact missing. Run python train_model.py locally, then place damage_model.joblib alongside app.py.')
    st.stop()
b=load(); schema=b['schema']; geo=pd.DataFrame(b['geo'])
a,t,m=st.tabs(['Single building','Batch prediction','Model performance'])
with a:
    st.subheader('Building characteristics')
    st.caption('Start with a held-out dataset example. Category letters and geographic IDs are original anonymized dataset codes, not real-world location names.')
    sample=st.selectbox('Example building',range(len(b['examples'])),format_func=lambda i:f'Example {i+1}')
    row=b['examples'][sample].copy()
    keys=list(geo.columns); g=geo
    cols=st.columns(3)
    for i,k in enumerate(keys):
        options=sorted(g[k].unique().tolist()); default=row[k] if row[k] in options else options[0]
        row[k]=cols[i].selectbox(k,options,index=options.index(default),key=f'{sample}-{k}')
        g=g[g[k]==row[k]]
    with st.form(f'building-{sample}'):
        cols=st.columns(2); j=0
        for c,s in schema.items():
            if c in keys or s['kind']=='flag': continue
            label=c.replace('_',' ').capitalize(); col=cols[j%2]; j+=1
            if s['kind']=='category': row[c]=col.selectbox(label,s['options'],index=s['options'].index(row[c]))
            else: row[c]=col.number_input(label,min_value=s['min'],max_value=s['max'],value=int(row[c]),step=1,help='995 is a special encoded value with undocumented meaning.' if c=='age' else None)
        with st.expander('Construction materials and secondary uses',expanded=True):
            cols=st.columns(2)
            for j,(c,s) in enumerate((c,s) for c,s in schema.items() if s['kind']=='flag'):
                row[c]=int(cols[j%2].checkbox(c.removeprefix('has_').replace('_',' ').capitalize(),value=bool(row[c])))
        submitted=st.form_submit_button('Predict damage grade',type='primary')
    if submitted:
        try:
            r=predict(b,pd.DataFrame([row])).iloc[0]; grade=int(r.damage_grade)
            st.metric('Predicted damage grade',f'{grade} — '+['Low','Medium','Severe'][grade-1])
            st.bar_chart(pd.DataFrame({'Model probability':[r[f'grade_{i}_probability'] for i in [1,2,3]]},index=['Low','Medium','Severe']))
            st.caption('Model probabilities are not calibrated safety guarantees.')
        except ValueError as e: st.error(str(e))
with t:
    st.subheader('Batch prediction')
    st.download_button('Download example CSV',pd.DataFrame(b['examples']).to_csv(index=False),'example_buildings.csv','text/csv')
    f=st.file_uploader('Upload CSV with all original building features',type='csv')
    if f and st.button('Predict CSV'):
        try:
            df=pd.read_csv(f)
            if not 0<len(df)<=10000: raise ValueError('Upload 1–10,000 rows.')
            result=predict(b,df); st.dataframe(result); st.download_button('Download predictions',result.to_csv(index=False),'predictions.csv','text/csv')
        except (ValueError,TypeError) as e: st.error(str(e))
with m:
    st.subheader('Reported notebook evaluation')
    c=st.columns(3); c[0].metric('Random holdout micro-F1','75.05%'); c[1].metric('Unseen regions micro-F1','41.43%'); c[2].metric('Unseen regions severe recall','9.86%')
    st.bar_chart(pd.DataFrame({'Validation micro-F1':[.5689,.7421,.7462,.7465]},index=['Majority baseline','Logistic regression','Multiclass boosting','Ordinal boosting']))
    st.caption('Historical results from the supplied notebook; not a new evaluation of the deployed artifact.')
