from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import config as C
import models as M
st.set_page_config(page_title=C.APP_NAME,page_icon='📊',layout='wide',initial_sidebar_state='expanded')
css=Path(__file__).with_name('styles.css').read_text()
st.markdown(f'<style>:root{{--bg:{C.BACKGROUND};--navy:{C.NAVY};--font:{C.FONT};}}{css}</style>',unsafe_allow_html=True)
# CUSTOMIZE HERE — navigation and copywriting
# CUSTOMIZE HERE — sidebar icons and labels
icons = ['▦', '▤', '⚙', '↔', '◈', '◇']
if 'nav_index' not in st.session_state:
    st.session_state.nav_index = 0
with st.sidebar:
    st.markdown(f'<div class="brand"><strong>{C.APP_NAME}</strong><small>{C.TAGLINE}</small></div>', unsafe_allow_html=True)
    for i, label in enumerate(C.MENU):
        if st.button(f'{icons[i]}   {label}', key=f'nav_{i}', use_container_width=True, type='primary' if st.session_state.nav_index == i else 'secondary'):
            st.session_state.nav_index = i
            st.rerun()
    st.divider()
page = C.MENU[st.session_state.nav_index]
st.markdown(f'<div class="topbar">WORKSPACE / {page.upper()} <span>MLFCP · RESEARCH</span></div>', unsafe_allow_html=True)
def money(x):return f'{x:,.2f}'
def hero(title,desc):
    st.markdown(f'<div class="hero"><div class="eyebrow">{C.APP_NAME} / RESEARCH WORKSPACE</div><h1>{title}</h1><div>{desc}</div></div>',unsafe_allow_html=True)
def chart(fig):
    fig.update_layout(template='plotly_white',font_family=C.FONT,margin=dict(l=15,r=15,t=25,b=15),height=300,colorway=[C.PRIMARY,C.TEAL,C.AMBER,C.RED],paper_bgcolor='white',plot_bgcolor='white')
    st.plotly_chart(fig,use_container_width=True)
def table(df,key):
    st.dataframe(df,use_container_width=True,hide_index=True)
    st.download_button('Export CSV',df.to_csv(index=False).encode(),f'{key}.csv',key=key)
@st.cache_data(show_spinner=False)
def det(resource=None,factor=1.,cm=1.,fc=1.):return M.solve(resource,factor,cm,fc)
def production(x):
    return pd.DataFrame({'Produk':M.products,'Produksi':x[:12],'Aktif':np.rint(x[12:24]).astype(int)})
def show_det(r):
    cols=st.columns(4); cols[0].metric('TCM IV',money(r['z']));cols[1].metric('Operating income',money(r['z']-50000));cols[2].metric('Produksi',f"{sum(r['x'][:12]):,.2f}");cols[3].metric('Produk aktif',int(sum(r['x'][12:24].round())))
    a,b=st.columns(2)
    with a:
        st.subheader('Production plan'); chart(px.bar(production(r['x']),x='Produk',y='Produksi',color_discrete_sequence=[C.PRIMARY]))
    with b:
        st.subheader('Contribution margin waterfall');chart(go.Figure(go.Waterfall(x=['CM I','FC produk','FC kelompok','FC divisi','TCM IV'],measure=['absolute','relative','relative','relative','total'],y=[r['cm'],*[-v for v in r['fc']],0])))
    st.subheader('Resource utilization');v=r['validation'].iloc[:13].copy();v['Utilisasi (%)']=100*v.LHS/v.RHS
    chart(px.bar(v,y='Kendala',x='Utilisasi (%)',orientation='h',color='Utilisasi (%)',color_continuous_scale=['#93C5FD',C.PRIMARY,C.RED]))
    st.info('Kapasitas penuh: '+', '.join(v.loc[v.Slack.abs()<1e-5,'Kendala']) if (v.Slack.abs()<1e-5).any() else 'Tidak ada kapasitas penuh.')
    with st.expander('Validasi seluruh baris kendala dan aktivasi'):
        st.write(f"{r['validation'].Feasible.sum()}/62 baris terpenuhi")
        table(r['validation'],'validation');table(production(r['x']),'production')
        st.write('Kelompok aktif:',r['x'][24:29].round().tolist(),'Divisi aktif:',r['x'][29:].round().tolist())
@st.cache_data(show_spinner=False)
def sensitivity():
    base=det()['z'];rows=[]
    for i,name in enumerate(M.names[:13]+['Contribution margin','Fixed charge']):
        for pct in [-10,-5,0,5,10]:
            f=1+pct/100
            r=det(i,f) if i<13 else det(cm=f) if i==13 else det(fc=f)
            rows.append([name,pct,r['z'],100*(r['z']-base)/abs(base),'Kapasitas' if i<13 else 'Objektif'])
    return pd.DataFrame(rows,columns=['Parameter','Perubahan (%)','TCM IV','Dampak (%)','Jenis'])
@st.cache_data(show_spinner=False)
def stochastic_run(sell,buy,n,seed):
    import stochastic as S
    sp=tuple(S.sell_base*f for f in S.selling_factor_map[sell]);bp=tuple(S.purchase_base*f for f in S.purchase_factor_map[buy]);margin=np.mean(sp,axis=0)-S.variable_cost_per_unit(np.mean(bp,axis=0));r=S.solve_mlfcp(margin)
    if r['status']!='Optimal':raise RuntimeError(r['status'])
    selling,purchasing=S.sample_market_costs(n,seed,sp,bp)
    fc=S.fixed_product@r['y']+S.fixed_group@r['z']+S.fixed_division@r['w'];z=(selling-S.variable_cost_matrix(purchasing))@r['x']-fc
    corr=pd.DataFrame(np.column_stack([selling,purchasing,z]),columns=M.products+list('BCDEF')+['TCM IV']).corr()['TCM IV'].drop('TCM IV')
    return r['objective'],r['x'],z,corr
@st.cache_data(show_spinner=False)
def scenario_grid():
    import stochastic as S
    rows=[]
    for a in ['normal','pessimistic','optimistic']:
        for b in ['normal','pessimistic','optimistic']:
            margin=S.sell_base*S.selling_factor_map[a].mean()-S.variable_cost_per_unit(S.purchase_base*S.purchase_factor_map[b].mean());r=S.solve_mlfcp(margin)
            rows.append([a,b,r['objective'],r['status']])
    return pd.DataFrame(rows,columns=['Selling','Purchase','Expected TCM IV','Status'])
@st.cache_data(show_spinner=False)
def robust_run(alpha,n):
    import robust as R
    train=R.sample_preassembly_times(np.random.default_rng(20261211),2000)[:n];val=R.sample_preassembly_times(np.random.default_rng(20261210),50000)
    r=R.solve_saa_var(alpha,train)
    if r['status']!='Optimal':raise RuntimeError('Solver belum membuktikan optimalitas dalam batas waktu.')
    return R.validate_solution(r,val),r['x'],val@r['x'][:7]
def main():
    if page==C.MENU[0]:
        hero('Production Performance','Executive overview • 12 products • 5 groups • 2 divisions')
        r=det();base=float(M.coeff@M.initial)
        v=r['validation'].iloc[:13].copy();v['Utilisasi (%)']=100*v.LHS/v.RHS
        a,b,c=st.columns([1.2,1.4,0.85])
        with a:
            with st.container(border=True):
                st.markdown('**Contribution margin**')
                fig=go.Figure(go.Pie(labels=['TCM IV','Fixed charges'],values=[r['z'],sum(r['fc'])],hole=.72,marker_colors=[C.NAVY,C.TEAL],textinfo='none'))
                fig.add_annotation(text=f'{r["z"]:,.0f}',showarrow=False,font_size=20)
                fig.update_layout(showlegend=False)
                chart(fig)
                st.caption('TCM IV / total CM I')
        with b:
            with st.container(border=True):
                st.markdown('**Resource utilization**')
                chart(px.bar(v.sort_values('Utilisasi (%)'),y='Kendala',x='Utilisasi (%)',orientation='h',color_discrete_sequence=[C.TEAL]))
        with c:
            st.metric('Improvement',f"{100*(r['z']-base)/base:.2f}%")
            st.metric('Active products',f"{int(sum(r['x'][12:24].round()))} / 12")
        a,b=st.columns([2,1])
        with a:
            with st.container(border=True):
                st.markdown('**Production allocation**')
                chart(px.bar(production(r['x']),x='Produk',y='Produksi',color_discrete_sequence=[C.NAVY]))
        with b:
            with st.container(border=True):
                st.markdown('**Initial vs optimized**')
                chart(px.bar(x=['Initial','Optimized'],y=[base,r['z']],labels={'x':'Solusi','y':'TCM IV'},color_discrete_sequence=[C.TEAL]))
        a,b,c=st.columns(3)
        a.metric('Operating income',money(r['z']-50000));b.metric('Total production',f"{sum(r['x'][:12]):,.0f}");c.metric('Constraints satisfied',f"{r['validation'].Feasible.sum()} / 62")
        st.info('Kapasitas penuh: '+', '.join(v.loc[v.Slack.abs()<1e-5,'Kendala']) if (v.Slack.abs()<1e-5).any() else 'Tidak ada kapasitas penuh.')
        with st.expander('Detailed results and validation'):
            show_det(r)
    elif page==C.MENU[1]:
        hero('Data Explorer','Explore the original research parameters.')
        import stochastic as S
        a,b,c=st.tabs(['Produk','Sumber daya','Workbook'])
        with a:
            d=pd.DataFrame({'Produk':M.products,'Kelompok':['G1']*2+['G2']*3+['G3']*2+['G4']*3+['G5']*2,'Divisi':['D1']*7+['D2']*5,'Harga jual':S.sell_base,'Biaya variabel':S.variable_cost_per_unit(S.purchase_base),'CM':M.coeff[:12],'FC':-M.coeff[12:24]});f=st.multiselect('Divisi',['D1','D2'],default=['D1','D2']);table(d[d.Divisi.isin(f)],'products')
        with b:table(pd.DataFrame(M.A[:13,:12],columns=M.products).assign(Kendala=M.names[:13],Kapasitas=M.rhs[:13]),'resources')
        with c:
            file=st.selectbox('Workbook',sorted(M.DATA.glob('*.xlsx')),format_func=lambda p:p.name);sheet=st.selectbox('Sheet',pd.ExcelFile(file).sheet_names);st.dataframe(pd.read_excel(file,sheet_name=sheet,header=None));st.download_button('Download workbook',file.read_bytes(),file.name)
        st.latex(r'\max Z=\sum_i c_ix_i-\sum_i f_iy_i-\sum_g F_gz_g-\sum_d D_dw_d')
    elif page==C.MENU[2]:
        hero('Deterministic Optimization','Configure inputs and solve the MILP.')
        with st.form('det'):
            resource=st.selectbox('Sumber daya',range(13),format_func=lambda i:M.names[i]);cap=st.slider('Perubahan kapasitas (%)',-20,20,0);cm=st.slider('Perubahan CM (%)',-20,20,0);fc=st.slider('Perubahan FC (%)',-20,20,0);run=st.form_submit_button('Run optimization',type='primary')
        if run:st.session_state['det_result']=det(resource,1+cap/100,1+cm/100,1+fc/100)
        st.caption('Hasil terakhir yang dijalankan; submit untuk menerapkan perubahan.')
        show_det(st.session_state.get('det_result',det()))
    elif page==C.MENU[3]:
        hero('Sensitivity Lab','One-at-a-time analysis • 60 perturbation experiments')
        name=st.selectbox('Parameter',M.names[:13]+['Contribution margin','Fixed charge']);pct=st.slider('Perubahan (%)',-20,20,10);i=(M.names[:13]+['Contribution margin','Fixed charge']).index(name);f=1+pct/100
        r=det(i,f) if i<13 else det(cm=f) if i==13 else det(fc=f);base=det()['z'];st.metric('TCM IV skenario',money(r['z']),f'{100*(r["z"]-base)/base:+.2f}%');st.caption('Optimasi ulang aktual, bukan sekadar skala nilai objektif.')
        if st.button('Run all 60 experiments',type='primary'):st.session_state['sens']=sensitivity()
        if 'sens' in st.session_state:
            d=st.session_state['sens'];a,b=st.tabs(['Kapasitas','CM & FC']);
            for tab,kind in [(a,'Kapasitas'),(b,'Objektif')]:
                with tab:chart(px.line(d[d.Jenis==kind],x='Perubahan (%)',y='TCM IV',color='Parameter',markers=True));
            table(d,'sensitivity')
    elif page==C.MENU[4]:
        hero('Stochastic & Risk Analytics','Expected-value optimization and correlated Monte Carlo.')
        if st.button('Run 9 price scenarios'):st.session_state['grid']=scenario_grid()
        if 'grid' in st.session_state:
            d=st.session_state['grid'];chart(px.imshow(d.pivot(index='Selling',columns='Purchase',values='Expected TCM IV'),text_auto='.0f',color_continuous_scale='Blues'));table(d,'scenarios')
        with st.form('mc_form'):
            a,b=st.columns(2);sell=a.selectbox('Selling price',['normal','pessimistic','optimistic']);buy=b.selectbox('Purchase price',['normal','pessimistic','optimistic']);n=st.select_slider('Monte Carlo samples',[1000,10000,50000],value=50000);seed=st.number_input('Seed',0,2**31-1,20261211);run=st.form_submit_button('Run Monte Carlo',type='primary')
        if run:st.session_state['mc_result']=stochastic_run(sell,buy,n,seed)
        if 'mc_result' in st.session_state:
            ev,x,z,corr=st.session_state['mc_result'];a,b,c=st.columns(3);a.metric('Expected TCM IV',money(ev));b.metric('MC mean',money(z.mean()));c.metric('SD',money(z.std(ddof=1)));st.caption(f'SE: {money(z.std(ddof=1)/np.sqrt(len(z)))} | N={len(z):,} | Fixed here-and-now policy');chart(px.histogram(x=z,nbins=60,labels={'x':'TCM IV'}));chart(px.bar(x=corr.values,y=corr.index,orientation='h',labels={'x':'Pearson correlation','y':'Price'}));table(pd.DataFrame({'Produk':M.products,'Produksi':x}),'stochastic_production')
    else:
        hero('Robust & Reliability','Chance-constrained optimization via Sample Average Approximation.')
        st.latex(r'P(\sum_j T_j x_j\leq K)\geq\alpha')
        st.warning('SAA dapat memerlukan waktu hingga 120 detik. Target sampel tidak menjamin target validasi.')
        with st.form('saa_form'):
            alpha=st.radio('Target',[.95,.99],format_func=lambda x:f'{x:.0%}',horizontal=True);n=st.select_slider('Training scenarios',[500,1000,2000]);run=st.form_submit_button('Run SAA',type='primary')
        if run:st.session_state['saa_result']=robust_run(alpha,n)
        if 'saa_result' in st.session_state:
            d,x,u=st.session_state['saa_result'];a,b,c=st.columns(3);a.metric('Expected TCM IV',money(d['Expected TCM IV']));b.metric('Reliabilitas',f"{d['Empirical probability feasible']:.3%}");c.metric('Lower 95% bound',f"{d['Lower one-sided 95% confidence bound']:.3%}");st.write('Target:',f"{d['Target probability']:.0%}");(st.success if d['95% lower bound confirms target'] else st.warning)('Target dikonfirmasi oleh batas bawah' if d['95% lower bound confirms target'] else 'Target belum dikonfirmasi oleh batas bawah');fig=px.histogram(x=u,nbins=60,labels={'x':'Pre-assembly usage'});fig.add_vline(x=d['Pre-assembly capacity D1'],line_color=C.RED);chart(fig);table(pd.DataFrame({'Produk':M.products,'Produksi':x}),'saa_production');table(pd.DataFrame({'Indikator':list(d),'Nilai':[str(v) for v in d.values()]}),'saa_validation')
    st.divider();st.caption('OPTIMA • Academic decision support • Nilai moneter mengikuti satuan dataset, bukan otomatis rupiah.')
try:main()
except Exception as e:st.error(f'Proses tidak selesai: {e}')
