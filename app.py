from pathlib import Path
import pickle
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

p = Path(__file__).parent
st.set_page_config(page_title='Цена автомобиля',layout='wide')

@st.cache_resource
def load():
    with (p/'model.pickle').open('rb') as f:
        return pickle.load(f)

@st.cache_data
def data():
    return pd.read_csv(p/'results/train_clean.csv')

def prep(d):
    d = d.copy()
    for c in ['mileage','engine','max_power']:
        d[c] = pd.to_numeric(d[c].astype(str).str.extract(r'(\d+(?:\.\d+)?)')[0],errors='coerce')
    for c in ['year','km_driven','seats']:
        d[c] = pd.to_numeric(d[c],errors='coerce')
    return d[b['columns']]

b = load()
d = data()
st.title('Сколько стоит автомобиль')
st.caption('Учебная модель по объявлениям из датасета Cars. Цены в индийских рупиях (INR).')
t1,t2,t3 = st.tabs(['Прогноз','Данные','Коэффициенты'])
with t1:
    mode = st.radio('Как задать данные',['Один автомобиль','CSV-файл'],horizontal=True)
    if mode=='Один автомобиль':
        with st.form('car'):
            c1,c2 = st.columns(2)
            with c1:
                year = st.number_input('Год выпуска',min_value=1980,max_value=2026,value=2015)
                km = st.number_input('Пробег, км',min_value=0,value=60000,step=1000)
                mileage = st.number_input('Экономичность, км/л (км/кг для газа)',min_value=0.,value=20.,step=.1)
                engine = st.number_input('Объём двигателя, см³',min_value=100,value=1248,step=50)
                power = st.number_input('Мощность, bhp',min_value=1.,value=74.,step=1.)
            with c2:
                fuel = st.selectbox('Топливо',sorted(d.fuel.unique()))
                seller = st.selectbox('Продавец',sorted(d.seller_type.unique()),index=1)
                trans = st.selectbox('Коробка передач',sorted(d.transmission.unique()),index=1)
                owner = st.selectbox('Владелец',sorted(d.owner.unique()))
                seats = st.selectbox('Число мест',sorted(d.seats.unique()),index=2)
            ok = st.form_submit_button('Оценить цену')
        if ok:
            x = pd.DataFrame([{'year':year,'km_driven':km,'mileage':mileage,'engine':engine,
                'max_power':power,'fuel':fuel,'seller_type':seller,'transmission':trans,
                'owner':owner,'seats':seats}])
            y = b['model'].predict(prep(x))[0]
            st.metric('Оценка стоимости',f'{y:,.0f} INR')
            if y<0:
                st.warning('Получился отрицательный прогноз. Для такого сочетания признаков линейная модель ненадёжна.')
    else:
        st.write('Загрузите CSV с колонками: '+', '.join(b['columns'])+'.')
        st.caption('Подойдут числа или строки с единицами для mileage, engine и max_power. Числовые пропуски заполняются медианами обучения. Лишние колонки игнорируются.')
        st.download_button('Скачать пример CSV',(p/'example.csv').read_bytes(),'example.csv','text/csv')
        f = st.file_uploader('CSV с автомобилями',type=['csv'])
        if f is not None:
            try:
                x = pd.read_csv(f)
                missing = sorted(set(b['columns'])-set(x.columns))
                if missing:
                    st.error('Не хватает колонок: '+', '.join(missing))
                elif x.empty:
                    st.error('В файле нет автомобилей.')
                else:
                    x['predicted_price'] = b['model'].predict(prep(x))
                    st.dataframe(x,hide_index=True)
                    st.download_button('Скачать прогнозы',x.to_csv(index=False).encode('utf-8'),
                                       'predictions.csv','text/csv')
            except (ValueError,TypeError,pd.errors.EmptyDataError) as e:
                st.error('Не удалось прочитать данные: '+str(e))
    st.caption('Ошибка до 10% достигается только для части автомобилей. Модель не учитывает марку, состояние и рынок на текущую дату.')
with t2:
    st.subheader('Обучающая выборка')
    st.write(f'{len(d)} автомобилей после удаления дубликатов.')
    fig,ax = plt.subplots(1,2,figsize=(12,4))
    sns.histplot(d.selling_price,bins=50,ax=ax[0])
    ax[0].set(xlabel='Цена, INR',ylabel='Число автомобилей',title='Распределение цены')
    sns.boxplot(data=d,x='transmission',y='selling_price',ax=ax[1])
    ax[1].set_yscale('log')
    ax[1].set(xlabel='Коробка передач',ylabel='Цена, INR (лог. шкала)',title='Цена и коробка передач')
    st.pyplot(fig)
    plt.close(fig)
    fig,ax = plt.subplots(figsize=(8,5))
    sns.scatterplot(data=d,x='max_power',y='selling_price',hue='fuel',alpha=.4,s=15,ax=ax)
    ax.set(xlabel='Мощность, bhp',ylabel='Цена, INR',title='Мощность и цена')
    st.pyplot(fig)
    plt.close(fig)
    st.subheader('Сравнение моделей')
    st.dataframe(pd.read_csv(p/'results/metrics.csv'),hide_index=True)
with t3:
    m = b['model']
    names = (m.named_steps['prep'].get_feature_names_out() if 'prep' in m.named_steps
             else b['columns'])
    w = pd.Series(m.named_steps['m'].coef_,index=names).sort_values()
    st.subheader(b['name'])
    fig,ax = plt.subplots(figsize=(9,7))
    w.plot.barh(ax=ax,color=['#d97659' if x<0 else '#378b82' for x in w])
    ax.axvline(0,color='black',lw=.8)
    ax.set_xlabel('Коэффициент, INR')
    st.pyplot(fig)
    plt.close(fig)
    st.caption('Числовой коэффициент показывает изменение цены при росте признака на одно стандартное отклонение. Для категории это отличие от базовой категории при прочих равных. Коэффициенты не доказывают причинную связь.')
    st.write('Свободный член:',float(m.named_steps['m'].intercept_))
    if 'prep' in m.named_steps:
        cats = m.named_steps['prep'].named_transformers_['cat']
        seats_ohe = m.named_steps['prep'].named_transformers_['seats'].named_steps['ohe']
        base = {c:cats.categories_[i][0] for i,c in enumerate(['fuel','seller_type','transmission','owner'])}
        base['seats'] = seats_ohe.categories_[0][0]
        st.write('Базовые категории:',base)
