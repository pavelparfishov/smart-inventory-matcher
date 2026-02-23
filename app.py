import io

import numpy as np
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer, util
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Smart Inventory Matcher", layout="wide")
st.title("🏗️ Smart Inventory Matcher (Hybrid Search)")
st.markdown("Семантический поиск по складским остаткам (НМТР) с фильтрацией по складам.")


@st.cache_data
def load_data(file_path: str = "inventory.xlsx") -> pd.DataFrame:
    """Loads inventory data and handles basic type conversions."""
    try:
        df = pd.read_excel(file_path, engine='calamine')
        if df['Количество'].dtype == 'object':
            df['Количество'] = df['Количество'].astype(str).str.replace(',', '.').astype(float)
        return df
    except FileNotFoundError:
        st.error(f"Data file not found: {file_path}")
        st.stop()


@st.cache_resource
def load_models() -> tuple:
    """Initializes and caches ML models for inference."""
    bert_model = SentenceTransformer('cointegrated/rubert-tiny2')
    tfidf_model = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 4))
    return bert_model, tfidf_model


@st.cache_data
def get_database_embeddings(_df: pd.DataFrame) -> tuple:
    """Precomputes TF-IDF and BERT embeddings for the inventory corpus."""
    corpus = _df['Полное наименование материала'].astype(str).tolist()
    tfidf_matrix = tfidf.fit_transform(corpus)
    bert_matrix = bert.encode(corpus, convert_to_tensor=True)
    return tfidf_matrix, bert_matrix


def highlight_confidence(val: int) -> str:
    """Applies conditional formatting based on confidence score."""
    if val >= 80:
        return 'background-color: #d4edda; color: #155724;'
    elif val >= 50:
        return 'background-color: #fff3cd; color: #856404;'
    return ''


# --- App Initialization ---
df_db = load_data()
bert, tfidf = load_models()
tfidf_db_matrix, bert_db_matrix = get_database_embeddings(df_db)

# --- Sidebar Configuration ---
st.sidebar.header("🎯 Параметры поиска")
query = st.sidebar.text_input("Введите потребность (МТР):", value="кабел мдный")

st.sidebar.markdown("---")
st.sidebar.header("⚙️ Настройки ML-движка")
alpha = st.sidebar.slider(
    "Вес семантики (BERT vs TF-IDF):",
    min_value=0.0, max_value=1.0, value=0.7, step=0.1,
    help="Двигайте ползунок, таблица обновится автоматически."
)

threshold = st.sidebar.slider(
    "Минимальная уверенность (Confidence %):",
    min_value=0, max_value=100, value=20, step=5
)

st.sidebar.markdown("---")
st.sidebar.header("📊 Бизнес-фильтры")
all_warehouses = df_db['Склад'].dropna().unique().tolist()
selected_warehouses = st.sidebar.multiselect(
    "Склады (пусто = везде):",
    options=all_warehouses,
    default=[]
)

min_quantity = st.sidebar.number_input(
    "Минимальный остаток:",
    min_value=0.0,
    value=1.0,
    step=1.0
)

# --- Main Search Logic ---
if query:
    # 1. Calculate individual scores
    query_tfidf = tfidf.transform([query])
    tfidf_scores = cosine_similarity(query_tfidf, tfidf_db_matrix)[0]

    query_bert = bert.encode(query, convert_to_tensor=True)
    bert_scores = util.cos_sim(query_bert, bert_db_matrix)[0].cpu().numpy()

    # 2. Apply weighted blending
    final_scores = (alpha * bert_scores) + ((1 - alpha) * tfidf_scores)

    # 3. Assemble results dataframe
    df_result = df_db.copy()
    df_result['Score (Confidence)'] = np.round(final_scores * 100).astype(int)
    df_result['TF-IDF Score'] = np.round(tfidf_scores * 100).astype(int)
    df_result['BERT Score'] = np.round(bert_scores * 100).astype(int)

    # 4. Apply business filters
    if selected_warehouses:
        df_result = df_result[df_result['Склад'].isin(selected_warehouses)]

    df_result = df_result[df_result['Количество'] >= min_quantity]
    df_result = df_result[df_result['Score (Confidence)'] >= threshold]
    df_result = df_result.sort_values(by='Score (Confidence)', ascending=False)

    # --- Render Results ---
    st.subheader(f"🔍 Результаты для: «{query}»")

    if df_result.empty:
        st.warning("По вашим фильтрам ничего не найдено.")
    else:
        best_match = df_result.iloc[0]

        # Top-level metrics
        col1, col2, col3 = st.columns(3)
        col1.metric("Лучшее совпадение", best_match['Полное наименование материала'])
        col2.metric("Уверенность (Confidence)", f"{best_match['Score (Confidence)']}%")
        col3.metric("Склад", str(best_match['Склад']))

        st.markdown(f"### Все кандидаты (Найдено: {len(df_result)})")

        display_cols = [
            'Id позиции', 'Полное наименование материала', 'Товарная группа',
            'Склад', 'Количество', 'Единица измерения', 'Score (Confidence)'
        ]

        # Apply styling
        styled_df = df_result[display_cols].style \
            .map(highlight_confidence, subset=['Score (Confidence)']) \
            .format({'Score (Confidence)': '{:.0f}%'})

        st.dataframe(styled_df, use_container_width=True, hide_index=True)

        # Excel Export via In-Memory Buffer
        buffer = io.BytesIO()
        with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
            df_result[display_cols].to_excel(writer, index=False, sheet_name='Mapping_Results')

        st.download_button(
            label="📥 Скачать результаты (Excel)",
            data=buffer.getvalue(),
            file_name=f'mapping_{query}.xlsx',
            mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
        )

        with st.expander("🛠 Посмотреть сырые скоры (ML Debug)"):
            st.dataframe(
                df_result[['Полное наименование материала', 'TF-IDF Score', 'BERT Score', 'Score (Confidence)']]
            )