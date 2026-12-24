import re
from pathlib import Path
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parents[1]
NUM = ("quantity", "price", "amount", "sales", "revenue")

def snake(name):
    return re.sub(r"_+", "_", re.sub(r"[^0-9a-zA-Z]+", "_", str(name))).strip("_").lower()

def clean(df):
    df = df.copy()
    df.columns = [snake(c) for c in df.columns]
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].astype("string").str.strip()
        if "date" in col:
            df[col] = pd.to_datetime(df[col], errors="coerce").dt.date
        elif any(word in col for word in NUM):
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "total_amount" not in df and {"quantity", "unit_price"} <= set(df):
        df["total_amount"] = df["quantity"] * df["unit_price"]
    return df.drop_duplicates().reset_index(drop=True)

def save(df, layer, name):
    folder = BASE / "data" / layer
    folder.mkdir(parents=True, exist_ok=True)
    df.to_csv(folder / name, index=False)

def gold_tables(silver):
    sales = next((d for d in silver.values() if "total_amount" in d), None)
    stores = next((d for d in silver.values() if {"store_id", "region"} <= set(d)), None)
    if sales is None:
        return {}
    if stores is not None and "region" not in sales:
        sales = sales.merge(stores[["store_id", "region"]].drop_duplicates(),
                            on="store_id", how="left")
    gold = {}
    for dim in ("product_name", "category", "store_id", "region",
                "customer_segment", "payment_method"):
        if dim in sales:
            gold[dim] = (sales.groupby(dim, dropna=False)["total_amount"]
                         .sum().reset_index()
                         .rename(columns={"total_amount": "total_sales"})
                         .sort_values("total_sales", ascending=False))
    return gold

def render_offline_mode():
    if not st.toggle("Offline mode (no API key / LLM not used)"):
        return
    st.header("Sai's Offline Retail Medallion Pipeline")
    st.info("Profiler -> STTM -> Bronze -> Silver -> Gold -> Reporter")
    files = st.file_uploader("Upload sales, products and stores CSV files",
                             type="csv", accept_multiple_files=True)
    question = st.text_input(
        "Business question",
        "What are the top 10 and least 10 products by total sales?")
    if st.button("Run Offline Pipeline", type="primary"):
        if not files:
            st.error("Upload at least sales_data.csv")
        else:
            silver, profiles, sttms = {}, {}, {}
            for file in files:
                raw = pd.read_csv(file)
                profiles[file.name] = pd.DataFrame({
                    "column": raw.columns,
                    "type": [str(t) for t in raw.dtypes],
                    "nulls": raw.isna().sum().values})
                sttms[file.name] = pd.DataFrame({
                    "source_column": raw.columns,
                    "target_column": [snake(c) for c in raw.columns],
                    "rule": ["Clean and standardise"] * len(raw.columns)})
                save(raw, "bronze_layer", "offline_" + file.name)
                silver[file.name] = clean(raw)
                save(silver[file.name], "silver_layer", "offline_" + file.name)
            gold = gold_tables(silver)
            for dim, table in gold.items():
                save(table, "gold_layer", f"offline_sales_by_{dim}.csv")
            st.session_state["offline"] = (profiles, sttms, silver, gold, question)
    if "offline" in st.session_state:
        profiles, sttms, silver, gold, question = st.session_state["offline"]
        st.success("Offline pipeline completed successfully")
        for name in profiles:
            with st.expander("Profiler + STTM: " + name):
                st.dataframe(profiles[name])
                st.dataframe(sttms[name])
            with st.expander(f"Silver: {name} ({len(silver[name])} rows)"):
                st.dataframe(silver[name].head(20))
        report = ["# Sai's Offline Retail Report", "",
        "Offline deterministic mode - LLM not used.", "",
        "Question: " + question, ""]
        if "product_name" in gold:
            products = gold["product_name"]
            report += [f"Total sales: {products.total_sales.sum():,.2f}", "",
            "## Top 10 products", products.head(10).to_string(index=False),
            "", "## Least 10 products",
            products.tail(10).sort_values("total_sales").to_string(index=False)]
        for dim, table in gold.items():
            st.subheader("Gold sales by " + dim.replace("_", " "))
            st.dataframe(table.head(10))
            report += ["", f"## Gold sales by {dim}", table.head(10).to_string(index=False)]
        text = chr(10).join(report)
        folder = BASE / "data" / "reports"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "offline_report.md").write_text(text, encoding="utf-8")
        st.subheader("Executive Report")
        st.text(text)
        st.download_button("Download Report", text, "offline_report.md")
    st.stop()
