import streamlit as st
import pandas as pd
import sqlite3
import plotly.express as px
from pathlib import Path

st.set_page_config(page_title="BizIntel AI",page_icon="📊",layout="wide")
db_path = Path(__file__).parent / "bizintel.db"

@st.cache_data
def load_data():
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query("SELECT * FROM sales",conn)

def analyse_business(question,df):
    q = question.lower().strip()
    if df.empty:
        return "No records match the selected filters."
    revenue = df["Revenue"].sum()
    orders = df["Order_ID"].nunique()
    units = df["Quantity"].sum()
    if "category" in q or "categories" in q:
        result = df.groupby("Category",as_index=False)["Revenue"].sum().sort_values("Revenue",ascending=False)
        if "lowest" in q or "worst" in q:
            return result.tail(1)
        if "highest" in q or "best" in q or "top" in q:
            return result.head(1)
        return result
    if "region" in q:
        return df.groupby("Region",as_index=False)["Revenue"].sum().sort_values("Revenue",ascending=False)
    if "month" in q or "trend" in q:
        temp = df.copy()
        temp["Month"] = pd.to_datetime(temp["Date"],errors="coerce").dt.to_period("M").astype(str)
        return temp.groupby("Month",as_index=False)["Revenue"].sum().sort_values("Month")
    if "insight" in q or "recommendation" in q:
        top = df.groupby("Category")["Revenue"].sum().idxmax()
        low = df.groupby("Category")["Revenue"].sum().idxmin()
        return f"Leading category: {top}. Lowest revenue category: {low}. Investigate demand, pricing and marketing performance before making decisions."
    if "summary" in q or "sales" in q or "overview" in q:
        return f"Total revenue: ₹{revenue:,.2f}\nTotal orders: {orders:,}\nUnits sold: {units:,}"
    if "average" in q or "aov" in q:
        return f"Average order value: ₹{revenue/orders if orders else 0:,.2f}"
    if "revenue" in q:
        return f"Total revenue: ₹{revenue:,.2f}"
    if "order" in q:
        return f"Total orders: {orders:,}"
    if "unit" in q or "quantity" in q:
        return f"Units sold: {units:,}"
    return "Try asking about revenue, orders, units sold, categories, regions, monthly trends or business insights."

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

def forecast_revenue(df,months,choice):
    temp = df.copy()
    temp["Date"] = pd.to_datetime(temp["Date"],errors="coerce")
    monthly = temp.dropna(subset=["Date"]).set_index("Date")["Revenue"].resample("MS").sum().reset_index()
    if len(monthly)<6:
        return None
    X = np.arange(len(monthly)).reshape(-1,1)
    y = monthly["Revenue"].values
    split = len(monthly)-max(2,int(len(monthly)*0.2))
    models = {"Linear Regression":LinearRegression(),"Random Forest":RandomForestRegressor(n_estimators=100,random_state=42)}
    scores = {}
    for name,model in models.items():
        model.fit(X[:split],y[:split])
        scores[name] = mean_absolute_error(y[split:],model.predict(X[split:]))
    selected = min(scores,key=scores.get) if choice == "Automatic" else choice
    model = models[selected]
    model.fit(X,y)
    future_X = np.arange(len(monthly),len(monthly)+months).reshape(-1,1)
    predictions = np.maximum(model.predict(future_X),0)
    dates = pd.date_range(monthly["Date"].iloc[-1]+pd.offsets.MonthBegin(1),periods=months,freq="MS")
    forecast = pd.DataFrame({"Date":dates,"Predicted_Revenue":predictions})
    return monthly,forecast,selected,scores

import io
from datetime import datetime
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4

def report_data(df):
    revenue = df["Revenue"].sum()
    orders = df["Order_ID"].nunique()
    units = df["Quantity"].sum()
    summary = pd.DataFrame({"Metric":["Total Revenue (INR)","Total Orders","Units Sold","Average Order Value (INR)"],"Value":[revenue,orders,units,revenue/orders if orders else 0]})
    categories = df.groupby("Category",as_index=False)["Revenue"].sum().sort_values("Revenue",ascending=False)
    regions = df.groupby("Region",as_index=False)["Revenue"].sum().sort_values("Revenue",ascending=False)
    monthly = df.copy()
    monthly["Month"] = pd.to_datetime(monthly["Date"],errors="coerce").dt.to_period("M").astype(str)
    monthly = monthly.groupby("Month",as_index=False)["Revenue"].sum().sort_values("Month")
    return summary,categories,regions,monthly

def generate_pdf_report(df):
    from xml.sax.saxutils import escape
    summary,categories,regions,monthly = report_data(df)
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer,pagesize=A4)
    styles = getSampleStyleSheet()
    story = [Paragraph("BizIntel AI | Business Intelligence Report",styles["Title"]),Spacer(1,12),Paragraph("Generated: "+datetime.now().strftime("%d %B %Y"),styles["Normal"]),Spacer(1,16)]
    for title,frame in [("Executive Summary",summary),("Category Performance",categories),("Regional Performance",regions),("Monthly Revenue",monthly)]:
        story.append(Paragraph(title,styles["Heading2"]))
        rows = [frame.columns.tolist()]+[[f"{v:,.2f}" if isinstance(v,(int,float,np.number)) else Paragraph(escape(str(v)),styles["Normal"]) for v in row] for row in frame.itertuples(index=False,name=None)]
        table = Table(rows,colWidths=[250,200],repeatRows=1)
        table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#0f172a")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("BOTTOMPADDING",(0,0),(-1,0),10),("ALIGN",(1,1),(-1,-1),"RIGHT"),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.whitesmoke,colors.HexColor("#e2e8f0")]),("GRID",(0,0),(-1,-1),0.3,colors.lightgrey)]))
        story.extend([table,Spacer(1,16)])
    if not categories.empty:
        story.append(Paragraph("Automated Business Insight",styles["Heading2"]))
        story.append(Paragraph(escape(f"Highest revenue category: {categories.iloc[0].Category}. Lowest revenue category: {categories.iloc[-1].Category}."),styles["Normal"]))
    doc.build(story)
    return buffer.getvalue()

def generate_pdf_report(df):
    from xml.sax.saxutils import escape
    summary,categories,regions,monthly = report_data(df)
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer,pagesize=A4)
    styles = getSampleStyleSheet()
    story = [Paragraph("BizIntel AI | Business Intelligence Report",styles["Title"]),Spacer(1,12),Paragraph("Generated: "+datetime.now().strftime("%d %B %Y"),styles["Normal"]),Spacer(1,16)]
    for title,frame in [("Executive Summary",summary),("Category Performance",categories),("Regional Performance",regions),("Monthly Revenue",monthly)]:
        story.append(Paragraph(title,styles["Heading2"]))
        rows = [frame.columns.tolist()]+[[f"{v:,.2f}" if isinstance(v,(int,float,np.number)) else Paragraph(escape(str(v)),styles["Normal"]) for v in row] for row in frame.itertuples(index=False,name=None)]
        table = Table(rows,colWidths=[250,200],repeatRows=1)
        table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#0f172a")),("TEXTCOLOR",(0,0),(-1,0),colors.white),("FONTNAME",(0,0),(-1,0),"Helvetica-Bold"),("BOTTOMPADDING",(0,0),(-1,0),10),("ALIGN",(1,1),(-1,-1),"RIGHT"),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.whitesmoke,colors.HexColor("#e2e8f0")]),("GRID",(0,0),(-1,-1),0.3,colors.lightgrey)]))
        story.extend([table,Spacer(1,16)])
    if not categories.empty:
        story.append(Paragraph("Automated Business Insight",styles["Heading2"]))
        story.append(Paragraph(escape(f"Highest revenue category: {categories.iloc[0].Category}. Lowest revenue category: {categories.iloc[-1].Category}."),styles["Normal"]))
    doc.build(story)
    return buffer.getvalue()

def generate_excel_report(df):
    summary,categories,regions,monthly = report_data(df)
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer,engine="openpyxl") as writer:
        summary.to_excel(writer,sheet_name="Executive Summary",index=False)
        categories.to_excel(writer,sheet_name="Category Analysis",index=False)
        regions.to_excel(writer,sheet_name="Regional Analysis",index=False)
        monthly.to_excel(writer,sheet_name="Monthly Revenue",index=False)
        df.to_excel(writer,sheet_name="Sales Data",index=False)
        from openpyxl.styles import Font,PatternFill
        from openpyxl.utils import get_column_letter
        for sheet in writer.book.worksheets:
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
            for cell in sheet[1]:
                cell.font = Font(bold=True,color="FFFFFF")
                cell.fill = PatternFill("solid",fgColor="0F172A")
            for column in sheet.columns:
                width = min(45,max(14,max(len(str(cell.value or "")) for cell in column)+3))
                sheet.column_dimensions[get_column_letter(column[0].column)].width = width
    return buffer.getvalue()

original_data = load_data()
st.sidebar.subheader("Dataset Selection")
source = st.sidebar.radio("Data Source",["Original Dataset","Uploaded Dataset"])
uploaded_file = st.sidebar.file_uploader("Upload CSV or Excel",type=["csv","xlsx"])
data = original_data.copy()
if source == "Uploaded Dataset":
    if uploaded_file is None:
        st.info("Please upload a business dataset.")
        st.stop()
    try:
        raw_data = pd.read_csv(uploaded_file) if uploaded_file.name.lower().endswith(".csv") else pd.read_excel(uploaded_file)
    except Exception as e:
        st.error(f"Unable to read file: {e}")
        st.stop()
    raw_data.columns = raw_data.columns.astype(str).str.strip()
    required = ["Order_ID","Category","Region","Date","Revenue","Quantity"]
    missing = [c for c in required if c not in raw_data.columns]
    if missing:
        st.error("Missing required columns: "+", ".join(missing))
        st.stop()
    data = raw_data.drop_duplicates().copy()
    data["Revenue"] = pd.to_numeric(data["Revenue"],errors="coerce")
    data["Quantity"] = pd.to_numeric(data["Quantity"],errors="coerce")
    data["Date"] = pd.to_datetime(data["Date"],errors="coerce")
    if data[required].isna().any().any():
        st.error("Required columns contain missing or invalid values. Please correct the dataset.")
        st.stop()
    if data.empty:
        st.error("The uploaded dataset is empty.")
        st.stop()
    st.sidebar.success(f"{len(data):,} records loaded")

st.sidebar.title("BizIntel AI")
st.sidebar.caption("Business Intelligence Platform")
page = st.sidebar.radio("Navigation",["Executive Dashboard","Business Analytics","Dataset Manager","Business Assistant","Predictive Analytics","Reports"])
st.sidebar.divider()
category = st.sidebar.selectbox("Category",["All"]+sorted(data["Category"].dropna().unique().tolist()))
region = st.sidebar.selectbox("Region",["All"]+sorted(data["Region"].dropna().unique().tolist()))
filtered = data.copy()
filtered = filtered if category == "All" else filtered[filtered["Category"] == category]
filtered = filtered if region == "All" else filtered[filtered["Region"] == region]
st.title(page)
st.caption("BizIntel AI | Intelligent Decision Support")

if page == "Executive Dashboard":
    revenue = filtered["Revenue"].sum()
    orders = filtered["Order_ID"].nunique()
    units = filtered["Quantity"].sum()
    aov = revenue / orders if orders else 0
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Total Revenue",f"₹{revenue/10000000:.2f} Cr")
    c2.metric("Total Orders",f"{orders:,}")
    c3.metric("Units Sold",f"{units:,}")
    c4.metric("Average Order Value",f"₹{aov:,.0f}")
    st.divider()
    category_summary = filtered.groupby("Category",as_index=False)["Revenue"].sum()
    region_summary = filtered.groupby("Region",as_index=False)["Revenue"].sum()
    left,right = st.columns(2)
    fig1 = px.bar(category_summary,x="Revenue",y="Category",orientation="h",title="Revenue by Category",color_discrete_sequence=["#38bdf8"])
    fig2 = px.pie(region_summary,names="Region",values="Revenue",hole=0.55,title="Revenue by Region")
    left.plotly_chart(fig1,use_container_width=True)
    right.plotly_chart(fig2,use_container_width=True)
    monthly = filtered.copy()
    monthly["Month"] = pd.to_datetime(monthly["Date"],errors="coerce").dt.to_period("M").astype(str)
    monthly = monthly.groupby("Month",as_index=False)["Revenue"].sum()
    fig3 = px.area(monthly,x="Month",y="Revenue",title="Monthly Revenue Trends",color_discrete_sequence=["#38bdf8"])
    st.plotly_chart(fig3,use_container_width=True)
elif page == "Business Analytics":
    st.subheader("Category Performance")
    category_summary = filtered.groupby("Category",as_index=False).agg(Revenue=("Revenue","sum"),Orders=("Order_ID","nunique"),Units=("Quantity","sum")).sort_values("Revenue",ascending=False)
    total = category_summary["Revenue"].sum()
    category_summary["Share (%)"] = category_summary["Revenue"]/total*100 if total else 0
    st.dataframe(category_summary,hide_index=True,use_container_width=True,column_config={"Revenue":st.column_config.NumberColumn(format="₹%.2f"),"Share (%)":st.column_config.NumberColumn(format="%.2f%%")})
    fig = px.bar(category_summary,x="Category",y="Revenue",color="Category",title="Category Revenue Performance")
    st.plotly_chart(fig,use_container_width=True)
    st.subheader("Regional Performance")
    regional = filtered.groupby("Region",as_index=False).agg(Revenue=("Revenue","sum"),Orders=("Order_ID","nunique"),Units=("Quantity","sum")).sort_values("Revenue",ascending=False)
    st.dataframe(regional,hide_index=True,use_container_width=True,column_config={"Revenue":st.column_config.NumberColumn(format="₹%.2f")})
    st.plotly_chart(px.bar(regional,x="Region",y="Revenue",color="Region",title="Regional Revenue"),use_container_width=True)
    st.subheader("Monthly Growth")
    monthly = filtered.copy()
    monthly["Month"] = pd.to_datetime(monthly["Date"],errors="coerce").dt.to_period("M")
    monthly = monthly.groupby("Month",as_index=False)["Revenue"].sum().sort_values("Month")
    monthly["Growth"] = monthly["Revenue"].pct_change()*100
    monthly["Growth"] = monthly["Growth"].replace([float("inf"),float("-inf")],float("nan"))
    monthly["Month"] = monthly["Month"].astype(str)
    st.plotly_chart(px.bar(monthly,x="Month",y="Growth",title="Month-on-Month Revenue Growth",color_discrete_sequence=["#38bdf8"]),use_container_width=True)
    st.subheader("Automated Business Insights")
    if not category_summary.empty:
        st.info(f"Highest revenue category: {category_summary.iloc[0].Category}")
        st.info(f"Lowest revenue category: {category_summary.iloc[-1].Category}")
    if not regional.empty:
        st.info(f"Highest revenue region: {regional.iloc[0].Region}")
    if filtered.empty:
        st.warning("No records match the selected filters.")
elif page == "Dataset Manager":
    st.subheader("Dataset Overview")
    st.caption(f"Active Dataset: {source}")
    records = len(data)
    missing_values = int(data.isna().sum().sum())
    completeness = (1-missing_values/data.size)*100 if data.size else 0
    duplicates = len(raw_data)-len(data) if source == "Uploaded Dataset" else 0
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Records",f"{records:,}")
    c2.metric("Columns",len(data.columns))
    c3.metric("Missing Values",missing_values)
    c4.metric("Completeness",f"{completeness:.2f}%")
    st.subheader("Data Quality Report")
    st.write(f"Duplicates removed during upload: {duplicates:,}")
    st.progress(completeness/100)
    st.subheader("Dataset Preview")
    st.dataframe(data.head(100),hide_index=True,use_container_width=True)
    st.subheader("Column Information")
    column_info = pd.DataFrame({"Column":data.columns,"Data Type":data.dtypes.astype(str).values,"Missing Values":data.isna().sum().values})
    st.dataframe(column_info,hide_index=True,use_container_width=True)
    st.download_button("Download Active Dataset",data.to_csv(index=False).encode("utf-8"),file_name="BizIntel_Dataset.csv",mime="text/csv")
elif page == "Business Assistant":
    st.subheader("Your Intelligent Business Analyst")
    st.caption("Local Analytics Mode | Answers based on the selected dataset and filters")
    context = (source,category,region,uploaded_file.file_id if source == "Uploaded Dataset" and uploaded_file is not None else None)
    if st.session_state.get("chat_context") != context:
        st.session_state["biz_chat"] = []
        st.session_state["chat_context"] = context
    if st.button("Clear Conversation"):
        st.session_state["biz_chat"] = []
    st.caption("Example: Show revenue by category | Sales summary | Monthly revenue")
    question = st.chat_input("Ask anything about your business...")
    if question:
        answer = analyse_business(question,filtered)
        st.session_state["biz_chat"].append(("user",question))
        st.session_state["biz_chat"].append(("assistant",answer))
    for role,message in st.session_state["biz_chat"]:
        with st.chat_message(role):
            if isinstance(message,pd.DataFrame):
                st.dataframe(message,hide_index=True,use_container_width=True,column_config={"Revenue":st.column_config.NumberColumn(format="₹%.2f")})
                if len(message)>1 and "Revenue" in message.columns:
                    dimension = message.columns[0]
                    fig = px.bar(message,x=dimension,y="Revenue",title=f"Revenue by {dimension}",color_discrete_sequence=["#38bdf8"])
                    st.plotly_chart(fig,use_container_width=True)
            else:
                st.text(message)
elif page == "Predictive Analytics":
    st.subheader("Revenue Forecasting")
    st.caption("Machine Learning Based Predictive Analytics")
    months = st.selectbox("Forecast Duration",[3,6,12])
    choice = st.selectbox("Forecast Model",["Automatic","Linear Regression","Random Forest"])
    result = forecast_revenue(filtered,months,choice)
    if result is None:
        st.warning("At least six months of historical data are required.")
    else:
        historical,forecast,selected,scores = result
        st.success(f"Selected Model: {selected}")
        c1,c2,c3 = st.columns(3)
        c1.metric("Predicted Revenue",f"₹{forecast.Predicted_Revenue.sum()/10000000:.2f} Cr")
        c2.metric("Monthly Average",f"₹{forecast.Predicted_Revenue.mean():,.0f}")
        c3.metric("Validation MAE",f"₹{scores[selected]:,.0f}")
        import plotly.graph_objects as go
        fig = go.Figure()
        fig.add_scatter(x=historical.Date,y=historical.Revenue,name="Historical Revenue",mode="lines+markers",line=dict(color="#38bdf8"))
        fig.add_scatter(x=forecast.Date,y=forecast.Predicted_Revenue,name="Predicted Revenue",mode="lines+markers",line=dict(color="#f59e0b",dash="dash"))
        fig.update_layout(title="Historical vs Predicted Revenue",xaxis_title="Month",yaxis_title="Revenue (INR)",hovermode="x unified")
        st.plotly_chart(fig,use_container_width=True)
        st.subheader("Monthly Forecast")
        preview = forecast.copy()
        preview["Date"] = preview["Date"].dt.strftime("%B %Y")
        st.dataframe(preview,hide_index=True,use_container_width=True,column_config={"Predicted_Revenue":st.column_config.NumberColumn(format="₹%.2f")})
        st.subheader("Model Performance Comparison")
        comparison = pd.DataFrame({"Model":list(scores.keys()),"MAE":list(scores.values())})
        st.dataframe(comparison,hide_index=True,use_container_width=True,column_config={"MAE":st.column_config.NumberColumn(format="₹%.2f")})
        st.caption("Lower MAE indicates better performance on the historical validation period.")
        st.download_button("Download Revenue Forecast",forecast.to_csv(index=False).encode("utf-8"),file_name="BizIntel_Forecast.csv",mime="text/csv")
        st.info("Forecasts are statistical estimates, not guaranteed future revenue.")
elif page == "Reports":
    st.subheader("Automated Business Reports")
    st.caption("Generate and download professional business intelligence reports")
    st.write(f"Active Dataset: {source}")
    st.write(f"Category: {category} | Region: {region}")
    st.write(f"Records included: {len(filtered):,}")
    if filtered.empty:
        st.warning("No records available for the selected filters.")
    else:
        summary,categories,regions,monthly = report_data(filtered)
        st.subheader("Executive Report Preview")
        st.dataframe(summary,hide_index=True,use_container_width=True)
        st.subheader("Category Performance")
        st.dataframe(categories,hide_index=True,use_container_width=True)
        st.subheader("Export Business Reports")
        left,right = st.columns(2)
        left.download_button("Download PDF Report",generate_pdf_report(filtered),file_name="BizIntel_Business_Report.pdf",mime="application/pdf",use_container_width=True)
        right.download_button("Download Excel Report",generate_excel_report(filtered),file_name="BizIntel_Business_Report.xlsx",mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",use_container_width=True)
        st.success("Reports are ready for download.")
else:
    st.info("This module will be integrated in the next stage.")

st.sidebar.divider()
st.sidebar.success("Local Analytics Mode")
st.sidebar.caption("BizIntel AI 2.0")
