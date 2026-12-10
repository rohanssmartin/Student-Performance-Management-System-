import io
import sqlite3
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Student Performance Analytics and Management System", layout="wide")
st.title("Student Performance Analytics and Management System")
st.header("Data Analysis")

df = pd.read_csv("StudentPerformanceFactors.csv")

st.subheader("First 10 Student Records")
st.dataframe(df.head(10))

st.subheader("Dataset Information")
st.write(f"**Shape (Rows, Columns):** {df.shape[0]} rows, {df.shape[1]} columns")

buffer = io.StringIO()
df.info(buf=buffer)
st.text(buffer.getvalue())


st.subheader("Missing Values Identification & Handling")
missing_before = df.isnull().sum()
st.write("**Missing Values Before Cleaning:**")
st.dataframe(missing_before[missing_before > 0].rename("Missing Count"))

df_clean = df.copy()
for col in df_clean.columns:
    if df_clean[col].isnull().sum() > 0:
        if pd.api.types.is_numeric_dtype(df_clean[col]):
            df_clean[col] = df_clean[col].fillna(df_clean[col].median())
        else:
            df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0])

st.write(f"**Total Missing Values After Cleaning:** {int(df_clean.isnull().sum().sum())}")

st.subheader("NumPy Statistical Calculations")
exam_scores = df_clean["Exam_Score"].to_numpy()
hours_studied = df_clean["Hours_Studied"].to_numpy()

mean_score = np.mean(exam_scores)
median_score = np.median(exam_scores)
std_score = np.std(exam_scores)
min_hours = np.min(hours_studied)
max_hours = np.max(hours_studied)
above_80_count = int(np.sum(exam_scores > 80))

col1, col2, col3 = st.columns(3)
col1.metric("Exam Score Mean", f"{mean_score:.2f}")
col2.metric("Exam Score Median", f"{median_score:.2f}")
col3.metric("Exam Score Std Dev", f"{std_score:.2f}")

col4, col5, col6 = st.columns(3)
col4.metric("Min Hours Studied", int(min_hours))
col5.metric("Max Hours Studied", int(max_hours))
col6.metric("Students Scoring > 80", above_80_count)

st.divider()
st.header("Data Exploration and Visualization")

def categorize_performance(score):
    if score >= 70:
        return "High (>= 70)"
    elif score >= 65:
        return "Average (65-69)"
    else:
        return "Low (< 65)"


df_clean["Performance_Category"] = df_clean["Exam_Score"].apply(categorize_performance)

st.sidebar.header("Filter Student Records")
selected_gender = st.sidebar.multiselect(
    "Gender",
    options=sorted(df_clean["Gender"].unique()),
    default=sorted(df_clean["Gender"].unique()),
)
selected_parental = st.sidebar.multiselect(
    "Parental Involvement",
    options=sorted(df_clean["Parental_Involvement"].unique()),
    default=sorted(df_clean["Parental_Involvement"].unique()),
)
selected_resources = st.sidebar.multiselect(
    "Access to Resources",
    options=sorted(df_clean["Access_to_Resources"].unique()),
    default=sorted(df_clean["Access_to_Resources"].unique()),
)
selected_motivation = st.sidebar.multiselect(
    "Motivation Level",
    options=sorted(df_clean["Motivation_Level"].unique()),
    default=sorted(df_clean["Motivation_Level"].unique()),
)

filtered_df = df_clean[
    (df_clean["Gender"].isin(selected_gender))
    & (df_clean["Parental_Involvement"].isin(selected_parental))
    & (df_clean["Access_to_Resources"].isin(selected_resources))
    & (df_clean["Motivation_Level"].isin(selected_motivation))
]

if filtered_df.empty:
    st.warning("No student records match the selected filters. Please select at least one option in each filter.")
else:
   
    st.subheader("Overall Student Statistics (Filtered)")
    stat1, stat2, stat3 = st.columns(3)
    stat1.metric("Average Exam Score", f"{filtered_df['Exam_Score'].mean():.2f}")
    stat2.metric("Average Attendance (%)", f"{filtered_df['Attendance'].mean():.2f}")
    stat3.metric("Average Study Hours", f"{filtered_df['Hours_Studied'].mean():.2f}")

    st.subheader("Visualizations")
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        gender_avg = filtered_df.groupby("Gender")["Exam_Score"].mean()
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        ax1.bar(gender_avg.index, gender_avg.values, color=["#4C72B0", "#DD8452"])
        ax1.set_title("Average Exam Score by Gender")
        ax1.set_xlabel("Gender")
        ax1.set_ylabel("Average Exam Score")
        st.pyplot(fig1)
        plt.close(fig1)

    
    with chart_col2:
        cat_counts = filtered_df["Performance_Category"].value_counts()
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        ax2.pie(cat_counts.values, labels=cat_counts.index, autopct="%1.1f%%", startangle=90)
        ax2.set_title("Distribution Across Performance Categories")
        st.pyplot(fig2)
        plt.close(fig2)

    chart_col3, chart_col4 = st.columns(2)

    with chart_col3:
        fig3, ax3 = plt.subplots(figsize=(6, 4))
        ax3.hist(filtered_df["Exam_Score"], bins=20, color="#55A868", edgecolor="black")
        ax3.set_title("Distribution of Student Exam Scores")
        ax3.set_xlabel("Exam Score")
        ax3.set_ylabel("Number of Students")
        st.pyplot(fig3)
        plt.close(fig3)

    with chart_col4:
        fig4, ax4 = plt.subplots(figsize=(6, 4))
        ax4.scatter(filtered_df["Hours_Studied"], filtered_df["Exam_Score"], alpha=0.5, color="#C44E52")
        ax4.set_title("Hours Studied vs Exam Score")
        ax4.set_xlabel("Hours Studied")
        ax4.set_ylabel("Exam Score")
        st.pyplot(fig4)
        plt.close(fig4)

    st.subheader("Average Exam Score by Parental Involvement")
    parental_summary = (
        filtered_df.groupby("Parental_Involvement")["Exam_Score"]
        .mean()
        .reset_index()
        .rename(columns={"Exam_Score": "Average Exam Score"})
    )
    st.dataframe(parental_summary)

    st.subheader("Download Filtered Records")
    csv_data = filtered_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Filtered Student Records (CSV)",
        data=csv_data,
        file_name="filtered_student_records.csv",
        mime="text/csv",
    )

st.divider()
st.header(" Student Records Management")

DB_NAME = "student_performance.db"


def get_connection():
    return sqlite3.connect(DB_NAME)


def init_db(source_df):
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS student (
                student_id INTEGER PRIMARY KEY AUTOINCREMENT,
                gender TEXT NOT NULL,
                age INTEGER NOT NULL,
                hours_studied INTEGER NOT NULL,
                attendance INTEGER NOT NULL,
                parental_involvement TEXT NOT NULL,
                access_to_resources TEXT NOT NULL,
                motivation_level TEXT NOT NULL,
                exam_score INTEGER NOT NULL
            )
            """
        )
        cur.execute("SELECT COUNT(*) FROM student")
        row_count = cur.fetchone()[0]

        if row_count == 0:
            records = [
                (
                    idx + 1,
                    str(row["Gender"]),
                    18,
                    int(row["Hours_Studied"]),
                    int(row["Attendance"]),
                    str(row["Parental_Involvement"]),
                    str(row["Access_to_Resources"]),
                    str(row["Motivation_Level"]),
                    int(row["Exam_Score"]),
                )
                for idx, (_, row) in enumerate(source_df.iterrows())
            ]
            cur.executemany(
                """
                INSERT INTO student (
                    student_id, gender, age, hours_studied, attendance,
                    parental_involvement, access_to_resources, motivation_level, exam_score
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                records,
            )
        conn.commit()
    finally:
        conn.close()


def add_student(gender, age, hours_studied, attendance, parental_involvement, access_to_resources, motivation_level, exam_score):
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO student (
                gender, age, hours_studied, attendance,
                parental_involvement, access_to_resources, motivation_level, exam_score
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                gender,
                age,
                hours_studied,
                attendance,
                parental_involvement,
                access_to_resources,
                motivation_level,
                exam_score,
            ),
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def fetch_all_students():
    conn = get_connection()
    try:
        return pd.read_sql_query("SELECT * FROM student ORDER BY student_id DESC", conn)
    finally:
        conn.close()


def search_student_by_id(student_id):
    conn = get_connection()
    try:
        return pd.read_sql_query(
            "SELECT * FROM student WHERE student_id = ?",
            conn,
            params=(student_id,),
        )
    finally:
        conn.close()


def update_student_by_id(student_id, gender, age, hours_studied, attendance, exam_score):
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            UPDATE student
            SET gender = ?, age = ?, hours_studied = ?, attendance = ?, exam_score = ?
            WHERE student_id = ?
            """,
            (gender, age, hours_studied, attendance, exam_score, student_id),
        )
        conn.commit()
        return cur.rowcount
    finally:
        conn.close()


def delete_student_by_id(student_id):
    conn = get_connection()
    try:
        cur = conn.cursor()
        cur.execute("DELETE FROM student WHERE student_id = ?", (student_id,))
        conn.commit()
        return cur.rowcount
    finally:
        conn.close()

init_db(df_clean)

tab_create, tab_search, tab_update, tab_delete = st.tabs(
    ["Create Student", "Search by ID", "Update Student", "Delete Student"]
)

with tab_create:
    st.subheader("Add New Student Record")
    with st.form("create_student_form"):
        c1, c2, c3, c4 = st.columns(4)
        new_gender = c1.selectbox("Gender", ["Male", "Female"])
        new_age = c2.number_input("Age", min_value=10, max_value=100, value=18)
        new_hours = c3.number_input("Hours Studied", min_value=0, max_value=100, value=20)
        new_attendance = c4.number_input("Attendance (%)", min_value=0, max_value=100, value=85)

        c5, c6, c7, c8 = st.columns(4)
        new_parental = c5.selectbox("Parental Involvement", ["Low", "Medium", "High"])
        new_resources = c6.selectbox("Access to Resources", ["Low", "Medium", "High"])
        new_motivation = c7.selectbox("Motivation Level", ["Low", "Medium", "High"])
        new_score = c8.number_input("Exam Score", min_value=0, max_value=100, value=75)

        create_submitted = st.form_submit_button("Add Student")
        if create_submitted:
            new_id = add_student(
                new_gender,
                int(new_age),
                int(new_hours),
                int(new_attendance),
                new_parental,
                new_resources,
                new_motivation,
                int(new_score),
            )
            st.success(f"Student record added successfully with Student ID: {new_id}")

with tab_search:
    st.subheader("Search Student by Student ID")
    search_id = st.number_input("Enter Student ID to Search", min_value=1, step=1, value=1, key="search_id")
    if st.button("Search Student"):
        result_df = search_student_by_id(int(search_id))
        if result_df.empty:
            st.warning(f"No student found with Student ID {int(search_id)}.")
        else:
            st.success(f"Record found for Student ID {int(search_id)}:")
            st.dataframe(result_df)

with tab_update:
    st.subheader("Update Student Record")
    with st.form("update_student_form"):
        u1, u2, u3 = st.columns(3)
        upd_id = u1.number_input("Student ID to Update", min_value=1, step=1, value=1)
        upd_gender = u2.selectbox("New Gender", ["Male", "Female"])
        upd_age = u3.number_input("New Age", min_value=10, max_value=100, value=18)

        u4, u5, u6 = st.columns(3)
        upd_hours = u4.number_input("New Hours Studied", min_value=0, max_value=100, value=20)
        upd_attendance = u5.number_input("New Attendance (%)", min_value=0, max_value=100, value=85)
        upd_score = u6.number_input("New Exam Score", min_value=0, max_value=100, value=75)

        update_submitted = st.form_submit_button("Update Student")
        if update_submitted:
            updated_rows = update_student_by_id(
                int(upd_id),
                upd_gender,
                int(upd_age),
                int(upd_hours),
                int(upd_attendance),
                int(upd_score),
            )
            if updated_rows > 0:
                st.success(f"Student ID {int(upd_id)} updated successfully.")
                st.dataframe(search_student_by_id(int(upd_id)))
            else:
                st.error(f"Student ID {int(upd_id)} not found.")


with tab_delete:
    st.subheader("Delete Student Record")
    del_id = st.number_input("Enter Student ID to Delete", min_value=1, step=1, value=1, key="delete_id")
    if st.button("Delete Student"):
        deleted_rows = delete_student_by_id(int(del_id))
        if deleted_rows > 0:
            st.success(f"Student ID {int(del_id)} deleted successfully.")
        else:
            st.error(f"Student ID {int(del_id)} not found.")


st.subheader("Student Records in SQLite Database (Read / Updated View)")
db_students_df = fetch_all_students()
st.write(f"**Total Records in Database:** {len(db_students_df)}")
st.dataframe(db_students_df)
