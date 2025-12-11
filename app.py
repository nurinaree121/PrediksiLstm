# app.py (final, disempurnakan)
from flask import Flask, render_template, request, redirect, url_for, session, flash, send_file
import os
import pymysql
import pandas as pd
import numpy as np
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime
from lstm_utils import preprocess_data, create_dataset, build_lstm_model, evaluate_model, predict_future_days
from tensorflow.keras.models import load_model
from functools import wraps
from sklearn.metrics import mean_squared_error
import math
import matplotlib.pyplot as plt
from io import BytesIO
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
import io
import traceback
from tensorflow.keras.callbacks import EarlyStopping


app = Flask(__name__)
app.secret_key = "rahasia123"  # ganti dengan token aman di production

# Config folder upload & model
UPLOAD_FOLDER = "static/uploads"
MODEL_FOLDER = "models"
GRAPH_FOLDER = "static/graphs"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(MODEL_FOLDER, exist_ok=True)
os.makedirs(GRAPH_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MODEL_FOLDER"] = MODEL_FOLDER

# Database connection (sesuaikan credential bila perlu)
db = pymysql.connect(host="localhost", user="root", password="", database="prediksi_dtb", charset='utf8mb4', autocommit=True)
cursor = db.cursor(pymysql.cursors.DictCursor)

# -----------------------------
# Helper untuk load file CSV/Excel
# -----------------------------
def load_file(filepath):
    if filepath.endswith(".csv"):
        df = pd.read_csv(filepath)
    elif filepath.endswith((".xlsx", ".xls")):
        df = pd.read_excel(filepath)
    else:
        raise ValueError("File harus CSV atau Excel")
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'])
    return df

# -----------------------------
# Dekorator untuk role-based access
# -----------------------------
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if "user_id" not in session:
            flash("Silakan login terlebih dahulu.", "warning")
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated_function

def role_required(role):
    def wrapper(f):
        @wraps(f)
        def decorated(*args, **kwargs):
            if session.get("role") != role:
                flash("Access denied!", "danger")
                return redirect(url_for("index"))
            return f(*args, **kwargs)
        return decorated
    return wrapper

# -----------------------------
# ROUTES PUBLIK
# -----------------------------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        email = request.form.get("email")
        username = request.form.get("username")
        raw_password = request.form.get("password")

        if not email or not username or not raw_password:
            flash("Email, username, dan password wajib diisi.", "danger")
            return redirect(request.url)

        password = generate_password_hash(raw_password)
        role = "user"

        try:
            sql = "INSERT INTO users (email, username, password, role, created_at) VALUES (%s,%s,%s,%s,%s)"
            cursor.execute(sql, (email, username, password, role, datetime.now()))
            # db.commit()  # autocommit=True
            flash("Register berhasil. Silakan login.", "success")
            return redirect(url_for("login"))
        except pymysql.err.IntegrityError as e:
            print("IntegrityError register:", e)
            flash("Email atau username sudah digunakan.", "danger")
            return redirect(request.url)
        except Exception as e:
            print("Exception register:", e)
            traceback.print_exc()
            flash(f"Terjadi kesalahan saat register: {e}", "danger")
            return redirect(request.url)

    return render_template("register.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username_or_email = request.form.get("username")
        password = request.form.get("password")

        if not username_or_email or not password:
            flash("Username dan password wajib diisi.", "danger")
            return redirect(url_for("login"))

        try:
            cursor.execute("SELECT * FROM users WHERE username=%s OR email=%s", 
                           (username_or_email, username_or_email))
            user = cursor.fetchone()

            # Jika user ditemukan dan password cocok
            if user and check_password_hash(user["password"], password):
                session["user_id"] = user["id"]
                session["username"] = user["username"]
                session["role"] = user["role"]

                flash(f"Selamat datang, {user['username']}!", "success")

                if user["role"] == "admin":
                    return redirect(url_for("admin_dashboard"))
                return redirect(url_for("user_dashboard"))

            # Jika salah password/username
            flash("Username/email atau password salah!", "danger")
            return redirect(url_for("login"))

        except Exception as e:
            print("Login error:", e)
            traceback.print_exc()
            flash(f"Terjadi kesalahan saat login: {e}", "danger")
            return redirect(url_for("login"))

    return render_template("login.html")



@app.route("/logout")
def logout():
    session.clear()
    flash("Anda berhasil logout.", "success")
    return redirect(url_for("index"))

# -----------------------------
# DASHBOARD ADMIN
# -----------------------------
@app.route("/admin/dashboard")
@login_required
@role_required("admin")
def admin_dashboard():
    return render_template("admin_dashboard.html")


# -------------------------
# ROUTE TRAINING
# -------------------------
@app.route("/admin/train", methods=["GET", "POST"])
@login_required
@role_required("admin")
def admin_train():
    preview = None
    processed_preview = None
    training_id = None

    if request.method == "POST":
        action = request.form.get("action")
        file = request.files.get("train_file")

        # --- UPLOAD & PREVIEW ---
        if action == "preview":
            if not file:
                flash("File tidak ditemukan!", "danger")
                return redirect(request.url)

            filename = datetime.now().strftime("%Y%m%d%H%M%S_") + file.filename
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            try:
                os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
                file.save(filepath)
                df = load_file(filepath)
                preview = df

                cursor.execute(
                    "INSERT INTO training (user_id, filename, created_at) VALUES (%s,%s,%s)",
                    (session["user_id"], filename, datetime.now())
                )
                training_id = cursor.lastrowid
                flash("File berhasil diupload dan disimpan di database.", "success")
            except Exception as e:
                print("Error upload preview training:", e)
                traceback.print_exc()
                flash(f"Gagal menyimpan file ke database: {e}", "danger")

        # --- PREPROCESSING ---
        elif action == "preprocess":
            training_id_str = request.form.get("training_id")
            if not training_id_str:
                flash("Training ID tidak tersedia. Silakan upload file terlebih dahulu.", "danger")
                return redirect(url_for("admin_train"))
            training_id = int(training_id_str)

            cursor.execute("SELECT * FROM training WHERE id=%s", (training_id,))
            row = cursor.fetchone()
            if not row:
                flash("File training tidak ditemukan.", "danger")
                return redirect(url_for("admin_train"))

            try:
                df = load_file(os.path.join(app.config["UPLOAD_FOLDER"], row["filename"]))
                preview = df
                feature_cols = ['Open','High','Low','Close','Volume']
                target_col = 'Close'
                X, y, scaler_X, scaler_y = preprocess_data(df, feature_cols, target_col)
                processed_df = pd.DataFrame(X, columns=feature_cols)
                processed_df[target_col] = y
                processed_preview = processed_df
            except Exception as e:
                print("Error preprocessing:", e)
                traceback.print_exc()
                flash(f"Error saat preprocessing: {e}", "danger")

        # --- TRAIN MODEL ---
        elif action == "train":
            training_id_str = request.form.get("training_id")
            if not training_id_str:
                flash("Training ID tidak tersedia. Silakan upload file terlebih dahulu.", "danger")
                return redirect(url_for("admin_train"))
            training_id = int(training_id_str)

            try:
                epochs = int(request.form.get("epochs", 20))
                learning_rate = float(request.form.get("learning_rate", 0.001))

                cursor.execute("SELECT * FROM training WHERE id=%s", (training_id,))
                row = cursor.fetchone()
                if not row:
                    flash("File training tidak ditemukan.", "danger")
                    return redirect(url_for("admin_train"))

                df = load_file(os.path.join(app.config["UPLOAD_FOLDER"], row["filename"]))
                feature_cols = ['Open','High','Low','Close','Volume']
                target_col = 'Close'

                X, y, scaler_X, scaler_y = preprocess_data(df, feature_cols, target_col)
                X_train, y_train = create_dataset(X, y)

                # --- BANGUN MODEL ---
                model = build_lstm_model(X_train.shape[1], X_train.shape[2])

                # --- EARLY STOPPING ---
                early_stop = EarlyStopping(
                    monitor="loss",
                    patience=5,
                    restore_best_weights=True
                )

                model.fit(
                    X_train,
                    y_train,
                    epochs=epochs,
                    batch_size=32,
                    verbose=1,
                    callbacks=[early_stop]
                )

                # --- SIMPAN MODEL ---
                model_path = os.path.join(app.config["MODEL_FOLDER"], f"model_{row['filename']}.h5")
                model.save(model_path)

                cursor.execute(
                    "UPDATE training SET epochs=%s, learning_rate=%s, model_path=%s WHERE id=%s",
                    (epochs, learning_rate, model_path, training_id)
                )

                flash("Training selesai dengan EarlyStopping dan model disimpan.", "success")
                return redirect(url_for("admin_train"))

            except Exception as e:
                print("Error training:", e)
                traceback.print_exc()
                flash(f"Gagal saat training: {e}", "danger")
                return redirect(url_for("admin_train"))

    return render_template(
        "train.html",
        preview=preview,
        processed_preview=processed_preview,
        training_id=training_id
    )


# ======================
# ROUTE FINAL TESTING MODEL
# ======================
@app.route("/admin/test", methods=["GET", "POST"])
@login_required
@role_required("admin")
def admin_test():
    preview = None
    tables = None
    graph_file = None
    akurasi = None
    last_testing = None

    # Ambil data testing terakhir dari DB
    cursor.execute("SELECT * FROM testing ORDER BY id DESC LIMIT 1")
    last_testing = cursor.fetchone()

    # Ambil model terakhir
    cursor.execute("SELECT id, model_path FROM training WHERE model_path IS NOT NULL ORDER BY id DESC LIMIT 1")
    model_row = cursor.fetchone()

    if request.method == "POST":
        action = request.form.get("action")

        # -------------------
        # UPLOAD & PREVIEW
        # -------------------
        if action == "preview":
            file = request.files.get("test_file")
            if not file:
                flash("File tidak ditemukan!", "danger")
                return redirect(request.url)

            filename = datetime.now().strftime("%Y%m%d%H%M%S_") + file.filename
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            try:
                os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
                file.save(filepath)
                # Load file preview
                if filename.lower().endswith('.csv'):
                    df = pd.read_csv(filepath)
                else:
                    df = pd.read_excel(filepath)
                preview = df

                # Simpan metadata ke DB
                cursor.execute(
                    "INSERT INTO testing (user_id, filename, result_path, created_at) VALUES (%s,%s,%s,%s)",
                    (session["user_id"], filename, None, datetime.now())
                )
                testing_id = cursor.lastrowid
                cursor.execute("SELECT * FROM testing WHERE id=%s", (testing_id,))
                last_testing = cursor.fetchone()
                flash("File berhasil diupload & disimpan. Siap untuk pengujian.", "success")
            except Exception as e:
                print("Error upload preview testing:", e)
                flash(f"Gagal menyimpan data: {e}", "danger")

        # -------------------
        # MULAI PENGUJIAN
        # -------------------
        elif action == "test":
            # refresh last_testing
            cursor.execute("SELECT * FROM testing ORDER BY id DESC LIMIT 1")
            last_testing = cursor.fetchone()

            if not last_testing or not last_testing.get("filename"):
                flash("Belum ada file testing. Upload & preview dulu.", "danger")
                return redirect(request.url)

            filepath = os.path.join(app.config["UPLOAD_FOLDER"], last_testing["filename"])
            if not os.path.isfile(filepath):
                flash("File testing terakhir tidak ditemukan!", "danger")
                return redirect(request.url)

            if not model_row or not model_row.get("model_path"):
                flash("Tidak ada model terlatih. Silakan train model terlebih dahulu.", "danger")
                return redirect(url_for("admin_train"))

            try:
                # Load data testing
                if filepath.lower().endswith('.csv'):
                    df = pd.read_csv(filepath)
                else:
                    df = pd.read_excel(filepath)

                # Preprocessing
                feature_cols = ['Open','High','Low','Close','Volume']
                target_col = 'Close'
                X, y, scaler_X, scaler_y = preprocess_data(df, feature_cols, target_col)
                X_test, y_test = create_dataset(X, y)

                # Load model terakhir
                model = load_model(model_row["model_path"])
                predictions = model.predict(X_test)
                predictions = scaler_y.inverse_transform(predictions)
                y_true = scaler_y.inverse_transform(y_test)

                # Prepare result dataframe
                time_step = X_test.shape[1]
                if 'Date' in df.columns:
                    dates = pd.to_datetime(df['Date']).iloc[time_step:].reset_index(drop=True)
                else:
                    dates = pd.date_range(start=datetime.today(), periods=len(y_true), freq='D')

                result_df = pd.DataFrame({
                    "Tanggal": dates.astype(str),
                    "Aktual": y_true.flatten(),
                    "Prediksi": predictions.flatten()
                })
                result_df["Error (%)"] = ((result_df["Prediksi"] - result_df["Aktual"]).abs() / result_df["Aktual"]) * 100

                # -------------------
                # HITUNG AKURASI KESELURUHAN
                # -------------------
                # toleransi = 1  # ±0.5%
                # akurasi = round(((result_df["Error (%)"] <= toleransi).mean()) * 100, 2)

                # Simpan ke CSV
                result_csv_path = os.path.join(app.config["UPLOAD_FOLDER"], f"result_{last_testing['filename']}")
                result_df.to_csv(result_csv_path, index=False)

                # Update DB testing row
                cursor.execute(
                    "UPDATE testing SET result_path=%s, training_id=%s WHERE id=%s",
                    (result_csv_path, model_row["id"], last_testing["id"])
                )

                # Buat grafik prediksi vs aktual
                graph_file_name = f"graph_test_{datetime.now().strftime('%Y%m%d%H%M%S')}.png"
                graph_file_path = os.path.join(GRAPH_FOLDER, graph_file_name)

                # plt.figure(figsize=(10,5))
                # plt.plot(result_df['Aktual'].values, label='Harga Aktual')
                # plt.plot(result_df['Prediksi'].values, label='Prediksi', linestyle='--')
                # plt.xlabel("Index")
                # plt.ylabel("Harga")
                # plt.title("Perbandingan Harga Aktual vs Prediksi (Close)")
                # plt.legend()
                # plt.tight_layout()
                # plt.savefig(graph_file_path)
                # plt.close()

                plt.figure(figsize=(12,6)) 
                fig, ax1 = plt.subplots(figsize=(12,6))

                ax1.plot(result_df['Aktual'], label='Harga Aktual', color='blue') 
                ax1.plot(result_df['Prediksi'], label='Prediksi', color='orange', linestyle='--') 
                ax1.set_xlabel("Index") 
                ax1.set_ylabel("Harga") 
                ax1.legend(loc='upper left')

                # ax2 = ax1.twinx() 
                # ax2.plot(result_df['Error (%)'], label='Error (%)', color='red', linestyle=':') 
                # ax2.set_ylabel("Error (%)") 
                # ax2.legend(loc='upper right')

                plt.title("Prediksi vs Aktual & Error (%)") 
                plt.tight_layout() 
                plt.savefig(graph_file_path) 
                plt.close()

            #     tables = result_df.to_html(classes="table table-striped table-sm", index=False)
            #     graph_file = f"graphs/{graph_file_name}"
            #     flash("Pengujian selesai dan hasil tersimpan.", "success")
            # except Exception as e:
            #     print("Error saat testing:", e)
            #     flash(f"Gagal saat pengujian: {e}", "danger")

                tables = result_df.to_html(classes="table table-striped table-sm", index=False) 
                graph_file = f"graphs/{graph_file_name}" 
                flash("Pengujian selesai dan hasil tersimpan.", "success") 
            except Exception as e: 
                print("Error saat testing:", e) 
                flash(f"Gagal saat pengujian: {e}", "danger")

    # Jika GET, tampilkan preview file testing terakhir
    elif last_testing and last_testing.get("filename"):
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], last_testing["filename"])
        if os.path.isfile(filepath):
            try:
                if filepath.lower().endswith('.csv'):
                    preview = pd.read_csv(filepath)
                else:
                    preview = pd.read_excel(filepath)
            except Exception as e:
                print("Error load preview last_testing:", e)

    return render_template(
        "test.html",
        preview=preview,
        tables=tables,
        graph_file=graph_file
        # akurasi=akurasi
    )



# -----------------------------
# ROUTE EVALUATION
# -----------------------------
@app.route("/admin/evaluation", methods=["GET", "POST"])
@login_required
@role_required("admin")
def admin_evaluation():
    last_testing = None
    test_data = None
    rmse = None
    mape = None
    accuracy = None

    # Ambil data testing terakhir
    cursor.execute("SELECT * FROM testing ORDER BY id DESC LIMIT 1")
    last_testing = cursor.fetchone()

    if request.method == "POST":
        action = request.form.get("action")

        if action == "show":
            if last_testing and last_testing.get("result_path"):
                try:
                    df = pd.read_csv(last_testing["result_path"])
                    # Gunakan Error (%) dari CSV
                    test_data = df.to_dict(orient="records")
                except Exception as e:
                    print("Error show evaluation:", e)
                    traceback.print_exc()
                    flash(f"Gagal membaca file hasil pengujian: {e}", "danger")

        elif action == "evaluate":
            if last_testing and last_testing.get("result_path"):
                try:
                    df = pd.read_csv(last_testing["result_path"])
                    
                    # Hitung RMSE dari Prediksi dan Aktual
                    rmse = np.sqrt(np.mean((df["Prediksi"] - df["Aktual"])**2))
                    
                    # Gunakan Error (%) dari CSV untuk MAPE rata-rata
                    mape = df["Error (%)"].mean()
                    accuracy = 100 - mape

                    # Data untuk tabel tetap ambil dari CSV
                    test_data = df.to_dict(orient="records")

                    # Simpan hasil evaluasi ke tabel evaluation
                    cursor.execute("""
                        INSERT INTO evaluation (testing_id, rmse, mape, akurasi, created_at)
                        VALUES (%s, %s, %s, %s, NOW())
                    """, (last_testing["id"], rmse, mape, accuracy))
                    db.commit()

                    flash("Evaluasi berhasil dihitung dan disimpan.", "success")
                except Exception as e:
                    print("Error evaluate:", e)
                    traceback.print_exc()
                    flash(f"Gagal menghitung evaluasi: {e}", "danger")

    return render_template(
        "evaluation.html",
        last_testing=last_testing,
        test_data=test_data,
        rmse=rmse,
        mape=mape,
        accuracy=accuracy
    )

# -----------------------------
# ROUTE PERBANDINGAN MODEL
# -----------------------------
@app.route("/admin/comparison", methods=["GET"])
@login_required
@role_required("admin")
def admin_comparison():
    # Ambil 3 data evaluasi terakhir + informasi model terkait
    cursor.execute("""
        SELECT e.rmse, e.mape, e.akurasi, e.created_at,
               tr.epochs, tr.learning_rate, tr.filename
        FROM evaluation e
        JOIN testing t ON e.testing_id = t.id
        JOIN training tr ON t.training_id = tr.id
        ORDER BY e.id DESC LIMIT 4
    """)
    comparison_data = cursor.fetchall()

    if not comparison_data:
        flash("Belum ada data evaluasi model untuk dibandingkan.", "warning")
        comparison_data = []

    return render_template("comparison.html", comparison_data=comparison_data)



@app.route("/user/dashboard")
@login_required
@role_required("user")
def user_dashboard():
    # ============ 1. Ambil evaluasi terakhir ==============
    cursor.execute("SELECT * FROM evaluation ORDER BY id DESC LIMIT 1")
    last_evaluation = cursor.fetchone()

    # ============ 2. Ambil parameter training terakhir =============
    cursor.execute("SELECT * FROM training ORDER BY id DESC LIMIT 1")
    training = cursor.fetchone()
    epoch = training["epochs"] if training else "–"
    learning_rate = training["learning_rate"] if training else "–"

    # ============ 3. Cari grafik terakhir di folder static/graphs ============
    graph_folder = os.path.join("static", "graphs")
    graph_file = None

    if os.path.exists(graph_folder):
        files = [f for f in os.listdir(graph_folder) if f.endswith(".png")]

        if files:
            # Ambil file dengan timestamp paling akhir
            files.sort(reverse=True)
            latest_graph = files[0]
            graph_file = f"graphs/{latest_graph}"
        else:
            flash("Belum ada grafik pengujian tersimpan.", "warning")
    else:
        flash("Folder grafik tidak ditemukan.", "danger")

    # ============ 4. Ambil hasil testing terakhir (CSV) =============
    testing_data = None
    if os.path.exists("static/results"):
        csv_files = [f for f in os.listdir("static/results") if f.endswith(".csv")]
        if csv_files:
            csv_files.sort(reverse=True)
            last_csv = os.path.join("static/results", csv_files[0])

            try:
                df = pd.read_csv(last_csv)
                df["Error(%)"] = (abs(df["Prediksi"] - df["Aktual"]) / df["Aktual"]) * 100

                testing_data = [
                    {
                        "display_date": row.get("Tanggal") or row.get("Date"),
                        "actual": row["Aktual"],
                        "predicted": row["Prediksi"],
                        "error_percentage": row["Error(%)"]
                    }
                    for _, row in df.iterrows()
                ]
            except Exception as e:
                flash(f"Gagal membaca CSV: {str(e)}", "danger")

    return render_template(
        "user_dashboard.html",
        last_evaluation=last_evaluation,
        testing_data=testing_data,
        graph_file=graph_file,
        epoch=epoch,
        learning_rate=learning_rate
    )





@app.route("/user/predict", methods=["GET", "POST"])
@login_required
@role_required("user")
def user_predict():
    uploaded_data = None
    result_data = None
    filename =  None

    if request.method == "POST":
        file = request.files.get("train_file")
        days = int(request.form.get("days", 7))

        if not file:
            flash("File tidak ditemukan!", "danger")
            return redirect(request.url)

        # Simpan file upload ke disk
        filename = datetime.now().strftime("%Y%m%d%H%M%S_") + file.filename
        upload_folder = app.config.get("UPLOAD_FOLDER", "uploads")
        os.makedirs(upload_folder, exist_ok=True)
        filepath = os.path.join(upload_folder, filename)
        file.save(filepath)

        try:
            # Load file dari path
            uploaded_df = load_file(filepath)

            # Ambil kolom asli user
            original_cols = ['Price','Close','High','Low','Open','Volume','Date']
            existing_cols = [col for col in original_cols if col in uploaded_df.columns]
            uploaded_data = uploaded_df[existing_cols].to_dict(orient="records")

            # Preprocess untuk prediksi
            X, y, scaler_X, scaler_y = preprocess_data(uploaded_df, ['Open','High','Low','Close','Volume'], 'Close')

            # Ambil model terakhir
            cursor.execute("SELECT id, model_path FROM training ORDER BY id DESC LIMIT 1")
            model_row = cursor.fetchone()
            if not model_row:
                flash("Tidak ada model tersedia. Hubungi admin.", "danger")
                return redirect(request.url)

            model = load_model(model_row["model_path"])
            last_sequence = X[-60:]
            preds = predict_future_days(model, last_sequence, scaler_X, scaler_y, days*2).flatten()

            # Buat tanggal prediksi (skip Sabtu & Minggu)
            last_date = pd.to_datetime(uploaded_df['Date'].iloc[-1])
            future_dates = pd.bdate_range(start=last_date, periods=days*2)[1:]  # mulai hari berikutnya
            future_dates = future_dates[:days]

            # Hasil prediksi
            result_df = pd.DataFrame({"Tanggal": future_dates, "Prediksi_Close": preds[:len(future_dates)]})
            result_data = result_df.to_dict(orient="records")

            # Simpan CSV hasil prediksi
            result_csv_path = os.path.join(upload_folder, f"predict_{filename}")
            result_df.to_csv(result_csv_path, index=False)

            # Simpan ke tabel prediction
            cursor.execute(
                "INSERT INTO prediction (user_id, filename, days, result_path) VALUES (%s,%s,%s,%s)",
                (session["user_id"], filename, days, result_csv_path)
            )
            db.commit()

            flash("Prediksi selesai. Hasil disimpan.", "success")

        except Exception as e:
            db.rollback()
            flash(f"Terjadi kesalahan: {str(e)}", "danger")
            return redirect(request.url)

    return render_template(
        "user_predict.html",
        uploaded_data=uploaded_data,
        result_data=result_data,
        filename=filename if request.method == "POST" else None
    )


# -----------------------------
# DOWNLOAD REPORT PDf dari hasil prediksi
# -----------------------------
@app.route("/user/predict/report/<filename>")
@login_required
@role_required("user")
def download_prediction_report(filename):
    upload_folder = app.config.get("UPLOAD_FOLDER", "uploads")
    file_path = os.path.join(upload_folder, f"predict_{filename}")
    print("🔍 Path laporan:", file_path)

    if not os.path.exists(file_path):
        flash("File hasil prediksi tidak ditemukan!", "danger")
        return redirect(url_for("user_predict"))

    df = pd.read_csv(file_path)

    # Buat PDF di memori
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter)
    styles = getSampleStyleSheet()
    elements = []

    elements.append(Paragraph("LAPORAN HASIL PREDIKSI SAHAM", styles["Title"]))
    elements.append(Spacer(1, 12))
    elements.append(Paragraph(f"Nama File Input: {filename}", styles["Normal"]))
    elements.append(Paragraph(f"Jumlah Hari Prediksi: {len(df)} hari", styles["Normal"]))
    elements.append(Paragraph(f"Tanggal Laporan: {datetime.now().strftime('%d %B %Y, %H:%M')}", styles["Normal"]))
    elements.append(Spacer(1, 12))
    elements.append(Paragraph("Berikut hasil prediksi harga penutupan (Close) saham:", styles["Normal"]))
    elements.append(Spacer(1, 8))

    data = [df.columns.tolist()] + df.values.tolist()
    table = Table(data, repeatRows=1)
    table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.lightblue),
        ('TEXTCOLOR', (0,0), (-1,0), colors.whitesmoke),
        ('ALIGN', (0,0), (-1,-1), 'CENTER'),
        ('GRID', (0,0), (-1,-1), 0.5, colors.grey),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE', (0,0), (-1,-1), 9)
    ]))
    elements.append(table)
    elements.append(Spacer(1, 12))
    elements.append(Paragraph("Catatan: Data di atas merupakan hasil prediksi menggunakan model LSTM. Nilai bersifat estimasi dan dapat berbeda dari harga aktual di pasar.", styles["Italic"]))

    doc.build(elements)
    buffer.seek(0)

    return send_file(buffer, as_attachment=True, download_name="Laporan_Prediksi_Saham.pdf", mimetype="application/pdf")

# -----------------------------
if __name__ == "__main__":
    app.run(debug=True)
