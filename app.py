import streamlit as st
import sqlite3
import os
import datetime
import torch
import base64
import io
import hashlib
from PIL import Image, ImageDraw, ImageFont
import pandas as pd
from sentence_transformers import SentenceTransformer, util
from transformers import BlipProcessor, BlipForConditionalGeneration

# --- 1. CONFIGURATION & ABSOLUTE PATHS ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Renamed database to match the new project title
DB_NAME = os.path.join(BASE_DIR, "ai_image_system.db") 
IMAGE_FOLDER = os.path.join(BASE_DIR, "my_database")
os.makedirs(IMAGE_FOLDER, exist_ok=True)

# --- 2. SECURITY & UTILITIES ---
def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def get_user_dir(username):
    user_dir = os.path.join(IMAGE_FOLDER, username)
    os.makedirs(user_dir, exist_ok=True)
    return user_dir

def bootstrap_demo_data(c, conn):
    """Automatically generates a demo image so the portfolio app is never empty on Hugging Face."""
    c.execute("SELECT COUNT(*) FROM images")
    if c.fetchone()[0] == 0:
        admin_dir = get_user_dir("admin")
        demo_img_path = os.path.join(admin_dir, "demo_system_image.jpg")
        
        img = Image.new('RGB', (400, 300), color = (41, 128, 185))
        d = ImageDraw.Draw(img)
        d.text((50, 130), "AI Image System Demo", fill=(255, 255, 255))
        img.save(demo_img_path)
        
        c.execute("INSERT INTO images (username, file_name, ai_description) VALUES (?,?,?)", 
                  ("admin", "demo_system_image.jpg", "a blue computer screen with text that says ai image system demo"))
        c.execute("INSERT INTO history (username, timestamp, query, result_file, score) VALUES (?,?,?,?,?)",
                  ("admin", datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "System Bootstrap", "demo_system_image.jpg", 1.0))
        conn.commit()

def init_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users 
                 (username TEXT PRIMARY KEY, password TEXT, security_phrase TEXT, role TEXT)''')
    c.execute('''CREATE TABLE IF NOT EXISTS images 
                 (id INTEGER PRIMARY KEY, username TEXT, file_name TEXT, ai_description TEXT)''')
    c.execute('''CREATE TABLE IF NOT EXISTS history 
                 (id INTEGER PRIMARY KEY, username TEXT, timestamp TEXT, query TEXT, result_file TEXT, score REAL)''')
    
    c.execute("INSERT OR IGNORE INTO users (username, password, security_phrase, role) VALUES (?,?,?,?)", 
              ("admin", hash_password("admin123"), "masterkey", "admin"))
    
    bootstrap_demo_data(c, conn)
    conn.commit(); conn.close()

# --- 3. AUTHENTICATION SCREENS ---
def auth_screen():
    st.markdown("<h1 style='text-align: center;'>🛡️ AI Image Identification & Retrieval System</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center;'>Multi-Tenant Isolated AI Environment</p>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 1.5, 1])
    with col2:
        tab1, tab2, tab3 = st.tabs(["🔐 Login", "📝 Sign Up", "🔄 Reset Password"])
        
        with tab1:
            st.info("Demo Credentials -> Username: **admin** | Password: **admin123**")
            with st.form("login_form"):
                log_user = st.text_input("Username")
                log_pass = st.text_input("Password", type="password")
                if st.form_submit_button("Secure Login", use_container_width=True):
                    conn = sqlite3.connect(DB_NAME); c = conn.cursor()
                    c.execute("SELECT role FROM users WHERE username=? AND password=?", (log_user, hash_password(log_pass)))
                    user_role = c.fetchone()
                    conn.close()
                    
                    if user_role:
                        st.session_state['logged_in'] = True
                        st.session_state['username'] = log_user
                        st.session_state['role'] = user_role[0]
                        st.rerun()
                    else:
                        st.error("❌ Invalid Username or Password")
                        
        with tab2:
            with st.form("signup_form"):
                new_user = st.text_input("Choose Username")
                new_pass = st.text_input("Choose Password", type="password")
                sec_phrase = st.text_input("Security Phrase (Used for password resets)")
                if st.form_submit_button("Create Account", use_container_width=True):
                    if new_user and new_pass and sec_phrase:
                        try:
                            conn = sqlite3.connect(DB_NAME); c = conn.cursor()
                            c.execute("INSERT INTO users (username, password, security_phrase, role) VALUES (?,?,?,?)", 
                                      (new_user, hash_password(new_pass), sec_phrase, "user"))
                            conn.commit(); conn.close()
                            st.success("✅ Account created! Please log in.")
                        except sqlite3.IntegrityError:
                            st.error("❌ Username already exists. Choose another.")
                    else:
                        st.error("⚠️ All fields are required.")
                        
        with tab3:
            with st.form("reset_form"):
                res_user = st.text_input("Target Username")
                res_sec = st.text_input("Your Security Phrase")
                res_new = st.text_input("New Password", type="password")
                if st.form_submit_button("Reset Password", use_container_width=True):
                    conn = sqlite3.connect(DB_NAME); c = conn.cursor()
                    c.execute("SELECT * FROM users WHERE username=? AND security_phrase=?", (res_user, res_sec))
                    if c.fetchone():
                        c.execute("UPDATE users SET password=? WHERE username=?", (hash_password(res_new), res_user))
                        conn.commit()
                        st.success("✅ Password reset successful. You can now log in.")
                    else:
                        st.error("❌ Invalid Username or Security Phrase.")
                    conn.close()

def logout():
    st.session_state['logged_in'] = False
    st.session_state['username'] = None
    st.session_state['role'] = None

# --- 4. AI ENGINES ---
@st.cache_resource
def load_ai_models():
    search_model = SentenceTransformer('clip-ViT-B-32')
    label_proc = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    label_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    return search_model, label_proc, label_model

if st.session_state.get('logged_in', False):
    search_ai, label_proc, label_ai = load_ai_models()

# --- 5. CORE UTILITIES ---
def auto_label(image_path):
    raw_image = Image.open(image_path).convert('RGB')
    inputs = label_proc(raw_image, return_tensors="pt")
    out = label_ai.generate(**inputs)
    return label_proc.decode(out[0], skip_special_tokens=True)

def get_thumbnail_base64(img_path):
    try:
        if not os.path.exists(img_path): return None
        img = Image.open(img_path)
        img.thumbnail((150, 150))
        buffered = io.BytesIO()
        if img.mode != 'RGB': img = img.convert('RGB')
        img.save(buffered, format="JPEG")
        img_str = base64.b64encode(buffered.getvalue()).decode()
        return f"data:image/jpeg;base64,{img_str}"
    except Exception as e:
        return None

def get_user_stats(username):
    try:
        conn = sqlite3.connect(DB_NAME); c = conn.cursor()
        c.execute("SELECT COUNT(*) FROM images WHERE username=?", (username,))
        img_count = c.fetchone()[0]
        c.execute("SELECT COUNT(*) FROM history WHERE username=?", (username,))
        search_count = c.fetchone()[0]
        conn.close()
        return img_count, search_count
    except: return 0, 0

# --- 6. UI INITIALIZATION & ROUTING ---
st.set_page_config(page_title="AI Image Identification & Retrieval", layout="wide")
init_db()

if 'logged_in' not in st.session_state:
    st.session_state['logged_in'] = False

if not st.session_state['logged_in']:
    auth_screen()
else:
    # --- 7. ISOLATED WORKSPACE ---
    USERNAME = st.session_state['username']
    USER_ROLE = st.session_state.get('role', 'user')
    USER_DIR = get_user_dir(USERNAME)

    st.sidebar.title("🛡️ AI Image ID & Retrieval")
    st.sidebar.write(f"👤 User: **{USERNAME}**")
    if USER_ROLE == "admin":
        st.sidebar.caption("🔑 Admin Privileges Active")
    st.sidebar.button("🚪 Logout", on_click=logout, use_container_width=True)
    st.sidebar.divider()

    menu_items = ["Search Console"]
    if USER_ROLE == "admin":
        menu_items.append("Global Admin Dashboard")
    menu_items.extend(["Live ID (Camera)", "Bulk Ingestion", "Label Editor", "Audit History", "Workspace Management"])

    mode = st.sidebar.radio("Navigation Menu", menu_items, key="menu_option")

    img_count, search_count = get_user_stats(USERNAME)
    st.sidebar.divider()
    st.sidebar.metric("Your Indexed Images", img_count)
    st.sidebar.metric("Your AI Inferences", search_count)

    # A. GLOBAL ADMIN DASHBOARD 
    if mode == "Global Admin Dashboard":
        st.header("🌍 Global System Analytics")
        st.write("Platform-wide aggregated metrics. Individual user files remain private.")
        
        conn = sqlite3.connect(DB_NAME)
        total_users = pd.read_sql_query("SELECT COUNT(*) FROM users", conn).iloc[0, 0]
        total_images = pd.read_sql_query("SELECT COUNT(*) FROM images", conn).iloc[0, 0]
        total_inferences = pd.read_sql_query("SELECT COUNT(*) FROM history", conn).iloc[0, 0]
        
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Registered Users", total_users)
        col2.metric("Platform Images Indexed", total_images)
        col3.metric("Platform AI Inferences", total_inferences)
        st.divider()
        
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("📊 Image Indexing by User")
            img_stats = pd.read_sql_query("SELECT username, COUNT(id) as Total_Images FROM images GROUP BY username", conn)
            if not img_stats.empty: st.bar_chart(img_stats.set_index('username'))
            else: st.info("No indexing data available.")
                
        with c2:
            st.subheader("📈 AI Activity by User")
            hist_stats = pd.read_sql_query("SELECT username, COUNT(id) as Total_Searches FROM history GROUP BY username", conn)
            if not hist_stats.empty: st.bar_chart(hist_stats.set_index('username'))
            else: st.info("No inference data available.")
        conn.close()

    # B. SEARCH CONSOLE
    elif mode == "Search Console":
        st.header("🔍 Personal Search Console")
        query = st.text_input("Search your private vault...", placeholder="e.g., A red car...")
        if query:
            img_files = [f for f in os.listdir(USER_DIR) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
            if not img_files:
                st.warning("Your vault is empty. Upload images first.")
            else:
                img_paths = [os.path.join(USER_DIR, f) for f in img_files]
                img_embs = search_ai.encode([Image.open(p) for p in img_paths], convert_to_tensor=True)
                query_emb = search_ai.encode(query, convert_to_tensor=True)
                hits = util.semantic_search(query_emb, img_embs, top_k=1)[0]
                best_file = img_files[hits[0]['corpus_id']]
                
                conn = sqlite3.connect(DB_NAME); c = conn.cursor()
                c.execute("SELECT ai_description FROM images WHERE username=? AND file_name=?", (USERNAME, best_file))
                db_res = c.fetchone()
                
                if db_res:
                    description = db_res[0]
                else:
                    with st.spinner("Missing metadata. Auto-labeling..."):
                        description = auto_label(os.path.join(USER_DIR, best_file))
                        c.execute("INSERT INTO images (username, file_name, ai_description) VALUES (?,?,?)", 
                                  (USERNAME, best_file, description))
                
                c.execute("INSERT INTO history (username, timestamp, query, result_file, score) VALUES (?,?,?,?,?)",
                          (USERNAME, datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), query, best_file, hits[0]['score']))
                conn.commit(); conn.close()

                c1, c2 = st.columns(2)
                with c1: st.image(img_paths[hits[0]['corpus_id']], use_container_width=True)
                with c2:
                    st.subheader("AI Identification Report")
                    st.write(f"**File:** `{best_file}`")
                    st.write(f"**Description:** {description}")
                    st.progress(hits[0]['score'], text=f"Confidence: {hits[0]['score']:.2f}")

    # C. LIVE ID CAMERA
    elif mode == "Live ID (Camera)":
        st.header("📸 Secure Real-Time Capture")
        cam_file = st.camera_input("Scan Object")
        if cam_file:
            img = Image.open(cam_file)
            fname = f"cam_{datetime.datetime.now().strftime('%H%M%S')}.jpg"
            path = os.path.join(USER_DIR, fname)
            img.save(path)
            with st.spinner("Analyzing..."):
                label = auto_label(path)
                conn = sqlite3.connect(DB_NAME); c = conn.cursor()
                c.execute("INSERT INTO images (username, file_name, ai_description) VALUES (?,?,?)", (USERNAME, fname, label))
                c.execute("INSERT INTO history (username, timestamp, query, result_file, score) VALUES (?,?,?,?,?)",
                          (USERNAME, datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "Live Capture", fname, 1.0))
                conn.commit(); conn.close()
                st.success(f"**Identified:** {label.capitalize()}")
                st.image(img, use_container_width=True)

    # D. BULK INGESTION
    elif mode == "Bulk Ingestion":
        st.header("🚀 Private Bulk Ingestion")
        uploaded_files = st.file_uploader("Upload images to your vault", accept_multiple_files=True)
        if uploaded_files and st.button("Start AI Indexing"):
            pb = st.progress(0)
            conn = sqlite3.connect(DB_NAME); c = conn.cursor()
            for i, up_file in enumerate(uploaded_files):
                path = os.path.join(USER_DIR, up_file.name)
                with open(path, "wb") as f: f.write(up_file.getbuffer())
                label = auto_label(path)
                c.execute("INSERT INTO images (username, file_name, ai_description) VALUES (?,?,?)", (USERNAME, up_file.name, label))
                c.execute("INSERT INTO history (username, timestamp, query, result_file, score) VALUES (?,?,?,?,?)",
                          (USERNAME, datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "Bulk Upload", up_file.name, 1.0))
                pb.progress((i + 1) / len(uploaded_files))
            conn.commit(); conn.close()
            st.success("Indexing Complete!")

        st.divider()
        st.subheader("📂 Your Image Library")
        conn = sqlite3.connect(DB_NAME)
        lib_df = pd.read_sql_query("SELECT file_name as 'File', ai_description as 'AI Label' FROM images WHERE username=?", conn, params=(USERNAME,))
        conn.close()
        
        if not lib_df.empty:
            lib_df['Thumbnail'] = lib_df['File'].apply(lambda x: get_thumbnail_base64(os.path.join(USER_DIR, x)))
            st.dataframe(lib_df, column_config={"Thumbnail": st.column_config.ImageColumn("Image")}, use_container_width=True, hide_index=True)

    # E. LABEL EDITOR
    elif mode == "Label Editor":
        st.header("✏️ Personal Label Editor")
        conn = sqlite3.connect(DB_NAME)
        df = pd.read_sql_query("SELECT id, file_name, ai_description FROM images WHERE username=?", conn, params=(USERNAME,))
        conn.close()
        
        if not df.empty:
            df['Thumbnail'] = df['file_name'].apply(lambda x: get_thumbnail_base64(os.path.join(USER_DIR, x)))
            edited_df = st.data_editor(
                df,
                column_config={
                    "id": st.column_config.NumberColumn("ID", disabled=True),
                    "file_name": st.column_config.TextColumn("File Name", disabled=True),
                    "Thumbnail": st.column_config.ImageColumn("Preview"),
                    "ai_description": st.column_config.TextColumn("Description (Editable)")
                },
                hide_index=True, use_container_width=True
            )
            if st.button("💾 Save Revisions"):
                conn = sqlite3.connect(DB_NAME); c = conn.cursor()
                for index, row in edited_df.iterrows():
                    c.execute("UPDATE images SET ai_description=? WHERE id=? AND username=?", (row['ai_description'], row['id'], USERNAME))
                conn.commit(); conn.close()
                st.success("Labels updated successfully!")
        else:
            st.info("No images available to edit.")

    # F. AUDIT HISTORY
    elif mode == "Audit History":
        st.header("🕒 Personal Audit Trail")
        conn = sqlite3.connect(DB_NAME)
        df = pd.read_sql_query("SELECT * FROM history WHERE username=? ORDER BY id DESC", conn, params=(USERNAME,))
        conn.close()
        if not df.empty:
            for idx, row in df.iterrows():
                with st.expander(f"🔍 {row.get('query')} | {row.get('timestamp')}"):
                    c1, c2 = st.columns([1, 2])
                    path = os.path.join(USER_DIR, str(row.get('result_file', '')))
                    if os.path.exists(path): c1.image(path, use_container_width=True)
                    c2.write(f"**Confidence:** {row.get('score', 0.0):.2f}")
                    c2.write(f"**File:** `{row.get('result_file')}`")

    # G. SYSTEM MANAGEMENT
    elif mode == "Workspace Management":
        st.header("⚙️ Workspace Management")
        st.warning(f"This will delete all images and history for user: **{USERNAME}**. Other users will not be affected.")
        if st.button("🔥 Clear My Workspace"):
            conn = sqlite3.connect(DB_NAME); c = conn.cursor()
            c.execute("DELETE FROM images WHERE username=?", (USERNAME,))
            c.execute("DELETE FROM history WHERE username=?", (USERNAME,))
            conn.commit(); conn.close()
            
            for f in os.listdir(USER_DIR): 
                try: os.remove(os.path.join(USER_DIR, f))
                except: pass
            st.success("Your workspace has been cleared."); st.rerun()


            