import os
import sqlite3
import subprocess
import sys

# Path to your SQLite database
DB_PATH = "district_maps.db"

# ---------------- DATABASE SCHEMA ---------------- #
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS district_images (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            district TEXT NOT NULL,
            feature TEXT,
            image BLOB NOT NULL,
            UNIQUE(district, feature)
        );
    """)
    # Add missing column if table was older
    cur.execute("PRAGMA table_info(district_images);")
    cols = [c[1] for c in cur.fetchall()]
    if "feature" not in cols:
        cur.execute("ALTER TABLE district_images ADD COLUMN feature TEXT;")
    conn.commit()
    conn.close()
    print("✅ Database ready.")


# ---------------- FILE HELPERS ---------------- #
def convert_to_binary(path):
    with open(path, "rb") as f:
        return f.read()


def insert_image_blob(district, feature, path):
    if not os.path.exists(path):
        print(f"⚠️ Skipping insert: file not found → {path}")
        return
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
    INSERT OR REPLACE INTO district_images (district, feature, image)
    VALUES (?, ?, ?);
    """, (district, feature.lower(), sqlite3.Binary(convert_to_binary(path))))

    conn.commit()
    conn.close()
    print(f"✅ Stored ({district}, {feature}) in DB.")


def export_from_db(district, feature, out_path):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT image FROM district_images WHERE district=? AND feature=?", (district, feature))
    result = cur.fetchone()
    conn.close()
    if not result:
        print(f"⚠️ No record found for {district}/{feature}")
        return
    with open(out_path, "wb") as f:
        f.write(result[0])
    print(f"🖼️ Exported record to {out_path}")


# ---------------- SCRIPT EXECUTION ---------------- #
def run_script(script_name, cwd):
    """Execute a script in its directory, with live stderr/stdout capture."""
    script_path = os.path.join(cwd, script_name)
    if not os.path.exists(script_path):
        print(f"❌ Missing script: {script_path}")
        return False
    print(f"\n🚀 Running {script_name} in {cwd}")
    result = subprocess.run([sys.executable, script_path], cwd=cwd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"⚠️ Error running {script_name}:\n{result.stderr}")
        return False
    print(f"✅ Completed {script_name}")
    return True


# ---------------- PIPELINE LOGIC ---------------- #
def process_district(district):
    base_dir = os.getcwd()
    print(f"🎯 Starting pipeline for: {district}")
    init_db()

    # Define your 3 scripts
    pipeline_dir = base_dir  # all scripts in same folder

    # Step 1: PDF cropper
    step1_out = os.path.join(pipeline_dir, "cropped_rectangle.png")
    if run_script("pdf_rect_cropper.py", pipeline_dir) and os.path.exists(step1_out):
        insert_image_blob(district, "cropped", step1_out)
    else:
        print(f"❌ Step 1 failed: {step1_out} not found.")
        return

    # Step 2: Color detection — depends on cropped_rectangle.png
    step2_out = os.path.join(pipeline_dir, "annotated_image.png")
    step2_txt = os.path.join(pipeline_dir, "result.txt")
    if not os.path.exists(step1_out):
        print("⚠️ Missing cropped input for Step 2.")
        return

    if run_script("colour_detection.py", pipeline_dir) and os.path.exists(step2_out):
        insert_image_blob(district, "color", step2_out)
    else:
        print(f"⚠️ Step 2 output missing: {step2_out}")

    # Step 3: Feature extraction — depends on result.txt
    features_folder = os.path.join(pipeline_dir, "extracted_features")
    summary_csv = os.path.join(features_folder, "summary_report.csv")

    if not os.path.exists(step2_txt):
        print("⚠️ Missing result.txt for Step 3.")
        return

    if run_script("feature_extraction.py", pipeline_dir) and os.path.exists(summary_csv):
        insert_image_blob(district, "features", summary_csv)
    else:
        print(f"⚠️ Step 3 output not found: {summary_csv}")

    print(f"\n✅ All stages completed successfully for {district}!")


# ---------------- MAIN ENTRY ---------------- #
if __name__ == "__main__":
    test_district = "Perambalur"
    process_district(test_district)

    # Optional verification
    export_from_db(test_district, "cropped", "retrieved_cropped.png")
