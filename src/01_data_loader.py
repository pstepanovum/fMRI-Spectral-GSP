import os
import zipfile
import glob

TARGET_DIR = "YOUR_DATA_DIRECTORY_HERE"

# Pattern to find the specific zip files
FILE_PATTERN = "*_Task3TRecommended.zip"
DRY_RUN = False

def process_archives():
    # Find all matching zip files
    search_path = os.path.join(TARGET_DIR, FILE_PATTERN)
    zip_files = glob.glob(search_path)
    zip_files.sort()

    if not zip_files:
        print(f"No files found matching {FILE_PATTERN} in {TARGET_DIR}")
        return

    print(f"Found {len(zip_files)} zip files. Starting sequential processing...")
    print("Logic: Unzip ONE -> Delete ONE -> Repeat.\n")
    
    count = 0
    total = len(zip_files)

    for zip_path in zip_files:
        count += 1
        filename = os.path.basename(zip_path)
        print(f"[{count}/{total}] Processing: {filename}")

        if DRY_RUN:
            print(f"   [SIMULATION] Would extract {filename} and then delete it.")
            continue

        try:
            # 1. EXTRACT
            print("   -> Extracting... (this may take time)", end='', flush=True)
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(TARGET_DIR)
            print(" Done.")

            # 2. DELETE (Only happens if Step 1 succeeds)
            print("   -> Deleting zip to free space...", end='', flush=True)
            os.remove(zip_path)
            print(" Deleted.")

        except zipfile.BadZipFile:
            print(f"\n   [ERROR] {filename} is corrupted! File was NOT deleted.")
        except Exception as e:
            print(f"\n   [ERROR] Issue with {filename}: {e}")
            print("   File was NOT deleted.")

    print("\n--- JOB FINISHED ---")

if __name__ == "__main__":
    process_archives()