import os

data_dir = "YOUR_DATA_DIRECTORY_HERE"

# We will pick one subject that we know exists
subject = "100408"

# Construct the path to the Motor task results
task_path = os.path.join(data_dir, subject, "MNINonLinear", "Results", "tfMRI_MOTOR_LR")
# Try RL if LR doesn't exist
if not os.path.exists(task_path):
    task_path = os.path.join(data_dir, subject, "MNINonLinear", "Results", "tfMRI_MOTOR_RL")

print(f"Checking folder: {task_path}")

if os.path.exists(task_path):
    print("\nCONTENTS OF FOLDER:")
    files = os.listdir(task_path)
    for f in files:
        print(f" - {f}")
else:
    print("\nERROR: The folder itself does not exist!")
    # Check parent
    parent = os.path.join(data_dir, subject, "MNINonLinear", "Results")
    print(f"Checking parent: {parent}")
    if os.path.exists(parent):
        print("Parent 'Results' folder contents:")
        print(os.listdir(parent))