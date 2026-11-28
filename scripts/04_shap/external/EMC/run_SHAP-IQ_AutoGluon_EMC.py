from enigma_sleep_cognition.paths import PROJECT_ROOT, REPO_ROOT
import os
from pathlib import Path
import subprocess


# Function to run the Python script using subprocess
def run_script(script_path, feature, target, log_file):
    with open(log_file, 'a') as log:  # Open the log file in append mode
        cmd = ["python3", script_path, feature, target]

        # Write a header for better log readability
        log.write(f"\n\n=== Running script for feature: {feature}, target: {target} ===\n")

        # Run the command and capture the output in the log file
        try:
            subprocess.run(cmd, stdout=log, stderr=log, check=True)
        except subprocess.CalledProcessError as e:
            log.write(f"\nError occurred while running: {cmd}\n")
            log.write(str(e) + "\n")


# Main execution
def main():
    # Define the path to the Python script and log directory
    script_path = REPO_ROOT + '/scripts/04_shap/external/EMC/SHAP-IQ_AutoGluon_EMC.py'  # Update the path to your script
    log_dir = PROJECT_ROOT + '/Code/Out-of-sample_validation/combined_logs/EMC'  # Update the path to your log directory

    # Create the log directory if it does not exist
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    # Define the combinations of features and the target variable
    feature_combines = ['Sleep_Cov']
    targets = ['Stroop']

    # Loop over the feature combinations and run the script
    for feature in feature_combines:
        for target in targets:
            log_file = os.path.join(log_dir, f'{target}_{feature}_log.txt')
            print(f'Running script for feature: {feature}, target: {target}')
            run_script(script_path, feature, target, log_file)


if __name__ == '__main__':
    main()
