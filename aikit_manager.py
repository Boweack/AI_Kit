import os
import subprocess
import glob
import time

class AIKitManager:
    def __init__(self):
        self.base_dir = r"C:\Users\bowes\Downloads\AI_Kit_Code"
        self.training_scripts = []
        self.evaluation_scripts = []
        self.splitter_scripts = []
        self.datasets = []
        self.results = []
        self.scan_directories()

    # Scan directories for scripts, datasets, and results
    def scan_directories(self):
        self.training_scripts.clear()
        self.evaluation_scripts.clear()
        self.splitter_scripts.clear()
        self.datasets.clear()
        self.results.clear()
    
        # Scripts directory (main directory)
        main_dir = self.base_dir
        utils_dir = os.path.join(self.base_dir, "utils")
        training_dir = os.path.join(self.base_dir, "training")
        data_dir = os.path.join(self.base_dir, "data")
        results_dir = os.path.join(self.base_dir, "results")

        # Find training scripts (train_*.py)
        if os.path.exists(training_dir):
            self.training_scripts = glob.glob(os.path.join(training_dir, "train_*.py"))
        
        # Find evaluation scripts (eval_*.py)
        if os.path.exists(utils_dir):
            self.evaluation_scripts = glob.glob(os.path.join(utils_dir, "eval_*.py"))
        
        # Find data splitter scripts (data_splitter_*.py)
        if os.path.exists(utils_dir):
            self.splitter_scripts = glob.glob(os.path.join(utils_dir, "data_splitter_*.py"))
        
        # Find results
        if os.path.exists(results_dir):
            for ext in ["*.png", "*.jpg", "*.jpeg", "*.npz", "*.pkl", "*.json", "*.csv"]:
                self.results.extend(glob.glob(os.path.join(results_dir, ext)))
        
        # Find datasets (both original and split)
        if os.path.exists(data_dir):
            for item in os.listdir(data_dir):
                item_path = os.path.join(data_dir, item)
                if os.path.isdir(item_path):
                    self.datasets.append(item_path)

    # Show current status of available scripts and data
    def show_status(self):
        print(f"\nYou have {len(self.training_scripts)} training scripts available")
        print(f"You have {len(self.evaluation_scripts)} evaluation scripts available")
        print(f"You have {len(self.splitter_scripts)} data splitter scripts available")
        print(f"You have {len(self.datasets)} datasets available")
        print(f"You have {len(self.results)} results available")

    # Select and run a training script
    def select_training(self):  
        if not self.training_scripts:
            print("No training scripts found.")
            return
        
        print("\nAvailable training scripts:")
        for i, script in enumerate(self.training_scripts):
            script_name = os.path.basename(script)
            print(f"{i+1}: {script_name}")

        try:
            choice = int(input(f"\nSelect script (1-{len(self.training_scripts)}): ")) - 1
            if 0 <= choice < len(self.training_scripts):
                self.run_script(self.training_scripts[choice])
        except ValueError:
            print("Invalid input. Please enter a number.")

    # Select and run an evaluation script
    def select_evaluation(self):
        if not self.evaluation_scripts:
            print("No evaluation scripts found.")
            return
        
        print("\nAvailable evaluation scripts:")
        for i, script in enumerate(self.evaluation_scripts):
            script_name = os.path.basename(script)
            print(f"{i+1}: {script_name}")
        
        try:
            choice = int(input(f"\nSelect evaluation script (1-{len(self.evaluation_scripts)}): ")) - 1
            if 0 <= choice < len(self.evaluation_scripts):
                self.run_script(self.evaluation_scripts[choice])
        except ValueError:
            print("Invalid input. Please enter a number.")

    # Run data splitter to prepare datasets
    def run_data_splitter(self):
        if not self.splitter_scripts:
            print("No data splitter scripts found.")
            return
        
        print("\nAvailable data splitter scripts:")
        for i, script in enumerate(self.splitter_scripts):
            script_name = os.path.basename(script)
            dataset_name = script_name.replace("data_splitter_", "").replace(".py", "")
            print(f"{i+1}: {dataset_name}")
        
        try:
            choice = int(input(f"\nSelect dataset to split (1-{len(self.splitter_scripts)}): ")) - 1
            if 0 <= choice < len(self.splitter_scripts):
                print("\nWarning: This will create a new split of the dataset.")
                confirm = input("Continue? (y/n): ")
                if confirm.lower() == 'y':
                    self.run_script(self.splitter_scripts[choice])
                    # Rescan to update dataset list
                    self.scan_directories()
        except ValueError:
            print("Invalid input. Please enter a number.")

    # View comparison of results
    def compare_results(self):        
        print("\nAvailable results:")
        for i, result in enumerate(self.results):
            result_name = os.path.basename(result)
            file_size = os.path.getsize(result)
            file_size_kb = file_size / 1024
            print(f"{i+1}: {result_name} ({file_size_kb:.1f} KB)")
        
        print("\nNote: Use external tools to view/compare these results files.")

    # View available datasets
    def view_datasets(self):
        print("\nAvailable datasets:")
        original_datasets = []
        split_datasets = []
        
        for dataset in self.datasets:
            dataset_name = os.path.basename(dataset)
            if "_split" in dataset_name:
                split_datasets.append(dataset_name)
            else:
                original_datasets.append(dataset_name)
        
        print("\nOriginal datasets:")
        for i, dataset in enumerate(sorted(original_datasets)):
            print(f"  - {dataset}")
        
        print("\nSplit datasets (ready for training):")
        for i, dataset in enumerate(sorted(split_datasets)):
            print(f"  - {dataset}")

    # Run a Python script
    def run_script(self, script_path):
        script_name = os.path.basename(script_path)
        print(f"\nRunning script: {script_name}")
        print("-" * 50)
        
        try:
            # Run the script and display output in real-time
            process = subprocess.Popen(
                ['python', script_path],
                cwd=self.base_dir,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1
            )
            
            # Print output as it comes
            for line in process.stdout:
                print(line, end='')
            
            process.wait()
            
            if process.returncode == 0:
                print("\nScript completed")
            else:
                print(f"\nScript exited with error code: {process.returncode}")
                
        except Exception as e:
            print(f"\nError running script: {str(e)}")

    # Display main menu
    def show_menu(self):
        print("\n" + "="*50)
        print("AI Kit Manager - Medical Image Classification")
        print("="*50)
        self.show_status()
        print("\n1: Prepare dataset (run data splitter)")
        print("2: Train model")
        print("3: Evaluate model")
        print("4: View datasets")
        print("5: View results")
        print("6: Refresh")
        print("7: Exit")
    
    # Main application loop
    def run(self):
        print("Welcome to AI Kit Manager!")
        print("This tool helps you train and evaluate medical image classification models.")
        
        while True:
            self.show_menu()
            try:
                choice = input("\nEnter your choice (1-7): ")
                
                if choice == "1":
                    self.run_data_splitter()
                    input("\nPress Enter to continue...")
                    
                elif choice == "2":
                    self.select_training()
                    input("\nPress Enter to continue...")
                    
                elif choice == "3":
                    self.select_evaluation()
                    input("\nPress Enter to continue...")
                    
                elif choice == "4":
                    self.view_datasets()
                    input("\nPress Enter to continue...")
                    
                elif choice == "5":
                    self.compare_results()
                    input("\nPress Enter to continue...")
                    
                elif choice == "6":
                    print("Refreshing...")
                    self.scan_directories()
                    
                elif choice == "7":
                    print("\nApp exit")
                    break
                    
                else:
                    print("\nInvalid choice. Please enter 1-7.")
                    
            except KeyboardInterrupt:
                print("\n\nExiting...")
                break
            except Exception as e:
                print(f"\nError: {str(e)}")
                input("Press Enter to continue...")

def main():
    manager = AIKitManager()
    manager.run()

if __name__ == "__main__":
    main()