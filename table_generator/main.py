from pathlib import Path

import vector_vision

def main():
    config_path = Path(__file__).parent / "config" / "configuration.yaml"
    if vector_vision.generate_lut(config_path):
        vector_vision.visualize_dataset(5, config_path, vector_vision.VisualizationMode.INTERACTIVE)

if __name__ == "__main__":
    main()