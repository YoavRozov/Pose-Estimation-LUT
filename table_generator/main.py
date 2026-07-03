import vector_vision

def main():
    config_path = "D:\\FRC\\Programming\\Repos\\Pose-Estimation-LUT\\table_generator\\config\\configuration.yaml"
    vector_vision.generate_lut(config_path)
    vector_vision.visualize_dataset(5, config_path, vector_vision.VisualizationMode.INTERACTIVE)

if __name__ == "__main__":
    main()