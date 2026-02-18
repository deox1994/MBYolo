import os
import argparse
from ultralytics import YOLO

def trainModel(modelName: str, modelScale: str, yamlpath: str, transf: bool):
	
    """if modelName == 'mbyolo':
        
    elif modelName == 'yolov5' or modelName == 'yolov8' or modelName == 'yolov9' or modelName == 'yolov10' or modelName == 'yolov11':
        
    else:
        print("Invalid model type. Please choose 'mbyolo' for MB-YOLO model or .")
        return"""
 
    archsPath = os.path.join('models', 'architectures')
    weightsPath = os.path.join('models', 'weights')
    if modelName == 'yolov5':
        architecture = os.path.join(archsPath, modelName + modelScale + '.yaml')
        weights = os.path.join(weightsPath, modelName + modelScale + 'u.pt') if transf else None
    else:
        architecture = os.path.join(archsPath, modelName + modelScale + '.yaml')
        weights = os.path.join(weightsPath, modelName + modelScale + '.pt') if transf else None
    
    model = YOLO(architecture).load(weights) if transf else YOLO(architecture)

    model.train(workers=1, device=0, data=yamlpath, epochs=5, lr0=0.01, lrf=0.01, momentum=0.937, batch=16, optimizer='SGD', plots =True, deterministic = False, project=os.path.join('models', 'trained'), name=modelName+modelScale, close_mosaic=0, save_period=10, patience=20, verbose=False, ciou=True, weights=[0.534, 1.042, 0.322, 7.176, 2.351, 0.764, 9.476, 10.752])


if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(
        prog = 'trainModel',
        description = 'Trains a YOLO model with given parameters with Ultralytics framework',
        epilog = 'Training complete')
    parser.add_argument("modelName", type=str, help="Name of the trained model: mbyolo, yolov11, yolov10, yolov9, yolov8 or yolov5")
    parser.add_argument("modelScale", type=str, help="Scale of the YOLO model architecture: n, s, m, l, x or t for yolov9")
    parser.add_argument("yamlpath", type=str, help="Path to the dataset yaml file")
    parser.add_argument("--transf", action="store_true", help="Enables training with transfer learning")
    args = parser.parse_args()
    trainModel(args.modelName, args.modelScale, args.yamlpath, args.transf)