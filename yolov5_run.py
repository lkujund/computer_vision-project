from yolov5.train import run
import os

def run_yolov5_model_training(name="vehicles_in_traffic", project="runs/train", epochs=100, batch_size=16, img_size=640):
    run(
        data="data.yaml",
        weights="yolov5m.pt",
        imgsz=img_size,
        epochs=epochs,
        batch_size=batch_size, #gtx 1070 8GB
        project="runs/train",
        name="vehicles_in_traffic",
        exist_ok=True
    )


if __name__ == "__main__":    
    name = "vehicles_in_traffic"
    project = "runs/train"
    if not os.path.exists("runs/train/" + name + "/weights/best.pt"):
        run_yolov5_model_training(name=name, project=project, epochs=30, batch_size=16, img_size=640)