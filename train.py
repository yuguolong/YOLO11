from ultralytics import YOLO

YOLO
if __name__ == '__main__':
    model = YOLO("yolo11n.pt")

    model.train(data="./yaml/data.yaml", batch=8, epochs=100)

    model.eval()
