from ultralytics import YOLO
#On Windows, you may receive a RuntimeError when launching the training as a script. 
#Add an if __name__ == "__main__": block before your training code to resolve it.


model = YOLO("yolo26n.pt")

results = model.train(
    data    = "dataset.yaml",
    epochs  = 100,
    imgsz   = 640,
    batch   = 8,
    name    = "blue_red_box_detector",
    project = "runs/train",
    patience= 20,          
    device  = 0,           # GPU (use 'cpu' if no GPU)
    workers = 4,
    cache   = True,
)
