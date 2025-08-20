from ultralytics import YOLO


# params = YOLO("yolo11n.pt")
model = YOLO("E:\\workspace\\ultralytic\\mydata\\runs\\detect\\train2\\weights\\best.pt")
# params.conf = 0.85
# results = params(["E:\\workspace\\ultralytic\\mydata\\data\\css-data\\valid\images\\微信图片_2025-08-12_204208_964.jpg"], conf=0.9)
results = model(["E:\\workspace\\ultralytic\\mydata\\data\\css-data\\valid\images\\微信图片_2025-08-12_204254_598.jpg"])
# Process results list
for result in results:
    boxes = result.boxes  # Boxes object for bounding box outputs
    # print(f"boxes： {boxes}")
    masks = result.masks  # Masks object for segmentation masks outputs
    keypoints = result.keypoints  # Keypoints object for pose outputs
    probs = result.probs  # Probs object for classification outputs
    obb = result.obb  # Oriented boxes object for OBB outputs
    result.show()  # display to screen
    result.save(filename="result.jpg")  # save to disk
