import cv2 as cv
import numpy as np
import os
import urllib.request
import http

# ESP32-CAM Stream URL
ESP32CAM_URL = "http://192.168.137.137:81/stream"
base = "http://192.168.137.203/"

# Function to send and receive data
def transfer(my_url):
    try:
        n = urllib.request.urlopen(base + my_url, timeout=5).read()
        n = n.decode("utf-8")
        return n
    except (http.client.HTTPException, urllib.error.URLError) as e:
        return str(e)


# Paths to your model files
CONFIG_PATH = "yolov5.cfg"
WEIGHTS_PATH = "yolov5.weights"
LABELS_PATH = "yolov5.txt"

# Load YOLO model and labels
net = cv.dnn.readNetFromDarknet(CONFIG_PATH, WEIGHTS_PATH)
labels = open(LABELS_PATH).read().strip().split("\n")
colors = np.random.randint(0, 255, size=(len(labels), 3), dtype="uint8")
layer_names = [net.getLayerNames()[i - 1] for i in net.getUnconnectedOutLayers()]

# Open video stream from ESP32-CAM
cap = cv.VideoCapture(ESP32CAM_URL)
if not cap.isOpened():
    print("Error: Could not open ESP32-CAM stream.")
    exit()

print("Press 'q' to quit.")
while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Failed to capture frame from ESP32-CAM.")
        break

    height, width = frame.shape[:2]
    
    # Preprocess input for YOLO
    blob = cv.dnn.blobFromImage(frame, 1/255.0, (220, 220), swapRB=True, crop=False)
    net.setInput(blob)
    outputs = net.forward(layer_names)

    boxes, confidences, class_ids = [], [], []
    for output in outputs:
        for detection in output:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            if confidence > 0.5:  # Confidence threshold
                box = detection[:4] * np.array([width, height, width, height])
                center_x, center_y, w, h = box.astype("int")
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)
                boxes.append([x, y, int(w), int(h)])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    # Non-maximum suppression
    idxs = cv.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)

    if len(idxs) > 0:
        for i in idxs.flatten():
            x, y, w, h = boxes[i]
            color = [int(c) for c in colors[class_ids[i]]]
            cv.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            text = f"{labels[class_ids[i]]}: {confidences[i]:.2f}"
            cv.putText(frame, text, (x, y - 10), cv.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            print(text)

            if labels[class_ids[i]] in ["elephant", "bear", "zebra", "giraffe"]:
                print("Capturing image...")
                cv.imwrite("img.jpg", frame)
                os.system("python drop.py")
                two = transfer(str(1))
                
            else:
                two = transfer(str(2))

    # Display the frame
    cv.imshow("YOLOv3 - ESP32-CAM", frame)

    # Quit on 'q'
    if cv.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv.destroyAllWindows()
