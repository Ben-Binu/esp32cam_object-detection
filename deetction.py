import os
import cv2
import numpy as np
import urllib.request

# 🟢 ESP32-CAM Stream URL (update if IP changes)
url = 'http://10.38.226.143/cam-mid.jpg'

cap = cv2.VideoCapture(url)
whT = 320
confThreshold = 0.5
nmsThreshold = 0.3

# ✅ Load COCO class names
classesfile = os.path.join(os.path.dirname(__file__), "coco.names")
print("Current working directory:", os.getcwd())
print("Looking for:", classesfile)
print("File exists:", os.path.exists(classesfile))

classNames = []
with open(classesfile, 'rt') as f:
    classNames = f.read().rstrip('\n').split('\n')

# ✅ Load YOLO configuration and weights
modelConfig = os.path.join(os.path.dirname(__file__), 'yolov3.cfg')
modelWeights = os.path.join(os.path.dirname(__file__), 'yolov3.weights')

net = cv2.dnn.readNetFromDarknet(modelConfig, modelWeights)
net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)


# 🧠 Object detection function
def findObject(outputs, im):
    hT, wT, cT = im.shape
    bbox, classIds, confs = [], [], []
    found_cat = False
    found_bird = False

    # Collect detections
    for output in outputs:
        for det in output:
            scores = det[5:]
            classId = np.argmax(scores)
            confidence = scores[classId]
            if confidence > confThreshold:
                w, h = int(det[2] * wT), int(det[3] * hT)
                x, y = int((det[0] * wT) - w / 2), int((det[1] * hT) - h / 2)
                bbox.append([x, y, w, h])
                classIds.append(classId)
                confs.append(float(confidence))

    # Apply Non-Maximum Suppression (NMS)
    indices = cv2.dnn.NMSBoxes(bbox, confs, confThreshold, nmsThreshold)

    for i in indices:
        i = i[0] if isinstance(i, (list, tuple, np.ndarray)) else i  # ✅ Compatible fix
        box = bbox[i]
        x, y, w, h = box[0], box[1], box[2], box[3]
        label = classNames[classIds[i]]

        # Check specific detections
        if label == 'bird':
            found_bird = True
        elif label == 'cat':
            found_cat = True

        # Draw boxes and labels
        cv2.rectangle(im, (x, y), (x + w, y + h), (255, 0, 255), 2)
        cv2.putText(im, f'{label.upper()} {int(confs[i] * 100)}%',
                    (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 0, 255), 2)

    # 🟢 Print status in console
    if found_bird:
        print("Detected: Bird 🐦")
    elif found_cat:
        print("Detected: Cat 🐱")
    elif len(indices) == 0:
        print("No objects detected ❌")


# 🌀 Main loop
while True:
    try:
        img_resp = urllib.request.urlopen(url)
        imgnp = np.array(bytearray(img_resp.read()), dtype=np.uint8)
        im = cv2.imdecode(imgnp, -1)

        if im is None:
            print("⚠️ Frame not received from ESP32-CAM")
            continue

        blob = cv2.dnn.blobFromImage(im, 1 / 255, (whT, whT), [0, 0, 0], 1, crop=False)
        net.setInput(blob)
        layernames = net.getLayerNames()

        # ✅ OpenCV version–safe way to get output layers
        try:
            outputNames = [layernames[i[0] - 1] for i in net.getUnconnectedOutLayers()]
        except:
            outputNames = [layernames[i - 1] for i in net.getUnconnectedOutLayers()]

        outputs = net.forward(outputNames)
        findObject(outputs, im)

        cv2.imshow('ESP32-CAM YOLO Detection', im)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    except Exception as e:
        print("Error:", e)
        continue

cap.release()
cv2.destroyAllWindows()
