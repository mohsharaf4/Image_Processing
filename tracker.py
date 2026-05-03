import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.utils.plotting import colors

model_path = r"C:\Users\khali\Downloads\YOLO\runs\detect\runs\train\blue_red_box_detector-7\weights\best.pt"
Camera_idx = 1
frame_period = 50 #frames to wait before freeing an ID /// for our camera at 30 fps it's about 2 sec


class ObjectTracking:

    def __init__(self, model=model_path, source=Camera_idx):
# self is used to refer to the instance of the class.

        self.model = YOLO(model)
        self.names = self.model.names

        self.cap = cv2.VideoCapture(source)
        assert self.cap.isOpened(), f"Error: Cannot open camera {source}"

        self.rect_width = 2
        self.font       = 1.0 # font scale for text labels
        self.text_width = 2
        self.padding    = 12 # padding around text for better visibility, in pixels
        self.margin     = 10 # if it's too small, the text will be too close to the bounding box, if it's too large, it will look weird
# the difference between padding and margin is that padding is the space between the text and the background rectangle, while margin is the space between the background rectangle and the bounding box.
# Both are used to improve readability of the labels on the video feed.
# back ground rectangle is drawn around the text to improve readability, and the padding and margin control the spacing of this rectangle relative to the text and bounding box.


# mapping raw YOLO IDs to stable display IDs, and tracking how long an ID has been lost for before freeing it up for reuse
        self.id_map = {}   # raw_id → display_id
        # YOLO gives IDs like 47, 83, 200... A7isho zato
        # we show 1, 2, 3... instead
        #how id_map do that? it's a dictionary that maps the raw YOLO ID (the key) to a stable display ID (the value),
        #it's a normal Python dictionary that we use to keep track of which raw IDs correspond to which display IDs,
        #and to assign new display IDs to new raw IDs as they appear in the video feed.
        

        self.next_id     = 1
        # Counter for the next available display ID
        # starts at 1, increments each time a new object appears

        self.lost_counts = {}   # raw_id → frames since last seen
        # Dictionary: raw_id → how many frames it has been missing
        # Example: {47: 15} means object 47 has been gone for 15 frames
        # when it reaches frame_period (60) → free the ID

        self.blue_live = 0
        self.red_live  = 0
        # Counter for KFS objects visible in current frame


        self.window_name = "KFS Tracking"
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, 1280, 720)


    def get_display_id(self, raw_id):
        #YOLO internally counts every object it has ever seen with a unique raw ID.
        if raw_id not in self.id_map:
            self.id_map[raw_id] = self.next_id
            self.next_id += 1

        # reset lost counter since object is visible again
        self.lost_counts.pop(raw_id, None)
        # pop(key, None) = remove if exists, do nothing if not

        return self.id_map[raw_id] # this returns the stable display ID for the given raw YOLO ID, assigning a new one if it's a new object

    def cleanup_lost_ids(self, seen_raw_ids): 
# this function checks which raw IDs are currently being tracked but were not seen in the current frame,
# increments their lost counters, and frees up display IDs for those that have been missing for too long (based on frame_period).
    
        all_tracked = set(self.id_map.keys())
        # get all raw IDs we are currently tracking

        lost_now    = all_tracked - seen_raw_ids
        # tracking {1,2,3}, saw {1,3} -->  lost = {2}

        # increment lost counter for missing IDs
        for raw_id in lost_now:
            self.lost_counts[raw_id] = self.lost_counts.get(raw_id, 0) + 1

        # only free IDs that have been missing long enough
        to_free = [rid for rid, count in self.lost_counts.items()  #rid here means raw_id, count is how many frames it's been lost
                   if count >= frame_period]

        for raw_id in to_free:
            freed = self.id_map.pop(raw_id, None) # free the display ID for reuse, and remove from id_map

            self.lost_counts.pop(raw_id, None)
            # also remove from lost_counts to clean up

            if freed is not None: # if the raw_id was actually being tracked, update next_id to allow reuse of freed IDs

                self.next_id = min(self.next_id, freed)
# min allows the tracker to reuse display IDs of objects that have been lost for a while, 
# preventing the display ID numbers from growing indefinitely as new objects appear.

        # clean up lost_counts for IDs that are visible again
        for raw_id in seen_raw_ids:
            self.lost_counts.pop(raw_id, None)

    def draw_bbox(self, im0, box, display_id, cls):
        # box is in format (x1, y1, x2, y2) and contains the coordinates of the bounding box
        # display_id is the stable ID we want to show on the video feed,
        # and cls is the class ID of the detected object, which we will use to get the class name and color for the bounding box and label.
        x1, y1, x2, y2 = map(int, box) # convert box coordinates to integers for drawing

        color = colors(int(cls), True) # get color for the class, 
        #colors() is a utility function from ultralytics that returns a color tuple for a given class ID, 
        #the second argument True means we want the color in BGR format which is used by OpenCV

        cv2.rectangle(im0, (x1, y1), (x2, y2), color, self.rect_width) #draw the bounding box on the image

        label = f"{self.names[int(cls)]} ID#{display_id}"
        (tw, th), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, self.font, self.text_width) 
        # getTextSize returns the width and height of the text label in pixels
        # FONT_HERSHEY_SIMPLEX is a built-in font in opencv.

        bg_x1 = x1 # calculate the background rectangle coordinates based on the bounding box and margin
        bg_x2 = bg_x1 + (tw + 2 * self.padding) # calculate the background rectangle coordinates based on the text size and padding
        bg_y2 = y1 # the background rectangle is above the bounding box, so we start from y1 and go up by the height of the text plus some padding
        bg_y1 = bg_y2 - (th + 2 * self.margin) # calculate the background rectangle coordinates based on the text size and margin
        cv2.rectangle(im0, (bg_x1, bg_y1), (bg_x2, bg_y2), color, -1)

        text_x = bg_x1 + ((bg_x2 - bg_x1) - tw) // 2     # calculate x coordinate for centered text within the background rectangle
        text_y = bg_y1 + ((bg_y2 - bg_y1) + th) // 2 - 2 # calculate y coordinate for centered text within the background rectangle, -2 is a small adjustment to better center the text vertically

        cv2.putText(im0, label, (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, self.font,
                    (255, 255, 255), self.text_width, cv2.LINE_AA)
        # putText draws the text label on the image at the calculated coordinates,
        #  with white color and anti-aliasing for better readability.

    def draw_counter(self, im0):
        # this function draws the live count of Blue and Red KFS on the video feed, 
        # using the self.blue_live and self.red_live counters that are updated for each frame based on the detected objects.
        cv2.putText(im0, f"Blue KFS: {self.blue_live}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0,   0), 2)
        # the first argument is the image, 
        # the second is the text to display, 
        # the third is the position (x,y) of the text on the image,
        # the fourth is the font,
        # the fifth is the font scale,
        # the sixth is the color in BGR format,
        # and the seventh is the thickness of the text.

        cv2.putText(im0, f"Red  KFS: {self.red_live}",  (10, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,   0, 255), 2)

    def run(self):
        print("Press q to quit.")

        while self.cap.isOpened():
            success, im0 = self.cap.read()
            if not success:
                print("Failed to grab frame.")
                break

            results = self.model.track(im0, persist=True, verbose=False, conf=0.6)
            # track() is used instead of predict() to enable tracking across frames,
            # persist=True allows the tracker to maintain object identities over time, 
            # verbose=False means in simple term that we don't want extra printouts during tracking in the console
            # and conf=0.6 sets the confidence threshold for detections.

            self.blue_live = 0
            self.red_live  = 0
            seen_raw_ids   = set()

            if results and results[0].boxes is not None \
                       and results[0].boxes.id is not None:
 #this if statement checks if there are any detection results,
 # and if those results contain bounding boxes with assigned IDs, before proceeding to process the detections for tracking and display.
                result = results[0] 
                # results is a list of results for each image/frame processed, since we are processing one frame at a time,
                # we take the first element results[0] to get the detections for the current frame.
                boxes  = result.boxes.xyxy.cpu()
                # result.boxes.xyxy gives the bounding box coordinates in (x1, y1, x2, y2) format as a tensor on the GPU,
                #a tensor is a multi-dimensional array used in PyTorch for efficient computation,
                # and .cpu() moves the tensor to the CPU memory so we can convert it to a NumPy array or list for easier processing in Python.
                ids    = result.boxes.id.cpu()
                # result.boxes.id gives the raw YOLO IDs assigned to each detected object, 
                # and .cpu() moves it to CPU memory for processing.
                clss   = result.boxes.cls.tolist()
                # result.boxes.cls gives the class IDs for each detected object as a tensor,
                # and .tolist() converts it to a regular Python list for easier iteration and access to class names.

                for box, raw_id, cls in zip(boxes, ids.tolist(), clss):     
                    #zip() is used to iterate over the bounding boxes, raw IDs, and class IDs in parallel, 
                    #so we can process each detected object together with its corresponding information.

                    raw_id     = int(raw_id)#
                    
                    class_name = self.names[int(cls)]

                    if class_name == "Blue_KFS":
                        self.blue_live += 1
                    elif class_name == "Red_KFS":
                        self.red_live  += 1

                    display_id = self.get_display_id(raw_id) 

                    seen_raw_ids.add(raw_id)# we add the raw ID to the set of seen IDs for this frame, 
                    #which will be used later to determine which IDs have been lost

                    self.draw_bbox(im0, box, display_id, cls)

            self.cleanup_lost_ids(seen_raw_ids) # free up IDs that have been lost for too long
            self.draw_counter(im0) # draw the live count of Blue and Red KFS on the video feed

            cv2.imshow(self.window_name, im0) # display the video feed with bounding boxes and counters

            if cv2.waitKey(1) == ord("q"):
                break

        self.cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
# Create the ObjectTracking object and run the tracking loop
# we use the if __name__ == "__main__": guard to ensure that the tracking code only runs when this script is executed directly.
# its importance is preventing the tracking code from running if this script is imported as a module in another script.
    tracker = ObjectTracking(
        model=model_path,
        source=Camera_idx
    )
    tracker.run() # Start the tracking loop


    ### explanation:
    # we use class here to encapsulate all the tracking logic and state, such as the model, video capture, ID mapping, and counters.
    # The ObjectTracking class has methods for getting display IDs, cleaning up lost IDs, drawing bounding boxes and counters, and running the main tracking loop.
    # The run() method captures video frames, runs the YOLO tracker, processes detections, updates counters, and displays the video feed with annotations.  
    # The get_display_id() method manages the mapping of raw YOLO IDs to stable display IDs, assigning new IDs to new objects and resetting lost counters for seen objects.
    # The cleanup_lost_ids() method checks which tracked IDs were not seen in the current frame, increments their lost counters, and frees up display IDs for those that have been missing for too long.
    # The draw_bbox() method draws the bounding box and label for each detected object, while the draw_counter() method displays the live count of Blue and Red KFS on the video feed.

    #why a class?
    #Using a class allows us to organize all the related functionality and state for object tracking in one place, making the code cleaner and easier to manage.
    #It also allows us to create multiple instances of the tracker if needed, and to maintain state across frames without relying on global variables.
