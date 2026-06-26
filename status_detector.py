# pyrefly: ignore [missing-import]
# Import OpenCV for computer vision tasks (video reading, image processing, drawing)
import cv2
# Import NumPy for efficient array operations (used for masks, math, and data structuring)
import numpy as np
# Import argparse to parse command-line arguments when running the script
import argparse
# Import math for calculating distances and angles
import math
# Import os for operating system interactions (like extracting filenames)
import os
# Import json for saving/loading ROI polygon coordinates between runs
import json
# Import deque and Counter for sliding windows and majority-vote status smoothing
from collections import deque, Counter

# Helper function to calculate the Euclidean distance between two points
def distance(p1, p2):
    # Uses the standard distance formula: sqrt((x2 - x1)^2 + (y2 - y1)^2)
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)


# Function that opens an interactive window for the user to draw a polygon Region of Interest (ROI)
def select_belt_roi(frame):
    """
    Polygon ROI selector.
    - Left-click  : add a point
    - Right-click : remove the last point
    - ENTER/SPACE : confirm polygon (min 3 points)
    - R           : reset all points
    - C           : use full frame (no ROI)
    Returns a numpy array of points shape (N,2) or None for full frame.
    """
    # Create a copy of the frame to draw on without modifying the original image
    clone = frame.copy()
    # Extract the height and width of the frame
    h, w = frame.shape[:2]
    # Initialize an empty list to store the user's clicked (x, y) coordinates
    points = []   # list of (x, y) tuples
    # Initialize the mouse position to the center of the screen
    mouse_pos = [w // 2, h // 2]

    # Inner function responsible for drawing the current state of the UI
    def draw_state():
        # Make a fresh copy from the pristine clone so we can redraw cleanly every frame
        out = clone.copy()
        # Loop through all the points the user has clicked so far
        for i in range(len(points)):
            # Draw a circle at the clicked point
            cv2.circle(out, points[i], 5, (0, 220, 255), -1)
            # If this is not the first point, draw a line connecting it to the previous point
            if i > 0:
                cv2.line(out, points[i-1], points[i], (0, 220, 255), 2)
        
        # If the user has placed at least 3 points, we can form a closed polygon
        if len(points) >= 3:
            # Draw a line connecting the last point back to the first point to close the shape
            cv2.line(out, points[-1], points[0], (0, 220, 255), 1)  # dashed feel
            # Convert the points list into a NumPy array required by OpenCV's fillPoly
            pts = np.array(points, dtype=np.int32)
            # Create a separate overlay image for semi-transparent filling
            overlay = out.copy()
            # Fill the polygon area with a solid color on the overlay
            cv2.fillPoly(overlay, [pts], (0, 180, 255))
            # Blend the filled overlay with the original output to create a 25% transparent effect
            cv2.addWeighted(overlay, 0.25, out, 0.75, 0, out)
        
        # Get the current live coordinates of the mouse
        mx, my = mouse_pos
        # If points exist, draw a temporary line from the last placed point to the current mouse cursor
        if points:
            cv2.line(out, points[-1], (mx, my), (100, 220, 255), 1)
        
        # Draw a vertical crosshair line intersecting the mouse cursor
        cv2.line(out, (mx, 0), (mx, h), (0, 255, 255), 1)
        # Draw a horizontal crosshair line intersecting the mouse cursor
        cv2.line(out, (0, my), (w, my), (0, 255, 255), 1)
        # Display the live (x, y) coordinates next to the mouse cursor
        cv2.putText(out, f"({mx},{my})", (mx + 6, my - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        
        # Display the total number of points placed in the top left corner
        cv2.putText(out, f"Points: {len(points)}", (8, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2)
        # Display the user instructions at the very bottom of the screen
        cv2.putText(out, "Left-click=add pt  Right-click=undo  ENTER=confirm  R=reset  C=full frame",
                    (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        
        # Render the fully assembled frame to the window
        cv2.imshow("Select Belt ROI", out)

    # Callback function that OpenCV triggers every time the mouse moves or clicks
    def on_mouse(event, mx, my, flags, param):
        # Update our global tracker of the mouse position
        mouse_pos[0], mouse_pos[1] = mx, my
        # If the user left-clicks, add the coordinate to our points list
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((mx, my))
        # If the user right-clicks, remove the last coordinate (undo)
        elif event == cv2.EVENT_RBUTTONDOWN:
            if points:
                points.pop()
        # Redraw the UI after a mouse event
        draw_state()

    # Create an OpenCV window that allows resizing
    cv2.namedWindow("Select Belt ROI", cv2.WINDOW_NORMAL)
    # Perform an initial draw to show the crosshairs before the user moves the mouse
    draw_state()
    # Attach our mouse callback function to this specific window
    cv2.setMouseCallback("Select Belt ROI", on_mouse)

    # Flag to track whether the user successfully finalized the polygon
    confirmed = False
    
    # Enter an infinite loop to keep the UI active until the user decides to exit
    while True:
        # Redraw the state (in case the background changed, though here it's static)
        draw_state()
        # Wait 20 milliseconds for a keyboard press. 0xFF masks out cross-platform modifier bits.
        key = cv2.waitKey(20) & 0xFF
        
        # If the user pressed ENTER (13) or SPACE (32)
        if key in (13, 32):
            # They must have at least 3 points to make a valid polygon
            if len(points) >= 3:
                confirmed = True
                break
        # If the user pressed 'r' or 'R', clear the list to start over
        elif key in (ord('r'), ord('R')):
            points.clear()
        # If the user pressed 'c' or 'C', exit without saving a polygon (use full frame)
        elif key in (ord('c'), ord('C')):
            break
        # If the user pressed ESC (27), exit without saving a polygon
        elif key == 27:
            break

    # Close the interactive UI window once the loop exits
    cv2.destroyWindow("Select Belt ROI")

    # If the user confirmed a valid polygon, return it as a formatted NumPy array
    if confirmed and len(points) >= 3:
        return np.array(points, dtype=np.int32)
    # Otherwise, return None so the main loop knows to process the entire frame
    return None

# Class used to store historical data about objects moving across the screen over time
class TrackedObject:
    def __init__(self, obj_id, centroid, bbox, frame_idx):
        # Assign a unique numerical ID to this object
        self.id = obj_id
        # Initialize a list of centroids (x,y positions) so we can trace its path
        self.centroids = [centroid]
        # Initialize a list of bounding boxes (x,y,w,h) corresponding to those centroids
        self.bboxes = [bbox]
        # Track which frame numbers this object was seen in
        self.frame_indices = [frame_idx]
        # Count how many total frames this object has been successfully tracked
        self.frames_visible = 1
        # Count how many consecutive frames this object has been "lost" or occluded
        self.frames_missing = 0
        # Flag to indicate if we've already counted this object toward the global statistics
        self.reported = False
        # Flag to indicate if the object has completely left the screen
        self.finished = False

# The main application pipeline function that ties everything together
def run_status_detector(video_path, min_area=800, max_area=25000, max_distance=60,
                        min_frames_visible=10, belt_angle=None, angle_threshold=20,
                        var_threshold=16, use_clahe=False, brightness_gamma=1.0, max_missing=15):
    
    print(f"Running Status Detector on {video_path}")
    
    # Initialize the video capture object to read frames from the specified video file
    cap = cv2.VideoCapture(video_path)
    
    # Retrieve the frames-per-second (FPS) metadata from the video
    fps = cap.get(cv2.CAP_PROP_FPS)
    # Fallback to 25.0 FPS if the metadata is missing or corrupted
    if fps == 0:
        fps = 25.0
        
    # Initialize the Background Subtractor (MOG2). 
    # history=500: it looks back at the last 500 frames to model the background.
    # varThreshold: determines sensitivity (lower = more sensitive to slight changes).
    # detectShadows=True: attempts to separate grey shadows from solid moving objects.
    backSub = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=var_threshold, detectShadows=True)
    
    # Calculate how many milliseconds to wait between frames to play back in real-time
    frame_delay = max(1, int(1000 / fps))

    # Initialize CLAHE (Contrast Limited Adaptive Histogram Equalization) if requested.
    # This is highly effective at boosting contrast in low-light or when looking through glass.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)) if use_clahe else None

    # Pre-calculate a Gamma Correction Look-Up Table (LUT) if the user requested brightness adjustment
    gamma_lut = None
    if brightness_gamma != 1.0:
        # Inverse gamma mathematical formula
        inv_gamma = 1.0 / brightness_gamma
        # Create a mapping array from 0-255 scaling values non-linearly to brighten dark areas
        table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
        gamma_lut = table
    
    # Global counter keeping track of the current frame number being processed
    frame_count = 0
    # A running counter used to assign unique IDs to new objects (1, 2, 3...)
    next_object_id = 0
    # Dictionary storing active TrackedObject instances, keyed by their unique ID
    tracked_objects = {}
    
    # The global status of the conveyor belt (IDLE, LOADING, UNLOADING)
    status = "IDLE"
    # The text color for the HUD display corresponding to the status (Default: Gray)
    status_color = (150, 150, 150)
    # Store the previous status to detect the exact moment a transition occurs
    prev_status = "IDLE"
    # A counter used to delay the transition back to "IDLE" to prevent flickering
    idle_debounce_counter = 0
    
    # Fixed-size queue storing a 1 or 0 for recent object arrivals (holds 3 seconds of data)
    recent_arrivals = deque(maxlen=int(fps * 3))
    # Fixed-size queue storing a 1 or 0 for recent object departures (holds 3 seconds of data)
    recent_departures = deque(maxlen=int(fps * 3))
    # Sliding window for status smoothing — majority vote over 1 second prevents flicker
    status_history = deque(maxlen=max(1, int(fps * 1.0)))

    # Event logging setup: create output directories and initialize the CSV file
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    event_dir = os.path.join("pipeline_output", video_name)
    os.makedirs(event_dir, exist_ok=True)
    events_csv = os.path.join(event_dir, "events.csv")
    
    # Write the CSV header row
    with open(events_csv, 'w') as f:
        f.write("event_id,status,video_timestamp,frame_number,snapshot\n")

    # Variable to keep track of the total number of distinct events detected
    event_count = 0

    # How many frames an object must exist before we trust it's real (filters out short glitches)
    CONFIRM_FRAMES = min_frames_visible
    
    # Variables to hold the user's Region of Interest definitions
    roi_mask = None
    roi_coords = None
    
    # Infinite loop to process the video frame by frame
    while True:
        # Read the next frame. ret is a boolean indicating success.
        ret, frame = cap.read()
        # If ret is False, we've reached the end of the video, so break the loop
        if not ret:
            break
            
        # On the very first frame, we pause to let the user set up the parameters
        if frame_count == 0:
            # Try to load a previously saved ROI from disk
            roi_file = os.path.join(event_dir, "roi.json")
            if os.path.exists(roi_file):
                with open(roi_file, 'r') as rf:
                    roi_poly = np.array(json.load(rf), dtype=np.int32)
                print(f"Loaded saved ROI from {roi_file} ({len(roi_poly)} points)")
                print(f"  (Delete {roi_file} to redraw)")
            else:
                # Call our interactive UI function so the user can draw the ROI
                roi_poly = select_belt_roi(frame)
                # Save the ROI for future runs so we don't have to redraw every time
                if roi_poly is not None:
                    with open(roi_file, 'w') as rf:
                        json.dump(roi_poly.tolist(), rf)
                    print(f"Saved ROI to {roi_file}")
            
            # If a valid polygon exists (loaded or drawn)...
            if roi_poly is not None:
                # Create an all-black mask with the same dimensions as the frame
                roi_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
                # Fill the area inside the user's polygon with white (255)
                cv2.fillPoly(roi_mask, [roi_poly], 255)
                # Store the polygon coordinates for math calculations later
                roi_coords = roi_poly
                print(f"ROI polygon active with {len(roi_poly)} points.")
            else:
                # If they cancelled or skipped, we leave roi_mask as None
                print("No ROI selected — using full frame.")

        # If the user requested gamma correction, apply the Look-Up Table to the image
        if gamma_lut is not None:
            frame = cv2.LUT(frame, gamma_lut)
                
        # If the user requested CLAHE contrast enhancement...
        if clahe is not None:
            # Convert image from BGR to LAB color space (which separates luminosity from color)
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            # Split into L (Lightness), A, and B channels
            l, a, b = cv2.split(lab)
            # Apply CLAHE strictly to the Lightness channel
            l = clahe.apply(l)
            # Recombine the channels
            enhanced = cv2.merge((l, a, b))
            # Convert back to BGR color space for normal display and processing
            enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
            # Pass the enhanced frame into the background subtractor
            fgMask = backSub.apply(enhanced)
        else:
            # If no CLAHE, pass the raw frame directly into the background subtractor
            fgMask = backSub.apply(frame)
            
        # The background subtractor outputs shadows as gray (127) and moving objects as white (255).
        # We use a threshold of 200 to convert all gray shadows to black (0), leaving only solid objects.
        _, thresh = cv2.threshold(fgMask, 200, 255, cv2.THRESH_BINARY)
        
        # If the user defined a polygon ROI, draw it on the screen so they can see the boundary
        if roi_coords is not None:
            cv2.polylines(frame, [roi_coords], isClosed=True, color=(255, 0, 0), thickness=2)
        
        # Define a 5x5 rectangular kernel used for mathematical morphology
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        # MORPH_OPEN removes tiny specks of white noise (erosion followed by dilation)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        # Dilate expands the remaining white blobs to fill in holes inside suitcases
        thresh = cv2.dilate(thresh, kernel, iterations=3)
        
        # Find the outer boundaries (contours) of all the white blobs in the thresholded image
        contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Initialize a list to hold valid objects detected in this specific frame
        current_detections = []
        
        # Loop through every blob found by OpenCV
        for contour in contours:
            # Calculate the area (in pixels) of the blob
            area_c = cv2.contourArea(contour)
            
            # Immediately reject the blob if it is too small (noise) or too large (entire frame shift)
            if area_c < min_area or area_c > max_area:
                continue
                
            # Get the straight up-and-down bounding box (used for drawing later)
            x, y, w, h = cv2.boundingRect(contour)
            
            # Get the minimum area rotated rectangle (which perfectly hugs angled suitcases)
            rect = cv2.minAreaRect(contour)
            # Extract the center point, dimensions, and rotation angle from the rotated rectangle
            (cx_rect, cy_rect), (width_r, height_r), angle = rect
            
            # If the user set an ROI mask, check if the object's center point is inside it
            if roi_mask is not None:
                cx_int, cy_int = int(cx_rect), int(cy_rect)
                # Ensure the coordinates don't crash if they fall out of bounds
                if cy_int < 0 or cy_int >= roi_mask.shape[0] or cx_int < 0 or cx_int >= roi_mask.shape[1]:
                    continue
                # Look up the pixel value in the mask. If it's black (0), the object is outside the ROI
                if roi_mask[cy_int, cx_int] == 0:
                    continue
            
            # Failsafe check to prevent division by zero below
            if width_r <= 0 or height_r <= 0:
                continue
                
            # Calculate the aspect ratio (longest side / shortest side)
            aspect_ratio = max(width_r, height_r) / min(width_r, height_r)
            
            # If the object is extremely long and thin (like a railing or a shadow), reject it
            if aspect_ratio > 4.0:
                continue
                
            # Normalize the angle from the rotated rectangle to a standard 0-180 degree format
            if width_r < height_r:
                angle = angle + 90
            normalized_angle = angle % 180
            
            # Reject Standing Humans: Humans are tall (aspect > 1.5) and stand vertically (~90 degrees)
            if aspect_ratio > 1.5 and (60 < normalized_angle < 120):
                continue
                
            # Calculate the convex hull (a tightly wrapped polygon around the outermost edges)
            hull = cv2.convexHull(contour)
            # Calculate the area of that tightly wrapped polygon
            hull_area = cv2.contourArea(hull)
            
            # If the hull is valid...
            if hull_area > 0:
                # Calculate Solidity: the ratio of the object's actual area to its hull area.
                # A perfect square suitcase is ~1.0. A human with arms out is much lower.
                solidity = area_c / hull_area
                # If the object is highly irregular in shape, reject it
                if solidity < 0.70:
                    continue 

            # Calculate the true mathematical area based on the rotated rectangle dimensions
            area = width_r * height_r
            
            # Calculate the center point for the standard bounding box
            cx = int(x + w / 2.0)
            cy = int(y + h / 2.0)
            
            # Double check the centroid against the exact polygon coordinates
            # This is slightly more precise than the raster mask check done earlier
            if roi_coords is not None:
                # pointPolygonTest returns >0 if inside, 0 on edge, <0 if outside
                inside = cv2.pointPolygonTest(roi_coords, (float(cx), float(cy)), False)
                # Reject if outside the polygon
                if inside < 0:
                    continue
            
            # If the blob survived all the filters above, it is a valid suitcase! Add it to detections.
            current_detections.append((cx, cy, (x, y, w, h)))
            
        # Dictionary to hold the updated positions of objects tracked from the previous frame
        new_tracked_objects = {}
        # Set to keep track of which current detections have already been matched to a historical object
        used_detections = set()
        
        # Counter for objects that are officially confirmed as real moving suitcases
        active_confirmed = 0
        # Accumulator for the Y-axis movement (used to determine LOADING vs UNLOADING direction)
        total_dy = 0
        # Counter for objects that are actively moving
        moving_count = 0
        # Flags to prevent double-appending to the rolling arrival/departure windows
        arrival_logged = False
        departure_logged = False
        
        # ── Global Cost-Matrix Matching ──────────────────────────────────────────
        # Build distance pairs between ALL tracked objects and ALL new detections
        # Then assign globally by closest pair — prevents ID swaps when suitcases are near each other
        costs = []
        for obj_id, obj in tracked_objects.items():
            for i, (cx, cy, bbox) in enumerate(current_detections):
                dist = distance(obj.centroids[-1], (cx, cy))
                if dist < max_distance:
                    costs.append((dist, obj_id, i))
        # Sort globally by distance — closest pairs get priority
        costs.sort()
        assignments = {}  # obj_id → detection_index
        _matched_objs = set()
        _matched_dets = set()
        for d, oid, didx in costs:
            if oid not in _matched_objs and didx not in _matched_dets:
                assignments[oid] = didx
                _matched_objs.add(oid)
                _matched_dets.add(didx)
        
        # Process each tracked object using the pre-computed global assignment
        for obj_id, obj in tracked_objects.items():
            # Look up this object's assigned detection from the global cost matrix
            best_match = assignments.get(obj_id)
            
            # If we successfully matched the old object to a blob in the current frame...
            if best_match is not None:
                # Extract the data for the matched blob
                cx, cy, bbox = current_detections[best_match]
                # Append the new location to the object's history trajectory
                obj.centroids.append((cx, cy))
                obj.bboxes.append(bbox)
                obj.frame_indices.append(frame_count)
                # Increment the total frames it has been visible
                obj.frames_visible += 1
                # Reset the missing counter because we found it!
                obj.frames_missing = 0
                
                # Mark this blob as claimed so no other historical object steals it
                used_detections.add(best_match)
                # Save the updated object back to the dictionary for the next frame
                new_tracked_objects[obj_id] = obj
                
                # Calculate total displacement for object confirmation (uses full trajectory)
                total_dx = obj.centroids[-1][0] - obj.centroids[0][0]
                total_dy_obj = obj.centroids[-1][1] - obj.centroids[0][1]
                # Use Pythagorean theorem to find the total linear distance traveled
                dist_moved = math.sqrt(total_dx**2 + total_dy_obj**2)
                
                # Use RECENT movement (last 10 frames) for direction — reacts to current belt state
                # instead of being anchored to the stale first-appearance position
                lookback = min(10, len(obj.centroids))
                recent_dx = obj.centroids[-1][0] - obj.centroids[-lookback][0]
                recent_dy = obj.centroids[-1][1] - obj.centroids[-lookback][1]
                
                # Calculate the angle of the RECENT trajectory for belt direction filtering
                move_angle = math.degrees(math.atan2(recent_dy, recent_dx))
                if move_angle < 0:
                    move_angle += 360
                    
                # Belt angle direction filter — rejects objects not moving along the belt axis
                # Checks both forward and reverse belt direction (same axis, opposite vectors)
                if belt_angle is not None:
                    angle_diff = min(abs(move_angle - belt_angle),
                                     360 - abs(move_angle - belt_angle))
                    reverse_angle = (belt_angle + 180) % 360
                    angle_diff_rev = min(abs(move_angle - reverse_angle),
                                         360 - abs(move_angle - reverse_angle))
                    is_moving_along_belt = min(angle_diff, angle_diff_rev) <= angle_threshold
                else:
                    is_moving_along_belt = True
                
                # If the object has been tracked for enough consecutive frames to be trusted...
                if obj.frames_visible >= CONFIRM_FRAMES:
                    # If it has moved significantly (not just jittering in place)...
                    if dist_moved >= 15 and is_moving_along_belt:
                        # Count it as a confirmed, moving suitcase!
                        active_confirmed += 1
                        # We use Green to outline confirmed moving objects
                        color = (0, 255, 0)

                        # Accumulate RECENT Y-movement for global belt direction calculation
                        total_dy += recent_dy
                        moving_count += 1

                        # If we haven't officially logged this as a new arrival yet, do it now
                        if not obj.reported:
                            recent_arrivals.append(1)
                            arrival_logged = True
                            obj.reported = True
                    # If it moved, but in the wrong direction (was disabled earlier, so this is unused)
                    elif dist_moved >= 15 and not is_moving_along_belt:
                        color = None  
                    # If it hasn't moved far enough to prove it's on a conveyor belt...
                    else:
                        color = None  
                # If it's a brand new object that hasn't existed long enough to be trusted...
                elif obj.frames_visible >= min_frames_visible:
                    color = None  
                else:
                    # Too new, don't draw anything to prevent flashing noise on the screen
                    color = None  

                # If the object passed the tests and received a color...
                if color is not None:
                    # Calculate how many seconds it has been on screen
                    age_secs = obj.frames_visible / fps
                    # Extract the bounding box coordinates
                    x, y, w, h = bbox
                    # Draw a rectangle around the suitcase on the main video frame
                    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                    # Draw a text label with its ID and Age directly above it
                    cv2.putText(frame, f"ID {obj_id} ({age_secs:.1f}s)",
                                (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
            # If we COULD NOT find a match for this historical object in the current frame...
            else:
                # Increment its missing counter
                obj.frames_missing += 1
                # If it hasn't been missing for too long, keep its memory alive in the dictionary
                if obj.frames_missing < max_missing:
                    new_tracked_objects[obj_id] = obj
                # If it has been missing for a long time, it must have left the screen!
                elif obj.reported and not obj.finished:
                    # Log a departure
                    recent_departures.append(1)
                    departure_logged = True
                    # Mark it finished so we don't log it again
                    obj.finished = True
                    
        # Now, loop through all the blobs in the current frame that were NOT matched to a history
        for i, (cx, cy, bbox) in enumerate(current_detections):
            if i not in used_detections:
                # This must be a brand new suitcase entering the screen! Create a new TrackedObject.
                new_obj = TrackedObject(next_object_id, (cx, cy), bbox, frame_count)
                # Add it to our active dictionary
                new_tracked_objects[next_object_id] = new_obj
                # Increment the global ID counter for the next new object
                next_object_id += 1
                
        # Overwrite the old dictionary with the newly updated one for the next loop iteration
        tracked_objects = new_tracked_objects
        
        # Append a 0 to rolling windows only if no arrival/departure was logged this frame
        # The deque's maxlen handles auto-eviction, so no manual popleft is needed
        if not arrival_logged:
            recent_arrivals.append(0)
        if not departure_logged:
            recent_departures.append(0)

        # ── Global Status Logic ──────────────────────────────────────────────────
        # First compute the raw (unsmoothed) status for this frame
        if active_confirmed == 0 or moving_count == 0:
            # Increment the debounce counter (wait a moment before declaring it dead)
            idle_debounce_counter += 1
            # If the belt has been empty for 2 full seconds...
            if idle_debounce_counter > fps * 2:
                raw_status = "IDLE"
            else:
                # Hold previous status during the debounce window
                raw_status = status
        # If there ARE moving suitcases...
        else:
            # Reset the idle timer
            idle_debounce_counter = 0
            # Calculate the average Y-movement of all active suitcases
            avg_dy = total_dy / moving_count
            
            # If the average movement is strongly upward (negative Y on screen coordinates)...
            if avg_dy < -5:
                raw_status = "LOADING"
            # If the average movement is strongly downward (positive Y on screen coordinates)...
            elif avg_dy > 5:
                raw_status = "UNLOADING"
            # If it's moving, but mostly sideways (no strong Y vector)...
            else:
                idle_debounce_counter += 1
                if idle_debounce_counter > fps * 2:
                    raw_status = "IDLE"
                else:
                    raw_status = status  # hold during debounce
        
        # Apply majority-vote smoothing over a 1-second window to prevent flicker
        status_history.append(raw_status)
        vote_counts = Counter(status_history)
        status = vote_counts.most_common(1)[0][0]
        
        # Set status color based on the smoothed result
        if status == "LOADING":
            status_color = (0, 255, 255)   # yellow
        elif status == "UNLOADING":
            status_color = (0, 165, 255)   # orange
        else:
            status_color = (150, 150, 150)  # gray

        # Calculate the elapsed time of the video in standard format (HH:MM:SS.ms)
        video_secs = frame_count / fps
        ts_str = f"{int(video_secs//3600):02d}:{int((video_secs%3600)//60):02d}:{video_secs%60:05.2f}"

        # ── Event Logging Logic ──────────────────────────────────────────────────
        # Log any meaningful status transition, not just IDLE → active
        if status != prev_status and status != "IDLE":
            # Increment the event counter
            event_count += 1
            
            # Generate a unique filename for the event snapshot
            snap_name = f"event_{event_count:03d}_{status}_{ts_str.replace(':','').replace('.','')}.jpg"
            snap_path = os.path.join(event_dir, snap_name)
            
            # Draw a clear event banner on a copy of the frame before saving it
            snap = frame.copy()
            h_frame, w_frame = frame.shape[:2]
            cv2.putText(snap, f"EVENT #{event_count}: {status} STARTED",
                        (10, h_frame - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(snap, f"Timestamp: {ts_str}  Frame: {frame_count}",
                        (10, h_frame - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            # Save the snapshot to the hard drive
            cv2.imwrite(snap_path, snap)
            
            # Append the event data to the CSV log file
            with open(events_csv, 'a') as f:
                f.write(f"{event_count},{status},{ts_str},{frame_count},{snap_name}\n")
                
            # Print the notification to the terminal
            print(f"[EVENT #{event_count}] {status} started at {ts_str} (frame {frame_count}) -> {snap_path}")

        # Save the current status to check against next frame
        prev_status = status

        # ── Drawing the HUD (Heads Up Display) ───────────────────────────────────
        # Define the anchor coordinates for the text on the screen
        hud_x = 10
        hud_y = 20
        
        # Draw the overall STATUS (e.g., "STATUS: LOADING")
        cv2.putText(frame, f"STATUS: {status}", (hud_x, hud_y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 2)
        # Draw the number of active objects currently tracked
        cv2.putText(frame, f"Objects: {active_confirmed}", (hud_x, hud_y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        # Draw the video timestamp
        cv2.putText(frame, f"Time: {ts_str}", (hud_x, hud_y + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            
        # Display the fully processed and annotated frame in the playback window
        cv2.imshow('Status Detector', frame)
        
        # Wait for the calculated frame delay. Mask out modifiers.
        key = cv2.waitKey(frame_delay) & 0xFF
        # If the user presses 'q', gracefully exit the video playback loop
        if key == ord('q'):
            break
            
        # Increment the frame counter for the next loop iteration
        frame_count += 1
        
    # Once the loop exits, release the video file from memory
    cap.release()
    # Close all OpenCV windows
    cv2.destroyAllWindows()
    # Print completion message
    print("Status detection finished.")

# Standard Python boilerplate to ensure the script only runs when executed directly
if __name__ == '__main__':
    # Initialize the Argument Parser to handle command-line flags
    parser = argparse.ArgumentParser()
    # Required argument: path to the video file
    parser.add_argument('--video', type=str, required=True)
    # Minimum and Maximum area thresholds for the blobs to be considered valid objects
    parser.add_argument('--min_area', type=int, default=800, help="Minimum contour area to detect")
    parser.add_argument('--max_area', type=int, default=25000, help="Maximum contour area to detect")
    # How many frames an object must exist before it's trusted
    parser.add_argument('--min_frames', type=int, default=10, help="Minimum frames tracked before confirming")
    # Expected angle of the conveyor belt (unused logic but still parsed)
    parser.add_argument('--belt_angle', type=float, default=30.0,
                        help="Expected belt angle in degrees (0=horizontal, 90=vertical).")
    # How far the object can deviate from the expected belt angle
    parser.add_argument('--angle_threshold', type=float, default=20,
                        help="Max allowed deviation from belt_angle in degrees (default: 20)")
    # MOG2 background subtractor sensitivity
    parser.add_argument('--var_threshold', type=int, default=16,
                        help="Background subtractor sensitivity. Lower = more sensitive (default: 16). Try 4-8 for glass/transparent-cover belts.")
    # How many frames an object can vanish before being deleted from memory
    parser.add_argument('--max_missing', type=int, default=15,
                        help="Max consecutive frames a tracked object can disappear before being dropped (default: 15). Raise for transparent-cover belts.")
    # Flag to enable CLAHE contrast boosting (great for night videos)
    parser.add_argument('--use_clahe', action='store_true',
                        help="Apply CLAHE contrast enhancement before detection. Use for glass/low-contrast belts.")
    # Number parameter to apply non-linear gamma brightening
    parser.add_argument('--brightness_gamma', type=float, default=1.0,
                        help="Gamma correction for night videos. >1.0 makes dark areas brighter (e.g. 1.5 to 2.0). Default 1.0.")
    
    # Parse the arguments provided by the user in the terminal
    args = parser.parse_args()

    # Call the main pipeline function using the parsed arguments
    run_status_detector(
        args.video,
        min_area=args.min_area,
        max_area=args.max_area,
        min_frames_visible=args.min_frames,
        belt_angle=args.belt_angle,
        angle_threshold=args.angle_threshold,
        var_threshold=args.var_threshold,
        use_clahe=args.use_clahe,
        brightness_gamma=args.brightness_gamma,
        max_missing=args.max_missing,
    )
