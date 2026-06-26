# Baggage Status Detector: Complete Overview

This document serves as a comprehensive guide to the computer vision pipeline built for tracking and logging airport conveyor belt activity.

## Core Files

1. **`status_detector.py`**: The main computer vision application. It reads video feeds, tracks suitcases via background subtraction and mathematical morphology, and logs loading/unloading events to a CSV file.
2. **`stabilize.py`**: A preprocessing utility script that utilizes Lucas-Kanade Optical Flow to iron out extreme camera shake in raw footage before it is fed into the status detector.

---

## The Pipeline Flow (Phase by Phase)

> [!NOTE]
> The entire pipeline operates autonomously after the initial frame configuration.

### Phase 1: Setup & The "Active Zone" (Frames 0-1)
1. **Initialization:** The script reads terminal arguments, opens the `.mp4` video, and creates the `pipeline_output` folders and `events.csv` log file.
2. **ROI Selection:** On the very first frame, it pauses the video and prompts the user to draw a polygon. 
   - **Effect:** This creates an "Active Zone" (ROI Mask). The script will completely ignore any movement that happens outside of this shape, ensuring it doesn't accidentally track baggage handlers walking in the background.

### Phase 2: Seeing in the Dark (Preprocessing)
3. **Enhancement:** If the `--brightness_gamma` or `--use_clahe` flags are passed, the script artificially brightens the image and boosts the contrast. 
   - **Effect:** This allows the computer to see suitcases even in the dead of night or when looking through dirty/reflective glass covers over the belt.

### Phase 3: Finding Moving Objects (Background Subtraction)
4. **MOG2 Algorithm:** The script feeds the frame into the Background Subtractor. MOG2 "memorizes" what the empty conveyor belt looks like. When a suitcase slides into the frame, MOG2 notices the difference and spits out a black-and-white image where the static background is pitch black, and the moving suitcase is stark white.

### Phase 4: Cleaning up the Mess (Morphology)
5. **Erosion & Dilation:** The raw black-and-white image from MOG2 is usually noisy (e.g., static on the camera looks like tiny white specks). The script uses mathematical "morphology" to erase tiny specks (Erosion) and then expands the remaining large white blobs (Dilation) so that a suitcase looks like one solid, unbroken white block.

---

## Phase 5: The Bouncer (Filtering Gauntlet)

> [!IMPORTANT]
> The script draws outlines (contours) around the white blocks. Before it accepts a block as a "suitcase", it runs it through a gauntlet of specific filters. If a white blob fails even one of these filters, it is instantly rejected.

- **ROI Boundary Filter:** Is the center of the object completely inside the polygon you drew on Frame 1?
- **Area Filter (`min_area` / `max_area`):** Is the object too tiny to be a suitcase (like a bird), or so massively huge that it's just a camera glitch affecting the whole frame?
- **Long Artifact Filter (`aspect_ratio > 4.0`):** Is the object incredibly long and thin? (This rejects moving railings, wing edges, or long sliding shadows).
- **Standing Human Filter (Aspect Ratio > 1.5 + Vertical Angle):** Is the object tall and vertically oriented (standing straight up between 60 and 120 degrees)? (This rejects baggage handlers walking past the camera).
- **Solidity Filter (`solidity < 0.70`):** Is the object a rigid, blocky rectangle? Solidity compares the object's actual area to its outermost tightly-wrapped bounding box. A blocky suitcase gets a score near 1.0. A human with arms and legs sticking out gets a low score and is rejected.

---

## Phase 6: Memory & Tracking
7. **Connecting the Dots:** The script looks at the surviving suitcases and compares them to the suitcases it saw in the *previous* frame. If a new suitcase is sitting just a few pixels away from an old suitcase, it connects the dots and realizes it is the same object.
8. **Object Confirmation:** It refuses to trust an object immediately. Only if an object survives being tracked for **10 continuous frames** (`min_frames_visible`), AND has physically moved at least **15 pixels**, does it turn green and get officially counted. 
   - **Effect:** This prevents a random 2-frame glitch from triggering a fake loading event.

## Phase 7: The Hive Mind (Status Determination)
9. **Calculating Direction:** It calculates the average movement of *all* the green suitcases currently on the screen. 
   - If the average movement is strongly upwards -> The belt is **LOADING**.
   - If the average movement is strongly downwards -> The belt is **UNLOADING**.
   - If there are zero green suitcases on screen for 2 full seconds (`idle_debounce_counter`) -> The belt is **IDLE**. (The 2-second delay prevents the status from flickering wildly if a bag gets temporarily blocked from view).

## Phase 8: Logging the Evidence
10. **The Snapshot:** The exact millisecond the global status flips from IDLE to LOADING or UNLOADING, the script pauses. It takes a screenshot of the video, writes an event banner across it, saves the image to your hard drive, and writes a permanent log into the `events.csv` file. 

### Visual Examples

Here are exact snapshot artifacts generated by Phase 8 of the pipeline:

![Unloading Event Snapshot](/Users/jignesh/.gemini/antigravity-ide/brain/b0cbc109-c401-4763-8b86-06ce2dab37fa/event_001_UNLOADING_00000327.jpg)

![Loading Event Snapshot](/Users/jignesh/.gemini/antigravity-ide/brain/b0cbc109-c401-4763-8b86-06ce2dab37fa/event_004_LOADING_00011845.jpg)
