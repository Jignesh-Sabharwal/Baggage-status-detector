# Import OpenCV for video processing, optical flow, and image warping
import cv2
# Import NumPy for array manipulations, math operations, and matrix math
import numpy as np
# Import os for file path joining and directory creation
import os
# Import sys (unused in this specific script but kept for standard operations)
import sys

# Function to calculate the moving average of a data curve (used to smooth camera shake)
def movingAverage(curve, radius):
    # The total size of the smoothing window is the radius on both sides plus the center point
    window_size = 2 * radius + 1
    # Gaussian kernel: nearby frames get more weight than distant ones
    # This preserves intentional pans while still removing high-frequency jitter
    x = np.arange(window_size) - radius
    kernel = np.exp(-0.5 * (x / (radius / 3.0)) ** 2)
    kernel /= kernel.sum()
    # Add padding to the boundaries of the curve so the convolution doesn't crash at the edges
    curve_pad = np.pad(curve, (radius, radius), 'edge')
    # Apply convolution (sliding the Gaussian window across the curve)
    curve_smoothed = np.convolve(curve_pad, kernel, mode='same')
    # Remove the artificial padding we added earlier to restore the original array length
    curve_smoothed = curve_smoothed[radius:-radius]
    return curve_smoothed

# Function to apply the moving average filter to all three dimensions of camera movement (X, Y, Angle)
def smooth(trajectory, smoothing_radius):
    # Make a copy of the raw trajectory data so we don't modify the original
    smoothed_trajectory = np.copy(trajectory)
    # Loop through the 3 columns of data: 0=dx, 1=dy, 2=da (angle)
    for i in range(3):
        # Overwrite the column with the mathematically smoothed version
        smoothed_trajectory[:,i] = movingAverage(trajectory[:,i], radius=smoothing_radius)
    return smoothed_trajectory

# Function to zoom into the video slightly to hide black borders caused by moving the frame to stabilize it
def fixBorder(frame, scale=1.04):
    # Get the dimensions of the frame
    s = frame.shape
    # Create a rotation matrix that rotates by 0 degrees but scales/zooms the image
    # The scale factor is now adaptive based on actual displacement (see crop_scale)
    T = cv2.getRotationMatrix2D((s[1]/2, s[0]/2), 0, scale)
    # Apply the warp affine transformation to stretch the image
    frame = cv2.warpAffine(frame, T, (s[1], s[0]))
    return frame

# Main function to stabilize a shaky video using Optical Flow
def stabilize_video(input_path, output_path, smoothing_radius=50):
    print(f"Processing {input_path}...")
    # Open the input video file
    cap = cv2.VideoCapture(input_path)
    
    # Extract the total number of frames in the video
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # Extract the pixel width of the video
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    # Extract the pixel height of the video
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # Extract the frames per second (framerate)
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    # Define the video codec for saving the output. 'mp4v' is standard for .mp4 files.
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    # Create the VideoWriter object that will physically build the output file
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Read the very first frame of the video
    _, prev = cap.read()
    # If the video is empty, abort the function
    if prev is None:
        return
    # Convert the first frame to grayscale (Optical flow requires grayscale, not color)
    prev_gray = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
    
    # Create a background subtractor to identify moving regions (suitcases, people)
    # Features on moving objects contaminate the camera motion estimate, causing phantom wobble
    bg_sub = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=50, detectShadows=False)
    # Seed the background model with the first frame
    fg_mask = bg_sub.apply(prev_gray)
    
    # Create a giant array of zeros to store the raw frame-to-frame shifts (dx, dy, da)
    # It has n_frames-1 rows because the first frame is the baseline (0 shift)
    transforms = np.zeros((n_frames-1, 3), np.float32) 

    # Loop through the video to calculate how much the camera moved between each frame
    for i in range(n_frames-1):
        # Build a mask of static regions by inverting the dilated foreground mask
        # This prevents features on moving suitcases from contaminating the camera motion estimate
        dilated_fg = cv2.dilate(fg_mask, np.ones((31, 31), np.uint8), iterations=2)
        static_mask = cv2.bitwise_not(dilated_fg)
        
        # Find features ONLY on the static background (walls, floor, railings)
        prev_pts = cv2.goodFeaturesToTrack(prev_gray,
                                         maxCorners=200,
                                         qualityLevel=0.01,
                                         minDistance=30,
                                         blockSize=3,
                                         mask=static_mask)
        
        # Fallback: if the mask was too aggressive and killed all features, retry without mask
        if prev_pts is None or len(prev_pts) < 4:
            prev_pts = cv2.goodFeaturesToTrack(prev_gray,
                                             maxCorners=200,
                                             qualityLevel=0.01,
                                             minDistance=30,
                                             blockSize=3)
        
        # Read the next sequential frame
        success, curr = cap.read()
        # Break if the video ends early
        if not success:
            break
        
        # Convert the current frame to grayscale
        curr_gray = cv2.cvtColor(curr, cv2.COLOR_BGR2GRAY)
        # Update the background model with the current frame for the next iteration's mask
        fg_mask = bg_sub.apply(curr_gray)

        # If no features could be found at all, assume zero camera motion for this frame
        if prev_pts is None or len(prev_pts) < 3:
            transforms[i] = [0, 0, 0]
            prev_gray = curr_gray
            if i % 100 == 0:
                print(f"Analyzing frame {i}/{n_frames} - no features found")
            continue

        # Use Lucas-Kanade Optical Flow to figure out exactly where the points moved
        curr_pts, status, err = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, prev_pts, None)

        # Filter points: keep only successfully tracked AND low-error points
        # The err array was previously ignored — bad tracks degraded motion estimates
        good = (status.flatten() == 1) & (err.flatten() < 12.0)
        prev_pts = prev_pts[good]
        curr_pts = curr_pts[good]

        # If too few reliable points survived filtering, assume zero motion
        if len(prev_pts) < 3:
            transforms[i] = [0, 0, 0]
            prev_gray = curr_gray
            continue

        # Calculate a rigid transformation matrix (shift + rotation) that best explains the point movement
        m, inliers = cv2.estimateAffinePartial2D(prev_pts, curr_pts)
        
        # If the tracking completely failed (e.g., solid white wall, no features)
        if m is None:
            # Assume the camera didn't move at all to prevent a crash
            m = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
            
        # Extract the horizontal camera shift (dx)
        dx = m[0,2]
        # Extract the vertical camera shift (dy)
        dy = m[1,2]

        # Extract the camera rotation angle using trigonometry
        da = np.arctan2(m[1,0], m[0,0])

        # Store these raw shake values into our giant array
        transforms[i] = [dx, dy, da]

        # Make the current frame the "previous" frame for the next loop iteration
        prev_gray = curr_gray

        # Print a status update to the console every 100 frames so the user knows it hasn't frozen
        if i % 100 == 0:
            print(f"Analyzing frame {i}/{n_frames} - track success")
            
    print("Computing trajectory and smoothing...")
    # Calculate the absolute camera trajectory by summing up the frame-to-frame shifts
    # (e.g., if frame 1 shifts right 5px, and frame 2 shifts right 5px, the camera is at +10px)
    trajectory = np.cumsum(transforms, axis=0)

    # Apply the moving average filter to iron out the jitter/shake from the trajectory
    smoothed_trajectory = smooth(trajectory, smoothing_radius)

    # Calculate the exact difference between the shaky camera and the smooth ideal path
    difference = smoothed_trajectory - trajectory

    # Apply that corrective difference back to the individual frame shifts
    transforms_smooth = transforms + difference
    
    # Calculate adaptive crop scale based on actual maximum displacement
    # Instead of a fixed 4% zoom, scale proportionally to how much correction was needed
    max_dx = np.max(np.abs(transforms_smooth[:, 0]))
    max_dy = np.max(np.abs(transforms_smooth[:, 1]))
    crop_scale = 1.0 + max(max_dx / width, max_dy / height) * 2.5
    crop_scale = float(np.clip(crop_scale, 1.02, 1.15))  # Between 2% and 15%
    print(f"Adaptive crop scale: {crop_scale:.4f}")
    
    print("Applying smoothing to frames...")
    # Reset the video reader back to frame 0 so we can process the video a second time
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    
    # Loop through the video a second time to actually warp the images
    for i in range(n_frames-1):
        # Read the frame
        success, frame = cap.read()
        if not success:
            break
        
        # Get the corrected, smooth transformation values for this specific frame
        dx = transforms_smooth[i,0]
        dy = transforms_smooth[i,1]
        da = transforms_smooth[i,2]

        # Build an OpenCV transformation matrix using the smoothed values
        m = np.zeros((2,3), np.float32)
        m[0,0] = np.cos(da)
        m[0,1] = -np.sin(da)
        m[1,0] = np.sin(da)
        m[1,1] = np.cos(da)
        m[0,2] = dx
        m[1,2] = dy

        # Shift and rotate the frame image in the opposite direction of the shake to cancel it out
        frame_stabilized = cv2.warpAffine(frame, m, (width,height))

        # Zoom in slightly so we don't see the black empty borders created by shifting the frame
        frame_stabilized = fixBorder(frame_stabilized, crop_scale)

        # Write the perfectly stabilized frame to the output video file
        out.write(frame_stabilized)
        
        # Print a status update every 100 frames
        if i % 100 == 0:
            print(f"Writing stabilized frame {i}/{n_frames}")

    # Close the input video file
    cap.release()
    # Close and save the output video file
    out.release()
    print(f"Saved stabilized video to {output_path}")

# Run this block if the script is executed directly from the terminal
if __name__ == '__main__':
    # Create the output directory if it doesn't exist yet
    os.makedirs('stabilized_videos', exist_ok=True)
    # Define the directory where the raw shaky videos are stored
    input_dir = 'videos'
    
    # Loop through every file inside the videos folder
    for f in os.listdir(input_dir):
        # Only process files that end in .mp4 (ignore hidden system files or images)
        if f.endswith('.mp4'):
            # Build the full path to the input video
            in_path = os.path.join(input_dir, f)
            # Build the full path to where we want to save the stabilized output
            out_path = os.path.join('stabilized_videos', f'stab_{f}')
            
            # Check if we already stabilized this video on a previous run
            if not os.path.exists(out_path):
                # If not, run the stabilization algorithm!
                stabilize_video(in_path, out_path)
            else:
                # If yes, skip it to save time
                print(f"{out_path} already exists, skipping.")
