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
    # Define the mathematical filter (a flat 1D array where all weights are equal and sum to 1)
    f = np.ones(window_size)/window_size
    # Add padding to the boundaries of the curve so the convolution doesn't crash at the edges
    curve_pad = np.pad(curve, (radius, radius), 'edge')
    # Apply convolution (sliding the filter window across the curve to calculate local averages)
    curve_smoothed = np.convolve(curve_pad, f, mode='same')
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
def fixBorder(frame):
    # Get the dimensions of the frame
    s = frame.shape
    # Create a rotation matrix that rotates by 0 degrees but scales/zooms the image by 4% (1.04)
    # The center of the zoom is exactly the middle of the frame
    T = cv2.getRotationMatrix2D((s[1]/2, s[0]/2), 0, 1.04)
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
    
    # Create a giant array of zeros to store the raw frame-to-frame shifts (dx, dy, da)
    # It has n_frames-1 rows because the first frame is the baseline (0 shift)
    transforms = np.zeros((n_frames-1, 3), np.float32) 

    # Loop through the video to calculate how much the camera moved between each frame
    for i in range(n_frames-2):
        # Find strong corners/features in the previous grayscale frame that are easy to track
        prev_pts = cv2.goodFeaturesToTrack(prev_gray,
                                         maxCorners=200,    # Track up to 200 points
                                         qualityLevel=0.01, # Minimal quality threshold
                                         minDistance=30,    # Points must be at least 30 pixels apart
                                         blockSize=3)
        
        # Read the next sequential frame
        success, curr = cap.read()
        # Break if the video ends early
        if not success:
            break
        
        # Convert the current frame to grayscale
        curr_gray = cv2.cvtColor(curr, cv2.COLOR_BGR2GRAY) 

        # Use Lucas-Kanade Optical Flow to figure out exactly where the points from prev_gray moved to in curr_gray
        curr_pts, status, err = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, prev_pts, None) 

        # Ensure the number of tracked points in the output perfectly matches the input
        assert prev_pts.shape == curr_pts.shape 

        # Filter out points that the optical flow algorithm lost track of (status == 1 means success)
        idx = np.where(status==1)[0]
        prev_pts = prev_pts[idx]
        curr_pts = curr_pts[idx]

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
    
    print("Applying smoothing to frames...")
    # Reset the video reader back to frame 0 so we can process the video a second time
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    
    # Loop through the video a second time to actually warp the images
    for i in range(n_frames-2):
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
        frame_stabilized = fixBorder(frame_stabilized)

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
