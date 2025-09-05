
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Import image
image_path = Path("_____.jpg") # TYPE FILE NAME IN QUOTES
image = cv2.imread(str(image_path))


from skimage import exposure, img_as_ubyte
 
def autoscale_skimage_stretch(img, p2 = 2, p98 = 98): # Testing: 2, 60
    
    # Apply contrast stretching based on the 2nd and 98th percentiles
    stretched_img = exposure.rescale_intensity(img, in_range = tuple(np.percentile(img, (p2, p98))))

    # Convert back to uint8 for display purposes
    stretched_img = img_as_ubyte(stretched_img)
    return stretched_img


gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) # Convert to grayscale
blurred = cv2.bilateralFilter(gray, d = 20, sigmaColor = 75, sigmaSpace = 75) # Remove noise and preserve edges
enhanced = autoscale_skimage_stretch(blurred)
img = enhanced


# Flatten image for sorting
flat = img.flatten()

# Estimate background intensity (average of lower 50%)
sorted_pixels = np.sort(flat)
lower_50 = sorted_pixels[:len(sorted_pixels) // 2]
background_intensity = np.mean(lower_50) 

# Estimate signal intensity (average of top 5%)
top_percent = 0.05
num_top = int(len(sorted_pixels) * top_percent)
signal_pixels = sorted_pixels[-num_top:]
signal_intensity = np.mean(signal_pixels)

# Calculate signal-to-noise ratio (SNR)
snr = signal_intensity / background_intensity

# Normalize and enhance image
img_float = img.astype(np.float32)
normalized = (img_float - background_intensity) * snr * 0.005 # scaling
normalized = np.clip(normalized, 0, 255).astype(np.uint8)

# Apply thresholding
_, binary = cv2.threshold(normalized, 1, 255, cv2.THRESH_BINARY)



# Display image function
def show_image(img, title, cmap, overlay = None):
    plt.figure(figsize = (8, 8))
    plt.imshow(img, cmap) # Renders image onto the plot
    if overlay:            
        for coords, color, label, size, style in overlay:
            if style == 'scatter':
                plt.scatter(*coords, c = color, label = label, s = size)
                plt.legend()
            elif style == 'plot':
                plt.plot(coords[0], coords[1], color = color, linewidth = size, label = label)    
        
        
    # Draw scale (placement currently adapted for square images)
    microns = 100
    pixels_per_micron = 1 / 0.611
    bar_length_px = int(microns * pixels_per_micron)
    img_height, img_width = img.shape[:2]
    bar_x = int(0.85 * img_width)
    bar_y = int(0.95 * img_height)
    plt.plot([bar_x, bar_x + bar_length_px], [bar_y, bar_y], color = 'white', linewidth = 3)
    plt.text(bar_x + 2, bar_y - 20, f'{microns} µm', color = 'white', fontsize = 12) 
    
    plt.title(title)
    plt.axis('off') # Hides the x and y axis' ticks and labels
    plt.show()


# Show images at each step of preprocessing
show_image(image[..., ::-1], "Original", None)
show_image(gray, "Grayscale", 'gray')
show_image(blurred, "Blurred", 'gray')
show_image(enhanced, "Enhanced Contrast", 'gray')
show_image(binary, "Thresholded", 'gray')



# Apply morphology and find contours
kernel = np.ones((3, 3), np.uint8)
it = 1
opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations = it)
contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

while len(contours) > 1:
    print(f"{cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)}")
    show_image(opened, "Morphology Iterations: " + str(it), 'gray')
    it += 1
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations = it)
    contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

show_image(opened, "After Morphology: " + str(it), 'gray')
largest_contour = max(contours, key = cv2.contourArea)



# Compute coordinates of the center of mass for the neuron center
M = cv2.moments(largest_contour)
cx = int(M["m10"] / M["m00"]) # m00: amount of pixels, m10: sum of x-coordinates of all pixels
cy = int(M["m01"] / M["m00"]) # m01: sum of y-coordinates of all pixels

# Display results
output = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) # Allows colored outlines and shapes
cv2.circle(output, (cx, cy), 5, (0, 0, 255), -1) # Red dot representing center of mass
cv2.drawContours(output, [largest_contour], -1, (0, 255, 0), 2) # Green outline representing neuron center

output_rgb = cv2.cvtColor(output, cv2.COLOR_BGR2RGB) # Convert image to RGB to use function
show_image(output_rgb, "Neuron with Detected Center", None)



from skimage.morphology import skeletonize

# Check if the image is binary (threshold made each pixel either black or white)
binary_skeleton = (binary > 0).astype(np.uint8)
skeleton = skeletonize(binary_skeleton) # Skeletonize reduces all branches to a 1-px size

# Display skeleton
show_image(skeleton, "Skeletonized Neuron", 'gray')

# Create an empty mask to overlay neuron center
center_mask = np.zeros_like(skeleton, dtype = np.uint8)

# Fill in the region inside the largest contour
cv2.drawContours(center_mask, [largest_contour], -1, color = 255, thickness = -1)

# Dilation of the mask to include the border (iterations can be adjusted)
dilated_center_mask = cv2.dilate(center_mask, np.ones((7, 7), np.uint8), iterations = 1)


from skan import csr

# Remove all skeleton pixels that are inside the neuron center
skeleton[center_mask > 0] = 0



from scipy.ndimage import convolve

# Define a 3x3 kernel to count neighbors
kernel = np.array([[1, 1, 1],
                   [1, 0, 1],  # 0 in the center to count the surroundings of the pixel, 
                   [1, 1, 1]]) # but not the pixel itself

# Count neighbors of each pixel in the skeleton
neighbors = convolve(skeleton.astype(int), kernel, mode = 'constant', cval = 0)

# Find endpoints and branch points
endpoints = (skeleton == 1) & (neighbors == 1) # Pixels with one neighbor
branch_points = (skeleton == 1) & (neighbors >= 3) # Pixels with three or more neighbors
num_endpoints = np.count_nonzero(endpoints)
num_branch_points = np.count_nonzero(branch_points)

print(f"Endpoints: {num_endpoints}")
print(f"Branch Points: {num_branch_points}")

# Show overlay
end_coords = np.where(endpoints)[::-1]
branch_coords = np.where(branch_points)[::-1]
overlay = [(end_coords, 'red', 'Endpoints', 10, 'scatter'), (branch_coords, 'blue', 'Branch Points', 10, 'scatter')]
show_image(skeleton, "Endpoints and Branch Points", 'gray', overlay)



# Analyze skeleton and find all distances between each branch point and endpoint
skeleton_obj = csr.Skeleton(skeleton) # Rebuild after cleanup
branch_lengths = skeleton_obj.path_lengths()

print("Node lengths:")
for i, length in enumerate(branch_lengths):
    print(f"Node {i + 1}: {length:.2f} pixels")

branch_data = csr.summarize(skeleton_obj)
print(branch_data[['branch-distance', 'euclidean-distance', 'branch-type']])

# Visualization of skeleton graph
skeleton_coords = (skeleton_obj.coordinates[:, 1], skeleton_obj.coordinates[:, 0])
overlay_skeleton = [(skeleton_coords, 'red', 'Skeleton', 1, 'scatter')]
show_image(img, "Skeleton Overlay on Image", 'gray', overlay_skeleton)


# # Stitching gaps; if the image is sufficiently clear, this section can be left commented out
# from scipy.spatial import distance
# import cv2

# # Get coordinates of endpoints (as lists of (y, x))
# endpoints_coords = np.column_stack(np.where(endpoints))

# # Parameters
# max_stitch_dist = 50 # Max distance (pixels) to consider stitching

# # Make a copy to draw new lines and ensure it is uint8 (not bool)
# skeleton_filled = skeleton.copy().astype(np.uint8)


# # Compare every pair of endpoints
# for i in range(len(endpoints_coords)):
#     for j in range(i + 1, len(endpoints_coords)):
#         pt1 = endpoints_coords[i]
#         pt2 = endpoints_coords[j]

#         dist = np.linalg.norm(pt1 - pt2)
#         if dist <= max_stitch_dist:
#             # Don't draw line if it crosses through the dilated soma mask
#             line_mask = np.zeros_like(skeleton, dtype=np.uint8)
#             cv2.line(line_mask, (pt1[1], pt1[0]), (pt2[1], pt2[0]), 1, 1)

#             # Check if line overlaps with the dilated soma region
#             if np.any(dilated_center_mask[line_mask > 0] > 0):
#                 continue # Skip if line would pass through or touch soma buffer

#             # Otherwise, add the line to the skeleton
#             skeleton_filled[line_mask > 0] = 1


# # Identify the newly added pixels (present in skeleton_filled but not in skeleton)
# new_stitches = np.logical_and(skeleton_filled == 1, skeleton == 0)

# # Extract coordinates of new connections to plot as individual pixels or line segments
# y_coords, x_coords = np.where(new_stitches)
# overlay = []

# if len(x_coords) > 0:
#     overlay.append(((x_coords, y_coords), 'cyan', 'New Stitches', 1, 'scatter'))

# # Show stitched gaps on skeleton
# show_image(skeleton_filled, "Skeleton with Stitched Gaps", 'gray', overlay)


# # Optionally re-skeletonize the result to thin it back to 1px
# from skimage.morphology import skeletonize
# skeleton = skeletonize(skeleton_filled > 0).astype(np.uint8)

# neighbors = convolve(skeleton.astype(int), kernel, mode = 'constant', cval=0)
# endpoints = (skeleton == 1) & (neighbors == 1)
# branch_points = (skeleton == 1) & (neighbors >= 3)

# print("After stitching:")
# print(f"Endpoints: {np.count_nonzero(endpoints)}")
# print(f"Branch Points: {np.count_nonzero(branch_points)}")


# # Regenerate skeleton object from the updated skeleton
# skeleton_obj = csr.Skeleton(skeleton)

# # Visualization of updated skeleton graph
# skeleton_coords = (skeleton_obj.coordinates[:, 1], skeleton_obj.coordinates[:, 0])  # (x, y)
# overlay_skeleton = [(skeleton_coords, 'red', 'Skeleton', 1, 'scatter')]
# show_image(img, "Updated Skeleton Overlay on Image", 'gray', overlay_skeleton)



# Detect all branch nodes connected to the center
connected_branch_indices = []

for i, path in enumerate(skeleton_obj.paths_list()):
    
    # Convert coordinates to integers to allow center detection for filter
    coords = skeleton_obj.path_coordinates(i)
    coords = np.round(coords).astype(int)
    
    # Filter out coordinates of neuron center
    coords = coords[
        (coords[:, 0] >= 0) & (coords[:, 0] < center_mask.shape[0]) &
        (coords[:, 1] >= 0) & (coords[:, 1] < center_mask.shape[1])
    ]
    
    if len(coords) == 0:
        continue
    
    # Check if each branch path fits the required conditions
    touches_center = np.any(dilated_center_mask[coords[:, 0], coords[:, 1]] > 0) # Check if branch touches the dilated mask
    outside_center = np.any(center_mask[coords[:, 0], coords[:, 1]] == 0) # Check if branch extends outside the center
    if touches_center and outside_center: # If branch starts inside center and extends outward:
        connected_branch_indices.append(i)



# Get contour coordinates (green outline)
contour = np.squeeze(largest_contour)
x_outline = np.append(contour[:, 0], contour[0, 0])
y_outline = np.append(contour[:, 1], contour[0, 1])
outline_overlay = [( (x_outline, y_outline), 'lime', 'Neuron Outline', 1, 'plot')]

# Add filtered branches (red lines)
branch_overlays = []
for i in connected_branch_indices:
    coords = skeleton_obj.path_coordinates(i)
    x_branch, y_branch = coords[:, 1], coords[:, 0]
    branch_overlays.append(((x_branch, y_branch), 'red', 'Connected Branch', 1.2, 'plot'))

# Combine overlays
all_overlays = outline_overlay + branch_overlays

# Show final plot
show_image(img, "Neuron Center with Filtered Branches", 'gray', all_overlays)



print(f"Total branches: {len(skeleton_obj.paths_list())}")
print(f"Branches connected to center: {len(connected_branch_indices)}")
for i in connected_branch_indices:
    length = skeleton_obj.path_lengths()[i]
    print(f"Branch {i + 1}: {length:.2f} pixels")



# All Branch Paths Over Center Mask
all_branch_overlay = []
for i in range(len(skeleton_obj.paths_list())):
    coords = skeleton_obj.path_coordinates(i)
    x_branch, y_branch = coords[:, 1], coords[:, 0]
    all_branch_overlay.append(((x_branch, y_branch), 'red', None, 0.5, 'plot'))
show_image(center_mask, "All Branch Paths Over Center Mask", 'gray', all_branch_overlay)


# Branch Paths Over Dilated Center Mask
dilated_branch_overlay = []
for i in range(len(skeleton_obj.paths_list())):
    coords = skeleton_obj.path_coordinates(i)
    x_branch, y_branch = coords[:, 1], coords[:, 0]
    dilated_branch_overlay.append(((x_branch, y_branch), 'blue', None, 0.5, 'plot'))
show_image(dilated_center_mask, "Branch Paths Over Dilated Center Mask", 'gray', dilated_branch_overlay)


from collections import deque

graph = csr.summarize(skeleton_obj)
node_coords = skeleton_obj.coordinates.astype(int)

# Get initial node indices from connected branches
start_nodes = set()

for path_idx in connected_branch_indices:
    src = graph['node-id-src'][path_idx]
    dst = graph['node-id-dst'][path_idx]
    start_nodes.add(src)
    start_nodes.add(dst)

print(f"Start node indices (from connected branches): {sorted(start_nodes)}")

# Find all connected branches by tracing all paths from the center branches to far ends
# This ensures that all disconnected branches (noise) is removed from the data
visited_paths = set()
visited_nodes = set(start_nodes)
queue = deque(start_nodes)

while queue:
    current_node = queue.popleft()

    for path_idx in range(len(graph)):
        if path_idx in visited_paths:
            continue

        src = graph['node-id-src'][path_idx]
        dst = graph['node-id-dst'][path_idx]

        if current_node in (src, dst):
            visited_paths.add(path_idx)
            neighbor = dst if current_node == src else src
            if neighbor not in visited_nodes:
                visited_nodes.add(neighbor)
                queue.append(neighbor)

# Results
fully_connected_branch_indices = sorted(visited_paths)
print(f"Fully connected branches: {fully_connected_branch_indices}")

# Prepare overlay for fully connected branches
connected_path_overlay = []
for i in fully_connected_branch_indices:
    coords = skeleton_obj.path_coordinates(i)
    x, y = coords[:, 1], coords[:, 0]
    connected_path_overlay.append(((x, y), 'magenta', 'Connected Path', 1.2, 'plot'))

# Show using the show_image function
show_image(img, "Branches Traced Back to Center", 'gray', connected_path_overlay)


# Reconstruct the filtered skeleton mask
filtered_skeleton = np.zeros_like(skeleton, dtype = bool)

for i in fully_connected_branch_indices:
    coords = skeleton_obj.path_coordinates(i)
    filtered_skeleton[coords[:, 0], coords[:, 1]] = 1

# Count neighbors using 3x3 convolution
kernel = np.array([[1, 1, 1],
                   [1, 0, 1],
                   [1, 1, 1]])

neighbors = convolve(filtered_skeleton.astype(int), kernel, mode = 'constant', cval = 0)

# Identify endpoints and branch points
endpoints = (filtered_skeleton == 1) & (neighbors == 1)
branch_points = (filtered_skeleton == 1) & (neighbors >= 3)

num_endpoints = np.count_nonzero(endpoints)
num_branch_points = np.count_nonzero(branch_points)

print(f"[Filtered Skeleton] Endpoints: {num_endpoints}")
print(f"[Filtered Skeleton] Branch Points: {num_branch_points}")

# Overlay visualization
end_coords = np.where(endpoints)[::-1]         # (x, y)
branch_coords = np.where(branch_points)[::-1]  # (x, y)

filtered_overlay = [
    (end_coords, 'red', 'Filtered Endpoints', 10, 'scatter'),
    (branch_coords, 'blue', 'Filtered Branch Points', 10, 'scatter')
]

show_image(filtered_skeleton, "Filtered Endpoints and Branch Points", 'gray', filtered_overlay)


# After reconstructing filtered_skeleton:
total_node_pairs = []

# Iterate over all fully connected path indices and sum each segment only once
visited_segments = set()
total_length_px_nodes = 0.0

for path_idx in fully_connected_branch_indices:
    coords = skeleton_obj.path_coordinates(path_idx)
    for j in range(len(coords) - 1):
        seg = tuple(sorted((tuple(coords[j]), tuple(coords[j+1]))))
        if seg not in visited_segments:
            visited_segments.add(seg)
            total_length_px_nodes += np.linalg.norm(coords[j+1] - coords[j])

total_length_um_nodes = total_length_px_nodes * 0.611
print(f"Total neuron length (unique segments): {total_length_um_nodes:.2f} µm")



# 1-7: Using pathfinding to determine logical branches (neurites)
import time
import numpy as np

# Build adjacency list from only fully connected branches 
print("[1] Building adjacency list...")
start_time = time.time()

adjacency = {}
for i in fully_connected_branch_indices:
    src = graph["node-id-src"][i]
    dst = graph["node-id-dst"][i]

    # Only add if both nodes are in the visited node set
    if src in visited_nodes and dst in visited_nodes:
        adjacency.setdefault(src, []).append(dst)
        adjacency.setdefault(dst, []).append(src)

print(f"    -> Done. ({len(adjacency)} nodes) Time: {time.time() - start_time:.2f}s")


# Find center-connected nodes using connected_branch_indices
print("[2] Gathering center-connected nodes from branch paths...")
start_time = time.time()
center_connected_nodes = set()

for path_index in connected_branch_indices:
    coords = np.round(skeleton_obj.path_coordinates(path_index)).astype(int)

    # Remove any out-of-bound coordinates
    coords = coords[
        (coords[:, 0] >= 0) & (coords[:, 0] < center_mask.shape[0]) &
        (coords[:, 1] >= 0) & (coords[:, 1] < center_mask.shape[1])
    ]

    if coords.size == 0:
        continue

    # Determine which end of the branch is in the center
    start_in_center = dilated_center_mask[coords[0, 0], coords[0, 1]] > 0
    end_in_center = dilated_center_mask[coords[-1, 0], coords[-1, 1]] > 0

    node_id_src = graph["node-id-src"][path_index]
    node_id_dst = graph["node-id-dst"][path_index]

    # Use the node that touches the center
    center_node = node_id_src if start_in_center else node_id_dst if end_in_center else None
    if center_node is not None and center_node in visited_nodes:
        center_connected_nodes.add(center_node)

print(f"    -> Final set: {len(center_connected_nodes)} center-connected nodes. Time: {time.time() - start_time:.2f}s")


# Identify terminal end nodes
print("[3] Identifying end nodes...")
start_time = time.time()
degrees = {node: len(neighbors) for node, neighbors in adjacency.items()}
end_nodes = [node for node, neighbors in adjacency.items() if len(neighbors) == 1 and node in visited_nodes and node not in center_connected_nodes]
print(f"    -> Found {len(end_nodes)} end nodes. Time: {time.time() - start_time:.2f}s")


import heapq

def dijkstra_shortest_paths(adjacency, start_node, end_nodes):
    # Find shortest paths from start_node to all end_nodes using Dijkstra's algorithm
    heap = [(0, start_node, [start_node])]  # (distance, current_node, path)
    visited = {}
    found_paths = []

    while heap:
        cost, current, path = heapq.heappop(heap)

        if current in visited:
            continue
        visited[current] = cost

        if current in end_nodes and current != start_node:
            found_paths.append(path)
            continue

        for neighbor in adjacency.get(current, []):
            if neighbor not in visited:
                heapq.heappush(heap, (cost + 1, neighbor, path + [neighbor]))  # Uniform weight = 1

    return found_paths


print("[4] Using Dijkstra’s algorithm from center-connected nodes...")
start_time = time.time()
end_node_to_shortest_path = {}  # Maps end node -> (path_length, path)
all_nodes_visited = set()

for center_node in sorted(center_connected_nodes):
    print(f"    -> Dijkstra from center node {center_node}...")
    paths = dijkstra_shortest_paths(adjacency, center_node, end_nodes)

    print(f"        -> Found {len(paths)} shortest paths.")
    for path in paths:
        end_node = path[-1]
        path_length = len(path)

        # Keep if end_node is new, or this path is shorter
        if (end_node not in end_node_to_shortest_path) or (path_length < end_node_to_shortest_path[end_node][0]):
            end_node_to_shortest_path[end_node] = (path_length, path)


# Extract only the final filtered logical branches
logical_branches = [info[1] for info in end_node_to_shortest_path.values()]
for path in logical_branches:
    all_nodes_visited.update(path)


print(f"[5] Dijkstra traversal complete. Found {len(logical_branches)} logical branches with unique end-node paths. Time: {time.time() - start_time:.2f}s")

# Summary
total_graph_nodes = visited_nodes
missing_nodes = total_graph_nodes - all_nodes_visited
print(f"\n[Summary] Total logical branches: {len(logical_branches)}")
print(f"          Total nodes in graph: {len(total_graph_nodes)}")
print(f"          Nodes covered in logical branches: {len(all_nodes_visited)}")
print(f"          Missing nodes (untraversed by logical branches): {len(missing_nodes)}")

# Count how many logical branches each center node generated
from collections import Counter
center_node_branch_counts = Counter(path[0] for path in logical_branches if path)

print("\n          Logical branches per center node:")
for center_node in sorted(center_connected_nodes):
    count = center_node_branch_counts.get(center_node, 0)
    print(f"            Center node {center_node}: {count} branch(es)")

# Preview the first few branches
print("\n          Preview of first few logical branches:")
for i, branch in enumerate(logical_branches[:5]):
    print(f"  Branch {i+1}: Length {len(branch)} nodes | Path: {branch}")

    
node_pairs_to_path_index = {}
for i in range(len(graph)):
    src = graph["node-id-src"][i]
    dst = graph["node-id-dst"][i]
    node_pairs_to_path_index[(src, dst)] = i
    node_pairs_to_path_index[(dst, src)] = i  # make it bidirectional


if len(missing_nodes) > 0:
    print(f"    -> Visualizing {len(missing_nodes)} missing node(s)...")

    overlay = []

    # For each missing node, find its neighbors and the corresponding path
    for node in missing_nodes:
        neighbors = adjacency.get(node, [])
        for neighbor in neighbors:
            path_idx = node_pairs_to_path_index.get((node, neighbor))
            if path_idx is None:
                continue
            coords = skeleton_obj.path_coordinates(path_idx)
            x, y = coords[:, 1], coords[:, 0]
            overlay.append(((x, y), 'red', f'Missing node {node}', 1.5, 'plot'))

    # Show the missing node segments as full skeleton branches
    show_image(img, "Missing Skeleton Nodes (as paths)", 'gray', overlay)


    print(f"Missing node IDs: {missing_nodes}")
    print(f"Missing end nodes: {[node for node in missing_nodes if node in end_nodes]}")
    print(f"Reachable end nodes: {[node for node in end_nodes if node in all_nodes_visited]}")
    print(f"Unreachable end nodes: {[node for node in end_nodes if node not in all_nodes_visited]}")


# Compute and display lengths of Dijkstra-based logical branches
print("\n[6] Computing branch lengths for Dijkstra-based logical branches...")

def compute_skeleton_path_length(path_node_sequence, node_pairs_to_path_index, skeleton_obj):
    # Compute true arc length of a logical branch based on pixelwise skeleton coordinates
    total_length_px = 0.0

    for i in range(len(path_node_sequence) - 1):
        n1, n2 = path_node_sequence[i], path_node_sequence[i + 1]
        
        # Get path index; node order may be reversed in mapping
        path_idx = node_pairs_to_path_index.get((n1, n2)) or node_pairs_to_path_index.get((n2, n1))
        if path_idx is None:
            continue  # skip if no path found (should not happen in filtered graph)

        # Get pixelwise path
        coords = skeleton_obj.path_coordinates(path_idx)
        for j in range(len(coords) - 1):
            total_length_px += np.linalg.norm(coords[j+1] - coords[j]) 

    return total_length_px


# Index skeleton node IDs to their coordinates
node_coords_lookup = {i: coord for i, coord in enumerate(skeleton_obj.coordinates)}

logical_branch_lengths = []

for i, path in enumerate(logical_branches):
    length_px = compute_skeleton_path_length(path, node_pairs_to_path_index, skeleton_obj)
    length_um = length_px * 0.611
    logical_branch_lengths.append((length_px, length_um))

    if i < 5:  # Print only first few for brevity
        print(f"  Branch {i + 1}: {length_px:.2f} px | {length_um:.2f} µm")


# Find longest logical branch from each center-connected node
print("\n[7] Finding longest logical branch from each center-connected node...")

# Map center_node → list of (path, length_um)
center_branch_map = {node: [] for node in center_connected_nodes}

# Populate map using existing logical branches and their lengths
for path, (length_px, length_um) in zip(logical_branches, logical_branch_lengths):
    if not path:
        continue
    center_node = path[0]
    if center_node in center_branch_map:
        center_branch_map[center_node].append((path, length_um))

# Find the longest path per center node
longest_paths = []
for center_node in sorted(center_connected_nodes):
    branches = center_branch_map.get(center_node, [])
    if not branches:
        print(f"  No branches found for center node {center_node}.")
        continue

    longest_path, max_length_um = max(branches, key=lambda x: x[1])
    print(f"  Longest from center node {center_node}: {max_length_um:.2f} µm | {len(longest_path)} nodes")
    longest_paths.append(longest_path)



# Visualize longest branch per center-connected node 
overlays_longest = []

for i, path in enumerate(longest_paths):
    for j in range(len(path) - 1):
        n1, n2 = path[j], path[j + 1]
        path_idx = node_pairs_to_path_index.get((n1, n2))
        if path_idx is None:
            continue
        coords = skeleton_obj.path_coordinates(path_idx)
        x, y = coords[:, 1], coords[:, 0]
        overlays_longest.append(((x, y), 'lime', f'Longest {i+1}', 2.0, 'plot'))

show_image(img, "Longest Branches from Center Nodes", 'gray', overlays_longest)


# Visualize each longest branch separately
from collections import defaultdict

# Group segments by branch label
branch_overlays = defaultdict(list)
for overlay in overlays_longest:
    label = overlay[2]
    branch_overlays[label].append(overlay)

# Plot each branch separately
for label, segments in branch_overlays.items():
    show_image(img, f"{label} (Individual View)", 'gray', segments)


# Output data into separate file
from openpyxl import Workbook
from openpyxl.styles import Font

# Create a reverse lookup for the longest path per center node
longest_path_set = {tuple(path) for path in longest_paths}  # Convert paths to tuples for hashability

# Create a new workbook and worksheet
wb = Workbook()
ws = wb.active
ws.title = "Logical Branches"

# Headers for data being exported (can add as many additional parameters as you wish)
headers = ["Branch #", "Center Node", "Nodes in Branch", "Length (µm)", "Dist. to Center (µm)", "Total Branch Length (µm)"]
ws.append(headers)

# Total branch length value
ws.cell(row = 2, column = 6, value = round(total_length_um_nodes, 2))

# Write branch data
for i, (path, (length_px, length_um)) in enumerate(zip(logical_branches, logical_branch_lengths)):
    center_node = path[0] if path else "N/A"
    num_nodes = len(path)
    is_longest = tuple(path) in longest_path_set

    # Get start and end node coordinates (row, col format)
    start_node = path[0]
    end_node = path[-1]
    y_start, x_start = skeleton_obj.coordinates[start_node]
    y_end, x_end = skeleton_obj.coordinates[end_node]

    # Compute Euclidean distance (in microns)
    dist_px = np.hypot(x_end - x_start, y_end - y_start)
    dist_um = dist_px * 0.611

    row = [i + 1, center_node, num_nodes, round(length_um, 2), round(dist_um, 2)]
    ws.append(row)

    if is_longest:
        for cell in ws[ws.max_row]:
            cell.font = Font(bold = True)


import re

# Clean the stem by removing text in parentheses: " ( ... )"
clean_stem = re.sub(r'\s*\(.*?\)', '', image_path.stem).strip()

# Save Excel file with cleaned name
excel_filename = Path(f"logical_branches - {clean_stem}.xlsx")
wb.save(excel_filename)
print(f"\n[Excel Export] Saved branch data to '{excel_filename}'.")




