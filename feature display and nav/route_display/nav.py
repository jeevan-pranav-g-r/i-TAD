# --- PASTE THIS ENTIRE BLOCK INTO YOUR nav.py FILE ---

import cv2
import numpy as np
import networkx as nx
from scipy.spatial import KDTree
from skimage.morphology import skeletonize # Make sure you have scikit-image installed: pip install scikit-image

def preprocess(img, size):
    """
    Loads an image, resizes it, cleans it up, and finds the skeleton.
    """
    img = cv2.imread(img, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)

    kernel = np.ones((100, 100), np.uint8)
    closed = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel)
    dilated = cv2.dilate(closed, kernel, iterations=1)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(dilated)
    min_area = 500  
    for i, stat in enumerate(stats):
        if stat[cv2.CC_STAT_AREA] < min_area:
            labels[labels == i] = 0

    connected = (labels > 0).astype(np.uint8) * 255
    
    binary = (connected > 0)
    skeleton = skeletonize(binary) * 255
    return skeleton

def read_image(image1, image2, image3, size):
    """
    Reads the three road type images, processes them, 
    and combines them into a single weighted mask.
    """
    district = preprocess(image1, size).astype(np.uint8)
    highway = preprocess(image2, size).astype(np.uint8)
    local = preprocess(image3, size).astype(np.uint8)

    _, district_mask = cv2.threshold(district, 127, 1, cv2.THRESH_BINARY)
    _, highway_mask = cv2.threshold(highway, 127, 1, cv2.THRESH_BINARY)
    _, local_mask = cv2.threshold(local, 127, 1, cv2.THRESH_BINARY)

    local_weighted = local_mask * 3       # Local roads cost the most (weight 3)
    district_weighted = district_mask * 2 # District roads cost 2
    highway_weighted = highway_mask * 1   # Highways cost the least (weight 1)

    combined_mask = np.maximum(district_weighted, highway_weighted)
    combined_mask = np.maximum(combined_mask, local_weighted)

    return combined_mask

def create_graph(combined_mask):
    """
    Converts the weighted pixel mask into a NetworkX graph.
    """
    print("Creating graph from road network mask...")
    G = nx.Graph()
    rows, cols = combined_mask.shape

    # 8-directional connectivity
    directions = [(-1, -1), (-1, 0), (-1, 1),
                  (0, -1),          (0, 1),
                  (1, -1),  (1, 0),  (1, 1)]

    for y in range(rows):
        for x in range(cols):
            if combined_mask[y, x] > 0: # If it's a road pixel
                for dy, dx in directions:
                    ny, nx_ = y + dy, x + dx
                    if 0 <= ny < rows and 0 <= nx_ < cols:
                        if combined_mask[ny, nx_] > 0: # If the neighbor is also a road
                            # Weight is the average cost of the two pixels
                            weight = (combined_mask[y, x] + combined_mask[ny, nx_]) / 2
                            # Add distance (diagonal vs. straight)
                            if dy != 0 and dx != 0:
                                weight *= 1.414 # ~sqrt(2) for diagonal
                            
                            G.add_edge((y, x), (ny, nx_), weight=weight)
    print("Graph creation complete.")
    return G

def find_nearest_node(G, points):
    """
    Finds the closest node in the graph for each point in the points list.
    """
    road_nodes = list(G.nodes())
    tree = KDTree(road_nodes)
    
    # [::-1] reverses (lat, lon) to (y, x) for pixel coordinates
    return [road_nodes[tree.query(i[::-1])[-1]] for i in points]
'''
def configure_toll(G, tolls, accept_toll):
    """
    Configures the graph G to either accept or avoid tolls by setting
    edge weights to infinity if accept_toll is False.
    """
    if accept_toll:
        print(f"Tolls are allowed. Graph weights remain default.")
        return G
    
    print(f"Tolls are NOT allowed. Setting weights to infinity for {len(tolls)} toll nodes.")
    
    # We must set the WEIGHT of all EDGES connected to the toll node
    # to infinity. This makes any path *through* the toll node
    # impossibly "expensive" for the A* algorithm.
    
    G_copy = G.copy()
    
    for toll_node in tolls:
        if toll_node not in G_copy.nodes:
            print(f"Warning: Toll node {toll_node} not found in graph.")
            continue
            
        # G.neighbors(toll_node) gets all nodes connected to the toll
        for neighbor in list(G_copy.neighbors(toll_node)): # Use list() for safe iteration
            if G_copy.has_edge(toll_node, neighbor):
                G_copy.edges[toll_node, neighbor]['weight'] = float('inf')
            
            # This check is redundant in an undirected graph but safe
            if G_copy.has_edge(neighbor, toll_node):
                G_copy.edges[neighbor, toll_node]['weight'] = float('inf')
                
    print("Finished setting toll edge weights to infinity.")
    return G_copy
'''
# PASTE THIS FUNCTION INTO nav.py, REPLACING THE OLD configure_toll

def configure_toll(G, tolls_center_nodes, accept_toll, block_radius=15): # <-- CHANGED FROM 5 to 15
    """
    Configures the graph G to either accept or avoid tolls.
    
    If accept_toll is False, it finds all nodes within a 'block_radius'
    of each node in 'tolls_center_nodes' and sets their edge weights
    to infinity.
    """
    if accept_toll:
        print(f"Tolls are allowed. Graph weights remain default.")
        return G
    
    print(f"Tolls are NOT allowed. Blocking a {block_radius}x{block_radius} pixel area around {len(tolls_center_nodes)} toll center(s).")
    
    G_copy = G.copy()
    
    nodes_to_block = set()
    for (y, x) in tolls_center_nodes: # Unpack the center node (y, x)
        if (y,x) not in G_copy.nodes:
            print(f"Warning: Toll center node {(y,x)} not in graph.")
            continue
        
        # Create a square block centered on the toll node
        # We find all nodes in the graph that fall within this square
        for dy in range(-block_radius, block_radius + 1):
            for dx in range(-block_radius, block_radius + 1):
                neighbor_node = (y + dy, x + dx)
                
                # Check if this pixel is *also* a node in our graph
                if neighbor_node in G_copy.nodes:
                    nodes_to_block.add(neighbor_node)

    print(f"Identified {len(nodes_to_block)} total nodes to block (expanded from {len(tolls_center_nodes)} center(s)).")

    # Now, set all edges for *all* blocked nodes to infinity
    for node_to_block in nodes_to_block:
        # Need list() to safely modify graph while iterating
        for neighbor in list(G_copy.neighbors(node_to_block)):
            if G_copy.has_edge(node_to_block, neighbor):
                G_copy.edges[node_to_block, neighbor]['weight'] = float('inf')
                
    print("Finished setting all toll-area edge weights to infinity.")
    return G_copy
def optimal_route(G, start, end, astar=False):
    """
    Finds the optimal route using either Dijkstra or A*.
    - if astar=False (default), uses Dijkstra (nx.shortest_path).
    - if astar=True, uses A* (nx.astar_path).
    """
    
    if astar:
        print("Calculating path using A*...")
        try:
            # A* algorithm
            # Heuristic is the Euclidean distance
            path = nx.astar_path(G, source=start, target=end, weight='weight',
                                 heuristic=lambda a, b: np.hypot(a[0]-b[0], a[1]-b[1]))
            return path
        except nx.NetworkXNoPath:
            print(f"A* Error: No path found between {start} and {end}.")
            return []
        except Exception as e:
            print(f"A* Error occurred: {e}")
            return []
    
    else:
        print("Calculating path using Dijkstra (nx.shortest_path)...")
        try:
            # Dijkstra's algorithm
            path = nx.shortest_path(G, source=start, target=end, weight='weight')
            return path
        except nx.NetworkXNoPath:
            print(f"Dijkstra Error: No path found between {start} and {end}.")
            return []
        except Exception as e:
            print(f"Dijkstra Error occurred: {e}")
            return []
