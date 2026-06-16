import cv2
import numpy as np
import networkx as nx
from scipy.spatial import KDTree

def preprocess(img, size):
    import cv2
    import numpy as np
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
    from skimage.morphology import skeletonize
    import numpy as np
    import cv2

    binary = (connected > 0)
    skeleton = skeletonize(binary) * 255
    #cv2.imwrite('nat_sk.png', (skeleton * 255).astype(np.uint8))
    return skeleton

def read_image(image1, image2, image3, size):
    district = preprocess(image1, size).astype(np.uint8)
    highway = preprocess(image2, size).astype(np.uint8)
    local = preprocess(image3, size).astype(np.uint8)

    _, district_mask = cv2.threshold(district, 127, 1, cv2.THRESH_BINARY)
    _, highway_mask = cv2.threshold(highway, 127, 1, cv2.THRESH_BINARY)
    _, local_mask = cv2.threshold(local, 127, 1, cv2.THRESH_BINARY)

    local_weighted = local_mask * 3
    district_weighted = district_mask * 2  # District roads cost more
    highway_weighted = highway_mask * 1    # Highways cost less

    combined_mask = np.maximum(district_weighted, highway_weighted)
    combined_mask = np.maximum(combined_mask, local_weighted)

    return combined_mask

def create_graph(combined_mask):
    G = nx.Graph()

    rows, cols = combined_mask.shape

    directions = [(-1, -1), (-1, 0), (-1, 1),
                (0, -1),          (0, 1),
                (1, -1),  (1, 0), (1, 1)]

    for y in range(rows):
        for x in range(cols):
            if combined_mask[y, x] > 0:
                for dy, dx in directions:
                    ny, nx_ = y + dy, x + dx
                    if 0 <= ny < rows and 0 <= nx_ < cols:
                        if combined_mask[ny, nx_] > 0:
                            # Add edge between current pixel and neighbor
                            weight = (combined_mask[y, x] + combined_mask[ny, nx_]) / 2
                            G.add_edge((y, x), (ny, nx_), weight=weight, toll = False)

    return G

def find_nearest_node(G, points):
    road_nodes = list(G.nodes())
    tree = KDTree(road_nodes)
    
    return [road_nodes[tree.query(i[::-1])[-1]] for i in points]
    """
    _, start_idx = tree.query(point)

    return road_nodes[start_idx]
    """

def configure_toll(G, tolls, accept_toll, remove = False, weight = 10000.0):
    if not accept_toll:
        for toll in tolls:
            neighs = [neigh for neigh in G[toll]]

            if remove:
                for neigh in neighs:
                    G.remove_edge(toll, neigh)
                    print("removed")
            else:    
                for neigh in neighs:
                    G.edges[toll, neigh]['toll'] = 'True'
                    G.edges[toll, neigh]['weight'] = weight
                    print("updated")

    else:
        for _, _, data in G.edges(data=True):
            if data['toll']:
                data['toll'] = False
                data['weight'] -= weight                   ##### bug
    return G

def optimal_route(G, start, end, astar = True):
    try:
        path1 = nx.shortest_path(G, source=start, target=end, weight='weight')

    except Exception as e:
        print(f"Error occurred: {e}")  # prints the error message

    if not astar:
        try:
            path2 = nx.astar_path(G, source=start, target=end, weight='weight',
                                heuristic=lambda a, b: np.hypot(a[0]-b[0], a[1]-b[1]))
        except Exception as e:
            print(f"Error occurred: {e}")  # prints the error message

        return path1, path2
    
    return path1


