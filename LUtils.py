import numpy as np
import colorsys
from sklearn.neighbors import KDTree
from sklearn import metrics
import open3d as o3d


def readPly(path):
    pointset = []
    with open(path, "r", encoding="utf-8") as freader:
        header = True
        vertices_count = 0
        while header:
            line = freader.readline()
            str = line.strip().split(' ')
            if str[0] == 'element':
                if str[1] == 'vertex':
                    vertices_count = int(str[2])
            elif str[0] == 'end_header':
                header = False

        for i in range(vertices_count):
            line = freader.readline()
            numbers = line.strip().split(' ')
            pt = []
            pt.append(float(numbers[0]))
            pt.append(float(numbers[1]))
            pt.append(float(numbers[2]))
            pointset.append(pt)
    return np.array(pointset)


def get_colors(num_colors):
    colors = []
    for i in np.arange(0., 360., 360. / num_colors):
        hue = i / 360.
        lightness = (50 + np.random.rand() * 10) / 100.
        saturation = (90 + np.random.rand() * 10) / 100.
        colors.append(colorsys.hls_to_rgb(hue, lightness, saturation))
    return np.array(colors)


def saveClusterAsPly(vertices, cluster_id, filePath):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(vertices)

    max_cluster = np.max(cluster_id) + 1
    candicate_colors = get_colors(max_cluster)
    colors = np.array([candicate_colors[c] for c in cluster_id])
    pcd.colors = o3d.utility.Vector3dVector(colors)
    o3d.io.write_point_cloud(filePath, pcd)


def farthest_sampling(xyz, npoints):
    """
    :param xyz: input points [N, 3]
    :param npoints: number of samples
    :return: indices of sampled
    """

    samples = np.zeros(npoints, dtype=int)
    distance = np.ones(xyz.shape[0]) * 1e10

    centroid = np.sum(xyz, 0) / xyz.shape[0]
    dist = np.sum((xyz - centroid)**2, -1)
    farthest = np.argmax(dist)

    for i in range(npoints):
        samples[i] = farthest
        last = xyz[farthest]
        dist = np.sum((xyz - last)**2, -1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = np.argmax(distance)

    variance = np.max(distance)
    variance = np.sqrt(variance)

    return samples, variance


def estimateLocalPlane(xyz, seeds, nn):
    if nn < 3:
        print('error nn >= 3 not satisfied!')
        exit(0)
    tree = KDTree(xyz)
    dist, idx = tree.query(X=xyz[seeds], k=nn)

    neighs = xyz[idx]
    meanX = np.mean(neighs, axis=1)
    matA = np.expand_dims(meanX, axis=1)
    matA = np.repeat(matA, nn, axis=1)
    matA = (neighs - matA) / (nn - 1)
    matA = matA.transpose(0, 2, 1) @ matA
    w, v = np.linalg.eig(matA)
    normals = np.real(v[np.arange(len(seeds)), :, np.argmin(w, axis=-1)])

    return meanX, normals


def _estimatePlaneNormal(points, seed=None):
    if seed is not None:
        np.random.seed(seed)
    normals = []
    while len(normals) < 10:
        indices = np.random.choice(points.shape[0], size=3, replace=False)
        p1, p2, p3 = points[indices]

        v1 = p2 - p1
        v2 = p3 - p1
        normal = np.cross(v1, v2)

        if np.linalg.norm(normal) > 1e-6:
            normal = normal / np.linalg.norm(normal)
            normals.append(normal)

    normals = np.array(normals)
    median_normal = np.median(normals, axis=0)
    median_normal = median_normal / np.linalg.norm(median_normal)
    return median_normal

def drawNormal(xyz1, xyz2, normal):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz1)
    pcd.normals = o3d.utility.Vector3dVector(normal)
    pcd2 = o3d.geometry.PointCloud()
    pcd2.points = o3d.utility.Vector3dVector(xyz2)
    o3d.visualization.draw_geometries([pcd, pcd2], point_show_normal=True)
