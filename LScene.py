import numpy as np
import open3d as o3d
from LEM import EMSolver
from LUtils import get_colors, saveClusterAsPly

class Scene:
    def __init__(self, config):
        self.config = config

    def action(self):
        if self.config['format'] == 'ply':
            pcd = o3d.io.read_point_cloud(self.config['path'])
            self.xyz = np.asarray(pcd.points)
        elif self.config['format'] == 'txt':
            self.xyz = np.loadtxt(self.config['path'])
        else:
            print('error input format')
            return
        centroid = np.mean(self.xyz, axis=0)
        self.xyz -= centroid
        max_range = np.max(np.sqrt(np.sum(self.xyz**2, axis=1)))
        self.xyz /= max_range

        sol = EMSolver(self.config, self.xyz)
        self.planes, self.cluster_id = sol.iter(self.config['iteration'])
        self.saveSceneAsVG(self.config['out_path'])
        saveClusterAsPly(self.xyz, self.cluster_id, 
                         "out/output.ply")
        self.drawRes()

    def drawRes(self):
        candicate_colors = get_colors(np.max(self.cluster_id) + 1)
        colors = candicate_colors[self.cluster_id]
        pt_set = o3d.geometry.PointCloud()
        pt_set.points = o3d.utility.Vector3dVector(self.xyz[:, :3])
        pt_set.colors = o3d.utility.Vector3dVector(colors)
        vis = o3d.visualization.Visualizer()
        vis.create_window(visible=True)
        vis.add_geometry(pt_set)
        vis.run()
        vis.destroy_window()

    def saveSceneAsVG(self, filePath):
        normals_path = self.config.get('normals_path', None)
        with open(filePath, "w") as fo:
            fo.write("num_points: %d\n" % len(self.xyz))
            for i in range(self.xyz.shape[0]):
                fo.write("%f %f %f\n" %
                         (self.xyz[i][0], self.xyz[i][1], self.xyz[i][2]))
            candicate_colors = get_colors(np.max(self.cluster_id) + 1)

            fo.write("num_colors: %d\n" % len(self.xyz))
            for _ in range(len(self.xyz)):
                fo.write("128 128 128\n")

            with open(normals_path, "r") as normal_file:
                normals = normal_file.readlines()
            fo.write("num_normals: %d\n" % len(self.xyz))
            for normal in normals:
                fo.write(normal)

            fo.write("num_groups: %d\n" % len(self.planes))
            for i in range(len(self.planes)):
                fo.write("group_type: 0\n")
                fo.write("num_group_parameters: 4\n")
                fo.write("group_parameters: %f %f %f %f\n" %
                         (self.planes[i][0], self.planes[i][1],
                          self.planes[i][2], self.planes[i][3]))
                fo.write("group_label: unknown\n")
                fo.write("group_color: %f %f %f\n" %
                         (candicate_colors[i % len(candicate_colors)][0],
                          candicate_colors[i % len(candicate_colors)][1],
                          candicate_colors[i % len(candicate_colors)][2]))

                members_id = np.where(self.cluster_id == i)
                members_id = members_id[0]
                fo.write(f"group_num_points: {len(members_id)}\n")
                for j in range(len(members_id) - 1):
                    fo.write(f"{members_id[j]} ")
                fo.write(f"{members_id[-1]}\n")
                fo.write("num_children: 0\n")
