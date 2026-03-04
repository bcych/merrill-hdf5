import h5py
import numpy as np

# import matplotlib.pyplot as plt
import pandas as pd
import pyvista as pv
import matplotlib.pyplot as plt


def tet_vol(vert_mat):
    fourones = np.array([np.full(4, [1.0])]).T
    vert_mat = np.append(vert_mat, fourones, axis=1)
    return np.abs(np.linalg.det(vert_mat) / 6)


def tet_integral(verts, elems, property, i):
    elem = elems[i]
    vert_mat = verts[elem]
    prop = property[elem]
    vol = tet_vol(vert_mat)
    net = vol * np.mean(prop, axis=0)
    return net


def vec_mesh_integral(verts, elems, property):
    vec_sum = np.zeros(3)
    for i in range(len(elems)):
        vec_sum += tet_integral(verts, elems, property, i)
    return vec_sum


def T_matrix(vert_mat):
    T = (vert_mat[:-1] - vert_mat[-1]).T
    return T


def xyz_to_barycentric(xyz, vert_mat):
    barycentric = np.empty(4)
    T = T_matrix(vert_mat)
    xyz_diff = xyz - vert_mat[-1]
    barycentric[:-1] = np.linalg.inv(T) @ xyz_diff
    barycentric[-1] = 1 - np.sum(barycentric[:-1])
    return barycentric


def get_magnetization_distance(mags, i, j):
    angular_dist = np.arccos(np.sum(mags[i] * mags[j]) / len(mags[i]))
    return np.degrees(angular_dist)


class MerrillModel:
    def __init__(self, filepath):
        file = h5py.File(filepath)
        self.verts = file["mesh"]["vertices"][:]
        self.elems = file["mesh"]["elements"][:]
        self.n_mags = len(file["magnetizations"].keys())
        self.mags = np.empty((self.n_mags, self.verts.shape[0], self.verts.shape[1]))
        for i in range(self.n_mags):
            self.mags[i] = file["magnetizations"][str(i)][:]

        self.cells = (
            np.append(np.full((len(self.elems), 1), 4), self.elems, axis=1)
            .astype(int)
            .flatten()
        )
        self.celltypes = np.full(len(self.elems), pv.CellType.TETRA)
        self.grid = pv.UnstructuredGrid(self.cells, self.celltypes, self.verts)
        if self.mags.shape[0] > 1:
            self.mtype = "barrier"
        else:
            self.mtype = "lem"

        # Calculate vorticity and relative helicity
        self.vorts = np.empty(self.mags.shape)
        self.rhels = np.empty((self.mags.shape[0], self.mags.shape[1]))
        for i in range(len(self.mags)):
            self.grid["vectors"] = self.mags[i]
            grad = self.grid.compute_derivative(scalars="vectors", vorticity=True)
            self.vorts[i] = grad["vorticity"]
            normed_vort = self.vorts[i] / np.linalg.norm(
                self.vorts[i], axis=1, keepdims=True
            )
            self.rhels[i] = np.sum(normed_vort * self.mags[i], axis=1)

        # Edges of mesh
        self.edges = self.grid.extract_feature_edges(
            boundary_edges=False,
            non_manifold_edges=False,
            feature_angle=30,
            manifold_edges=False,
        )

    def net_mag(self, index):
        return vec_mesh_integral(self.verts, self.elems, self.mags[index])

    def net_dot(self, index):
        tot_mag = self.net_mag(index)
        tot_mag /= np.linalg.norm(tot_mag)
        dot = np.abs(np.dot(self.mags[index], tot_mag))
        return dot

    def _callback(self, i):
        """
        Callback function - this is what actually does the plotting!
        """
        for key in self.pl.actors.keys():
            if "Slider" not in key and "Scalar" not in key:
                self.pl.remove_actor(self.pl.actors[key])

        index = int(i)
        dot = self.net_dot(index)
        self.grid["scalar"] = dot / dot
        self.grid["r_hel"] = self.rhels[index]
        self.grid["vectors"] = np.transpose(self.mags[index].T * dot)
        ctour = self.grid.contour(isosurfaces=[-0.95, 0.95], scalars="r_hel")
        geom = pv.Arrow(start=(-0.5, 0, 0))
        glyphs = self.grid.glyph(
            orient="vectors",
            scale="scalar",
            factor=0.01,
            geom=geom,
            tolerance=0.08,
            color_mode="vector",
        )
        sargs = {"title": "Net Alignment", "n_colors": 256}
        self.pl.add_mesh(
            glyphs,
            show_scalar_bar=True,
            lighting=False,
            cmap="plasma",
            clim=[0, 1],
            scalar_bar_args=sargs,
        )
        try:
            self.pl.add_mesh(ctour, color="grey", opacity=0.5)
        except:
            pass

        self.pl.add_mesh(
            self.grid,
            cmap="RdBu_r",
            opacity=0.3,
            color="white",
            smooth_shading=True,
            show_edges=False,
            edge_color="black",
        )
        self.pl.add_mesh(self.edges, color="k", line_width=2)
        return None

    def plot(self):
        self.pl = pv.Plotter()
        if self.mtype == "lem":
            self._callback(0)
        elif self.mtype == "barrier":
            self.pl.add_slider_widget(
                self._callback,
                [0, self.n_mags - 1],
                value=0,
                title="Image",
                pointa=[0.1, 0.1],
                pointb=[0.1, 0.9],
                fmt="%2.0f",
                style="modern",
            )
        else:
            raise TypeError("Unknown model type")

        self.pl.camera_position = (0, 0.5, 0)
        self.pl.show()
        return None

    def distance_matrix(self):
        dist_matrix = np.empty((self.n_mags, self.n_mags))
        for i in range(self.n_mags):
            for j in range(self.n_mags):
                dist_matrix[i, j] = get_magnetization_distance(self.mags, i, j)
        dist_matrix[np.isnan(dist_matrix)] = 0
        return dist_matrix

    def plot_distances(self):
        dist_matrix = self.distance_matrix()
        fig, ax = plt.subplots()
        dist_plot = ax.imshow(dist_matrix)
        ax.set_xlabel("Image A")
        ax.set_ylabel("Image B")
        fig.colorbar(dist_plot, label="Angular Distance (°)")
        plt.show()
