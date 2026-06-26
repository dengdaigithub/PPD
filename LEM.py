import numpy as np
import cupy as cp
import math
import time
from LUtils import farthest_sampling, estimateLocalPlane, drawNormal

class EMSolver:

    def __init__(self, config, xyz):
        if config.get('with_normal', False):
            self.xyz = xyz[:, :3]
        else:
            self.xyz = xyz
        self.vtx_count = xyz.shape[0]
        self.coeff = 1 / math.sqrt(2 * math.pi)
        self.threshold = config['threshold']

        if config['init'] == 'cubic':
            self.cubic_init(config['volume'], config['beta'], xyz)
        elif config['init'] == 'farthest':
            self.farthest_init(config['samples'], config['beta'])
        elif config['init'] == 'ablation':
            self.ablation_init(config['samples'], config['beta'],
                               xyz[:, 3:6])
        elif config['init'] == 'predefine':
            self.predefine_init(config['samples'], config['beta'])

    def v2m(self, vert):
        vert = np.expand_dims(vert, axis=-1)
        vert = vert @ vert.transpose((0, 1, 3, 2))
        return vert

    def v2p_distance(self):
        dis = cp.einsum('ijk,jk->ij', self.xyz[:, cp.newaxis, :] - self.f_v,
                        self.f_n)**2
        return dis

    def expect(self, dis):
        epsilon = 1e-10
        self.sigma = cp.where(self.sigma <= 1e-10, epsilon, self.sigma)
        response = 2 * cp.square(self.sigma)
        response = cp.exp(-cp.einsum('ij,j->ij', dis, 1 / response))
        response = self.coeff * cp.einsum('ij,j->ij', response, 1 / self.sigma)
        response = cp.einsum('ij,j->ij', response, self.p_f)

        s_l = cp.sum(response, axis=1)
        response /= s_l[:, cp.newaxis]
        return response

    def maximize(self, response, dis):
        s_r = cp.sum(response, axis=0)
        self.sigma = cp.sqrt(cp.einsum('ij,ij->j', response, dis) / s_r)
        del dis
        vert = self.xyz[:, np.newaxis, :] - self.f_v
        vert = vert[..., np.newaxis]
        m_n = cp.sum(cp.einsum('nmij,nmkl,nm->nmik', vert, vert, response),
                     axis=0)
        w, v = cp.linalg.eigh(m_n)
        self.f_n = cp.real(v[cp.arange(v.shape[0]), :, cp.argmin(w, axis=-1)])
        new_v = self.xyz.T[:, :, cp.newaxis] * response
        new_v = cp.sum(new_v, axis=1) / s_r
        self.f_v = new_v.T
        new_p_f = s_r / self.vtx_count
        resdu = cp.linalg.norm(new_p_f - self.p_f, ord=2)
        self.p_f = new_p_f
        return resdu

    def iter(self, times):
        self.xyz = cp.asarray(self.xyz)
        start = time.perf_counter()
        for i in range(times):
            dis = self.v2p_distance()
            response = self.expect(dis)
            residual = self.maximize(response, dis)
            if residual < self.threshold:
                print("Iteration terminated!")
                break
        end = time.perf_counter()

        print("Actual number of iterations:", i + 1)
        print('iteration used time: ' + str(end - start) + 's')
        dis = self.v2p_distance()
        response = self.expect(cp.square(dis))
        cluster_id = cp.argmax(response, axis=1)
        label = cp.unique(cluster_id)
        label = cp.asnumpy(label)
        print(f'{len(label)} planes detected!')
        rev_dict_arr = cp.zeros(int(cp.max(cluster_id)) + 1, dtype=int)
        rev_dict_arr[label] = cp.arange(len(label))
        cluster_id = cp.take(rev_dict_arr, cluster_id)

        d = -cp.sum(self.f_v * self.f_n, axis=1)
        planes = cp.column_stack((self.f_n, d))

        planes = planes.get()
        cluster_id = cp.asnumpy(cluster_id)
        return planes[label, :], cluster_id

    def cubic_init(self, volume, beta, xyz):
        limit_max = np.max(xyz, axis=0)
        limit_min = np.min(xyz, axis=0)
        self.n_f = volume * 3
        self.p_f = np.ones(self.n_f) / self.n_f
        self.sigma = np.ones(
            self.n_f) * np.min(limit_max - limit_min) / (volume * beta)
        self.f_v = np.empty([3, volume])
        tmp = np.zeros([3, self.n_f])
        for j in range(3):
            self.f_v[j] = np.linspace(limit_min[j], limit_max[j], volume)
            tmp[j][(j * volume):(j + 1) * volume] = 1
        self.f_v = np.tile(self.f_v, 3).T
        self.f_n = tmp.T
        self.coeff = 1 / math.sqrt(2 * math.pi)

    def farthest_init(self, samples, beta):
        self.n_f = samples  # number of samples, N
        self.p_f = cp.full(samples, 1 / samples)
        seeds, variance = farthest_sampling(self.xyz, samples)
        self.sigma = cp.asarray(variance * cp.ones(self.n_f) * beta)
        self.f_v, self.f_n = estimateLocalPlane(self.xyz, seeds, 3)
        self.f_v = cp.asarray(self.f_v)
        self.f_n = cp.asarray(self.f_n)

    def ablation_init(self, samples, beta, normal):
        self.n_f = samples
        self.p_f = np.ones(samples) / samples
        seeds, variance = farthest_sampling(self.xyz, samples)
        self.sigma = variance * np.ones(self.n_f) * beta
        self.f_v = self.xyz[seeds]
        self.f_n = normal[seeds]

        self.coeff = 1 / math.sqrt(2 * math.pi)

    def predefine_init(self, samples, beta):
        print(f'type: {type(samples)} samples: {samples}\n')
        self.n_f = len(samples)
        self.p_f = np.ones(len(samples)) / len(samples)
        self.sigma = np.ones(self.n_f) * beta
        self.f_v, self.f_n = estimateLocalPlane(self.xyz, samples, 5)
        np.savetxt('data/fsamples.xyz', self.f_v, fmt='%.8f')
        drawNormal(self.f_v, self.xyz, self.f_n)
        self.coeff = 1 / math.sqrt(2 * math.pi)
