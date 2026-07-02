import os
import math
import heapq
from collections import deque

import numpy as np
from torch.utils.data import DataLoader

try:
	from scipy import ndimage as ndi
except Exception:
	ndi = None


def _build_data_loader(dataset, batch_size, shuffle, num_workers, pin_memory, drop_last):
	return DataLoader(
		dataset=dataset,
		batch_size=batch_size,
		shuffle=shuffle,
		num_workers=num_workers,
		pin_memory=pin_memory,
		drop_last=drop_last,
	)


def _get_split_output_dir(root_dir, split):
	out_dir = os.path.join(root_dir, split)
	os.makedirs(out_dir, mode=0o777, exist_ok=True)
	return out_dir


def _label_connected_components(binary_mask):
	"""Return connected-component labels and component count (8-connectivity)."""
	mask = binary_mask.astype(np.uint8)

	if ndi is not None:
		structure = np.ones((3, 3), dtype=np.uint8)
		labels, count = ndi.label(mask, structure=structure)
		return labels.astype(np.int32), int(count)

	h, w = mask.shape
	labels = np.zeros((h, w), dtype=np.int32)
	visited = np.zeros((h, w), dtype=bool)
	count = 0
	neighbors = [
		(-1, -1), (-1, 0), (-1, 1),
		(0, -1),           (0, 1),
		(1, -1),  (1, 0),  (1, 1),
	]

	for y in range(h):
		for x in range(w):
			if mask[y, x] == 0 or visited[y, x]:
				continue

			count += 1
			q = deque([(y, x)])
			visited[y, x] = True
			labels[y, x] = count

			while q:
				cy, cx = q.popleft()
				for dy, dx in neighbors:
					ny, nx = cy + dy, cx + dx
					if ny < 0 or ny >= h or nx < 0 or nx >= w:
						continue
					if visited[ny, nx] or mask[ny, nx] == 0:
						continue
					visited[ny, nx] = True
					labels[ny, nx] = count
					q.append((ny, nx))

	return labels, count


def _skeletonize_binary(mask):
	"""Morphological skeletonization for a binary mask."""
	bin_mask = mask.astype(bool)
	if not np.any(bin_mask):
		return np.zeros_like(bin_mask, dtype=bool)

	if ndi is None:
		# Fallback when scipy is unavailable.
		return bin_mask

	structure = np.ones((3, 3), dtype=bool)
	skeleton = np.zeros_like(bin_mask, dtype=bool)
	eroded = bin_mask.copy()

	while np.any(eroded):
		opened = ndi.binary_dilation(
			ndi.binary_erosion(eroded, structure=structure),
			structure=structure
		)
		skeleton |= (eroded & (~opened))
		eroded = ndi.binary_erosion(eroded, structure=structure)

	return skeleton


def _compute_betti_numbers(binary_mask):
	"""Return Betti-0 and Betti-1 for a 2D binary mask."""
	fg = binary_mask.astype(bool)
	fg_labels, beta0 = _label_connected_components(fg)

	bg = ~fg
	bg_labels, bg_count = _label_connected_components(bg)
	holes = 0

	if bg_count > 0:
		h, w = fg.shape
		border_ids = set()
		border_ids.update(np.unique(bg_labels[0, :]).tolist())
		border_ids.update(np.unique(bg_labels[h - 1, :]).tolist())
		border_ids.update(np.unique(bg_labels[:, 0]).tolist())
		border_ids.update(np.unique(bg_labels[:, w - 1]).tolist())
		border_ids.discard(0)

		for comp_id in range(1, bg_count + 1):
			if comp_id not in border_ids:
				holes += 1

	return int(beta0), int(holes)


def _build_skeleton_graph(binary_mask):
	"""Build an 8-neighbor weighted graph from a binary skeleton mask."""
	skel = _skeletonize_binary(binary_mask)
	ys, xs = np.where(skel)
	if ys.size == 0:
		return {
			'nodes': np.zeros((0, 2), dtype=np.int32),
			'adj': [],
			'degree': np.zeros((0,), dtype=np.int32),
		}

	nodes = np.stack([ys, xs], axis=1).astype(np.int32)
	index_of = {(int(y), int(x)): i for i, (y, x) in enumerate(nodes)}
	n = nodes.shape[0]
	adj = [[] for _ in range(n)]

	neighbors = [
		(-1, -1), (-1, 0), (-1, 1),
		(0, -1),           (0, 1),
		(1, -1),  (1, 0),  (1, 1),
	]
	for i, (y, x) in enumerate(nodes):
		for dy, dx in neighbors:
			ny, nx = int(y + dy), int(x + dx)
			j = index_of.get((ny, nx), -1)
			if j == -1 or j <= i:
				continue
			w = math.sqrt(2.0) if (dy != 0 and dx != 0) else 1.0
			adj[i].append((j, w))
			adj[j].append((i, w))

	degree = np.array([len(v) for v in adj], dtype=np.int32)
	return {
		'nodes': nodes,
		'adj': adj,
		'degree': degree,
	}


def _select_control_points(graph_dict, max_points=96):
	"""Select graph control points: branch/end nodes + downsampled regular nodes."""
	n = graph_dict['nodes'].shape[0]
	if n == 0:
		return np.zeros((0,), dtype=np.int32)

	degree = graph_dict['degree']
	critical = np.where(degree != 2)[0]
	if critical.size == 0:
		critical = np.arange(n, dtype=np.int32)

	if critical.size >= max_points:
		idx = np.linspace(0, critical.size - 1, num=max_points, dtype=np.int32)
		return critical[idx]

	remain = max_points - critical.size
	all_idx = np.arange(n, dtype=np.int32)
	mask = np.ones(n, dtype=bool)
	mask[critical] = False
	others = all_idx[mask]
	if remain > 0 and others.size > 0:
		step = max(1, others.size // remain)
		sampled = others[::step][:remain]
		return np.concatenate([critical, sampled]).astype(np.int32)
	return critical.astype(np.int32)


def _nearest_node_indices(src_points, dst_points, snap_radius=10.0):
	"""Map each source point to nearest destination node index within snap radius."""
	if src_points.shape[0] == 0 or dst_points.shape[0] == 0:
		return -np.ones((src_points.shape[0],), dtype=np.int32)

	mapped = -np.ones((src_points.shape[0],), dtype=np.int32)
	for i, p in enumerate(src_points):
		d2 = np.sum((dst_points.astype(np.float32) - p.astype(np.float32)) ** 2, axis=1)
		j = int(np.argmin(d2))
		if math.sqrt(float(d2[j])) <= snap_radius:
			mapped[i] = j
	return mapped


def _dijkstra_from_source(adj, source):
	n = len(adj)
	dist = np.full((n,), np.inf, dtype=np.float64)
	dist[source] = 0.0
	pq = [(0.0, int(source))]
	while pq:
		d, u = heapq.heappop(pq)
		if d > dist[u]:
			continue
		for v, w in adj[u]:
			nd = d + w
			if nd < dist[v]:
				dist[v] = nd
				heapq.heappush(pq, (nd, int(v)))
	return dist


def _compute_apls_direction(ref_graph, cmp_graph, snap_radius=10.0, min_path=2.0):
	"""One-direction APLS score: reference graph paths compared in comparison graph."""
	ref_nodes = ref_graph['nodes']
	cmp_nodes = cmp_graph['nodes']
	if ref_nodes.shape[0] == 0 and cmp_nodes.shape[0] == 0:
		return 1.0
	if ref_nodes.shape[0] == 0:
		return 1.0

	ref_ctrl = _select_control_points(ref_graph)
	if ref_ctrl.size < 2:
		return 1.0

	ref_ctrl_pts = ref_nodes[ref_ctrl]
	cmp_map = _nearest_node_indices(ref_ctrl_pts, cmp_nodes, snap_radius=snap_radius)

	pair_count = 0
	diff_sum = 0.0

	cached_ref_dist = {}
	cached_cmp_dist = {}
	ref_adj = ref_graph['adj']
	cmp_adj = cmp_graph['adj']

	for i in range(ref_ctrl.size):
		src_ref = int(ref_ctrl[i])
		if src_ref not in cached_ref_dist:
			cached_ref_dist[src_ref] = _dijkstra_from_source(ref_adj, src_ref)
		d_ref = cached_ref_dist[src_ref]

		src_cmp = int(cmp_map[i])
		if src_cmp >= 0 and src_cmp not in cached_cmp_dist:
			cached_cmp_dist[src_cmp] = _dijkstra_from_source(cmp_adj, src_cmp)
		d_cmp_src = cached_cmp_dist.get(src_cmp, None)

		for j in range(i + 1, ref_ctrl.size):
			tgt_ref = int(ref_ctrl[j])
			l_ref = float(d_ref[tgt_ref])
			if not np.isfinite(l_ref) or l_ref < min_path:
				continue

			pair_count += 1
			tgt_cmp = int(cmp_map[j])
			if src_cmp < 0 or tgt_cmp < 0 or d_cmp_src is None:
				diff_sum += 1.0
				continue

			l_cmp = float(d_cmp_src[tgt_cmp])
			if not np.isfinite(l_cmp):
				diff_sum += 1.0
				continue

			diff = abs(l_ref - l_cmp) / (l_ref + 1e-10)
			diff_sum += min(1.0, diff)

	if pair_count == 0:
		return 1.0
	return float(np.clip(1.0 - (diff_sum / pair_count), 0.0, 1.0))


def _compute_apls(pred_bin, gt_bin, snap_radius=10.0, min_path=2.0):
	"""Bidirectional APLS score in [0, 1], larger is better."""
	gt_graph = _build_skeleton_graph(gt_bin)
	pred_graph = _build_skeleton_graph(pred_bin)

	s1 = _compute_apls_direction(gt_graph, pred_graph, snap_radius=snap_radius, min_path=min_path)
	s2 = _compute_apls_direction(pred_graph, gt_graph, snap_radius=snap_radius, min_path=min_path)
	return float(np.clip(0.5 * (s1 + s2), 0.0, 1.0))


def _compute_connectivity_metrics_strict(pred_mask, gt_mask, ignore_index=255):
	"""
	Strict and reproducible component-level connectivity metrics for binary road masks.
	Returns: conn_acc, conn_iou, fracture, topo_score
	Ranges: all in [0, 1]
	"""
	eps = 1e-10
	pred = pred_mask.astype(np.int64)
	gt = gt_mask.astype(np.int64)
	valid = (gt != ignore_index)

	if np.sum(valid) == 0:
		return 1.0, 1.0, 0.0, 1.0

	pred_bin = ((pred > 0) & valid)
	gt_bin = ((gt > 0) & valid)

	gt_labels, gt_count = _label_connected_components(gt_bin)
	pred_labels, pred_count = _label_connected_components(pred_bin)

	if gt_count == 0 and pred_count == 0:
		return 1.0, 1.0, 0.0, 1.0

	overlap = (gt_labels > 0) & (pred_labels > 0)
	matched_gt = np.unique(gt_labels[overlap]) if np.any(overlap) else np.array([], dtype=np.int32)
	matched_pred = np.unique(pred_labels[overlap]) if np.any(overlap) else np.array([], dtype=np.int32)
	matched_gt = matched_gt[matched_gt > 0]
	matched_pred = matched_pred[matched_pred > 0]

	gt_matched_count = int(len(matched_gt))
	pred_matched_count = int(len(matched_pred))

	# Deterministic one-to-one pairing from overlap cardinality.
	matched_pairs = 0
	if np.any(overlap):
		overlap_pairs = np.stack((gt_labels[overlap], pred_labels[overlap]), axis=1)
		unique_pairs, pair_counts = np.unique(overlap_pairs, axis=0, return_counts=True)
		order = np.argsort(pair_counts)[::-1]
		used_gt = set()
		used_pred = set()
		for idx in order:
			gt_id = int(unique_pairs[idx, 0])
			pred_id = int(unique_pairs[idx, 1])
			if gt_id in used_gt or pred_id in used_pred:
				continue
			used_gt.add(gt_id)
			used_pred.add(pred_id)
			matched_pairs += 1

	conn_recall = gt_matched_count / (gt_count + eps) if gt_count > 0 else (1.0 if pred_count == 0 else 0.0)
	conn_precision = pred_matched_count / (pred_count + eps) if pred_count > 0 else (1.0 if gt_count == 0 else 0.0)

	conn_acc = float(np.clip(conn_recall, 0.0, 1.0))
	conn_iou = matched_pairs / (gt_count + pred_count - matched_pairs + eps)
	conn_iou = float(np.clip(conn_iou, 0.0, 1.0))

	extra_components = max(pred_count - gt_count, 0)
	if gt_count > 0:
		fracture = extra_components / (gt_count + extra_components + eps)
	else:
		fracture = float(pred_count > 0)
	fracture = float(np.clip(fracture, 0.0, 1.0))

	topo_score = (2.0 * conn_precision * conn_recall) / (conn_precision + conn_recall + eps)
	topo_score = float(np.clip(topo_score, 0.0, 1.0))

	return conn_acc, conn_iou, fracture, topo_score


def _compute_road_topology_metrics(pred_mask, gt_mask, ignore_index=255):
	"""
	Compute literature-used topology/connectivity metrics for binary road segmentation.
	Returns: cldice, betti_error, apls
	Ranges: cldice in [0, 1], betti_error in [0, +inf), apls in [0, 1]
	"""
	eps = 1e-10

	pred = pred_mask.astype(np.int64)
	gt = gt_mask.astype(np.int64)
	valid = (gt != ignore_index)

	if np.sum(valid) == 0:
		return 1.0, 0.0, 1.0

	pred_bin = ((pred > 0) & valid)
	gt_bin = ((gt > 0) & valid)

	# ---------- clDice ----------
	skel_pred = _skeletonize_binary(pred_bin)
	skel_gt = _skeletonize_binary(gt_bin)

	if np.sum(skel_pred) == 0 and np.sum(skel_gt) == 0:
		cldice = 1.0 if (np.sum(pred_bin) == 0 and np.sum(gt_bin) == 0) else 0.0
	else:
		tprec = np.sum(skel_pred & gt_bin) / (np.sum(skel_pred) + eps) if np.sum(skel_pred) > 0 else 0.0
		tsens = np.sum(skel_gt & pred_bin) / (np.sum(skel_gt) + eps) if np.sum(skel_gt) > 0 else 0.0
		cldice = (2.0 * tprec * tsens) / (tprec + tsens + eps)
	cldice = float(np.clip(cldice, 0.0, 1.0))

	# ---------- Betti Error ----------
	beta0_pred, beta1_pred = _compute_betti_numbers(pred_bin)
	beta0_gt, beta1_gt = _compute_betti_numbers(gt_bin)
	betti_error = float(abs(beta0_pred - beta0_gt) + abs(beta1_pred - beta1_gt))

	# ---------- APLS ----------
	apls = _compute_apls(pred_bin, gt_bin)

	return cldice, betti_error, apls


def _compute_road_iou(pred_mask, gt_mask, ignore_index=255):
	"""
	Road IoU (Jaccard Index) for binary road class.
	Definition: IoU = TP / (TP + FP + FN)
	Range: [0, 1]
	"""
	pred = pred_mask.astype(np.int64)
	gt = gt_mask.astype(np.int64)
	valid = (gt != ignore_index)

	if np.sum(valid) == 0:
		return 1.0

	pred_bin = ((pred > 0) & valid)
	gt_bin = ((gt > 0) & valid)

	inter = np.sum(pred_bin & gt_bin)
	union = np.sum(pred_bin | gt_bin)
	if union == 0:
		return 1.0
	return float(np.clip(inter / (union + 1e-10), 0.0, 1.0))


def _compute_road_ap(pred_score, gt_mask, ignore_index=255):
	"""
	Road AP (Average Precision) computed from the precision-recall curve.
	This follows the standard PR-AUC interpolation protocol.

	Args:
	  pred_score: road confidence map in [0,1], shape [H, W]
	  gt_mask: integer label map, road is label > 0

	Returns:
	  AP in [0, 1], or None when there is no positive GT pixel (undefined AP).
	"""
	gt = gt_mask.astype(np.int64)
	valid = (gt != ignore_index)
	if np.sum(valid) == 0:
		return 1.0

	y_true = ((gt > 0) & valid).astype(np.uint8).reshape(-1)
	y_score = np.clip(pred_score[valid].astype(np.float64).reshape(-1), 0.0, 1.0)

	n_pos = int(np.sum(y_true))
	if n_pos == 0:
		return None

	order = np.argsort(-y_score, kind='mergesort')
	y_true_sorted = y_true[order]

	tp = np.cumsum(y_true_sorted == 1).astype(np.float64)
	fp = np.cumsum(y_true_sorted == 0).astype(np.float64)

	precision = tp / (tp + fp + 1e-10)
	recall = tp / (n_pos + 1e-10)

	mrec = np.concatenate(([0.0], recall, [1.0]))
	mpre = np.concatenate(([1.0], precision, [0.0]))

	for i in range(mpre.size - 2, -1, -1):
		mpre[i] = max(mpre[i], mpre[i + 1])

	idx = np.where(mrec[1:] != mrec[:-1])[0]
	ap = np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])
	return float(np.clip(ap, 0.0, 1.0))
