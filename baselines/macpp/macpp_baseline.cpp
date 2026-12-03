// ���� VS �� fopen ����ȫ����
#define _CRT_SECURE_NO_WARNINGS

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif

#include <iostream>
#include <fstream>
#include <iomanip>
#include <vector>
#include <random>
#include <cmath>
#include <algorithm>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <chrono>
#include <mutex>
#include <intrin.h> // ��ʱ
#include <cstdlib>
#include <Eigen/Dense>
#include <omp.h> // OpenMP

// PCL Headers
#include <pcl/io/pcd_io.h>
#include <pcl/io/ply_io.h>
#include <pcl/point_types.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/features/normal_3d_omp.h>
#include <pcl/features/fpfh_omp.h>
#include <pcl/search/kdtree.h>
#include <direct.h> // _mkdir (MAC++ baseline work dirs)
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/registration/icp.h>
#include <pcl/registration/icp_nl.h>
#include <pcl/common/common.h>
#include <pcl/common/io.h>
#include <pcl/common/point_tests.h>

using PointT = pcl::PointXYZ;
using CloudT = pcl::PointCloud<PointT>;
using NormalT = pcl::Normal;
using CloudN = pcl::PointCloud<NormalT>;





// ================== �������� ==================
struct Params {
	// 1. �����ֱ���
	float voxel_ds_coarse = 1.0f;

	// 2. IVD ����
	float ivd_voxel = 1.0f;
	std::vector<float> radii = { 2.0f, 4.0f, 8.0f };

	// ���߰뾶
	float normal_radius_c = 3.0f;

	// 3. ����ѡ��: retain the Top-3000 points ranked by histogram rarity.
	int max_features = 3000;
	// Paper Sec. 3.3.1 extras: cross-scale persistence ("points that remain
	// salient across multiple adjacent radii are retained, while
	// scale-inconsistent points are suppressed") and a minimum spacing
	// constraint against over-dense local selections.
	bool  persistence = true;         // cross-scale stability filter on/off
	float persistence_ratio = 0.30f;  // salient = top 30% within one scale
	int   persistence_min_scales = 2; // salient in >= 2 of the 3 radii
	bool  min_spacing = true;         // grid-dedup minimum spacing constraint
	float min_spacing_mm = 1.5f;      // minimum allowed keypoint spacing
	// Hypothesis selection criterion for the ICP validation (FORMAL: window).
	// 2 = window (formal default): among candidates whose Coverage@3mm is within
	//     0.01 of the best candidate, pick the lowest RMSE. Chosen because the
	//     raw coverage-first rule let an unrefined ~1mm-off alignment win.
	// 0 = cov (previous behaviour, kept for reproducing archived experiments),
	// 1 = rmse (lowest RMSE regardless of coverage).
	int   hyp_select = 2;

	// 4. RANSAC ���� (���޸�)
	float score_radius = 10.0f;
	// [�޸ĵ� 2] ���͵� 40��,Ӱ�쾫�Ⱥ�ʱ��
	// [Fix] Iterations raised 400k -> 2M: with per-iteration seeding the correct
	// alignment basin must be sampled reliably (the old lucky stream hit it only
	// occasionally; coarse RANSAC is cheap enough to afford the larger budget).
	int   hypotheses = 2000000;
	int   knn_candidates = 1000;
	int   ransac_candidate_trials = 20;
	float candidate_rank_scale = 80.0f;
	// Distinct coarse hypotheses kept (ranked by five-level score for retention),
	// then re-ranked by coarse-cloud coverage; only the top icp_validate_top are
	// ICP-validated and the best final alignment wins.
	int   retained_hypotheses = 16;
	int   icp_validate_top = 6;
	float hypothesis_rotation_separation_deg = 10.0f;
	float hypothesis_translation_separation = 10.0f;
	float min_triangle_area = 50.0f;
	float sample_min_distance = 10.0f;

	// 5. ����һ������ֵ
	float dist_tol = 0.20f;
	float dot_tol = 0.25f;

	// 6. Refine (����׼)
	// ����� voxel_ds_refine ��Ϊ"����"�ܶȣ�֮���������ʲ���
	float voxel_ds_refine = 0.5f;
	float normal_radius_r = 1.5f;
	// ������С������Χ����߾���
	float icp_max_corr_r = 3.0f;
	int   icp_iter_r = 100;

	// 7. MAC++ baseline mode (R3-7 named robust registration baseline).
	// Replaces ONLY the coarse stage (IVD+RANSAC) with FPFH correspondences
	// handed to MAC++ (Zhang et al., 3DV 2025); ICP refine, fusion and
	// evaluation below are byte-for-byte the pipeline of main - guding.cpp.
	bool use_macpp = false;
	std::string macpp_exe;          // full path to MAC.exe
	std::string macpp_workdir;      // base work dir (ASCII path recommended)
	std::string macpp_ref;          // frozen paper matrix (reports only, NOT used in estimation)
	float fpfh_radius = 5.0f;       // FPFH search radius (paper Method B: 5mm)
	float macpp_inlier_tol = 0.5f;  // tolerance for the inlier-ratio report (mm)
	float macpp_scale = 1.0f;       // coordinate export scale; MAC++ internals are
	                                // calibrated on 3DMatch (metres), so pass 0.001
	                                // for millimetre data (est is converted back)
};

// ================== �������� ==================
static void save_matrix_txt(const std::string& path, const Eigen::Matrix4f& T) {
	std::ofstream ofs(path);
	if (ofs.is_open()) ofs << T << "\n";
}

static PointT transform_point(const Eigen::Matrix4f& T, const PointT& p) {
	Eigen::Vector4f v(p.x, p.y, p.z, 1.f);
	Eigen::Vector4f o = T * v;
	return PointT(o.x(), o.y(), o.z());
}

static CloudT::Ptr voxel_down(const CloudT::Ptr& in, float leaf) {
	pcl::VoxelGrid<PointT> vg;
	vg.setInputCloud(in);
	vg.setLeafSize(leaf, leaf, leaf);
	CloudT::Ptr out(new CloudT);
	vg.filter(*out);
	return out;
}

static float median_nearest_neighbor_distance(const CloudT::Ptr& cloud) {
	if (cloud->size() < 2) return 0.0f;
	pcl::KdTreeFLANN<PointT> tree;
	tree.setInputCloud(cloud);
	std::vector<float> distances;
	const size_t stride = std::max<size_t>(1, cloud->size() / 2048);
	std::vector<int> indices(2);
	std::vector<float> squared_distances(2);
	for (size_t i = 0; i < cloud->size(); i += stride) {
		if (tree.nearestKSearch(cloud->points[i], 2, indices, squared_distances) == 2 && squared_distances[1] > 0.0f)
			distances.push_back(std::sqrt(squared_distances[1]));
	}
	if (distances.empty()) return 0.0f;
	auto middle = distances.begin() + distances.size() / 2;
	std::nth_element(distances.begin(), middle, distances.end());
	return *middle;
}

static CloudT::Ptr add_gaussian_noise(const CloudT::Ptr& input, float sigma, unsigned int seed) {
	CloudT::Ptr noisy(new CloudT(*input));
	std::mt19937 rng(seed);
	std::normal_distribution<float> noise(0.0f, sigma);
	for (auto& point : noisy->points) {
		point.x += noise(rng);
		point.y += noise(rng);
		point.z += noise(rng);
	}
	return noisy;
}

static CloudN::Ptr estimate_normals(const CloudT::Ptr& cloud, float radius) {
	pcl::NormalEstimationOMP<PointT, NormalT> ne;
	ne.setNumberOfThreads(0); // 0 = Auto
	ne.setInputCloud(cloud);
	pcl::search::KdTree<PointT>::Ptr tree(new pcl::search::KdTree<PointT>);
	ne.setSearchMethod(tree);
	ne.setRadiusSearch(radius);
	CloudN::Ptr normals(new CloudN);
	ne.compute(*normals);
	return normals;
}

static CloudT::Ptr keep_finite_points(const CloudT::Ptr& in) {
	CloudT::Ptr out(new CloudT);
	out->reserve(in->size());
	for (const auto& p : in->points) {
		if (pcl::isFinite(p)) out->push_back(p);
	}
	return out;
}

// ================== IVD ���� ==================
struct VoxelKey { int x, y, z; };
struct VoxelHash {
	size_t operator()(const VoxelKey& k) const noexcept {
		size_t h = 1469598103934665603ull;
		auto mix = [&](int v) { h ^= (size_t)v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2); };
		mix(k.x); mix(k.y); mix(k.z);
		return h;
	}
};
static bool operator==(const VoxelKey& a, const VoxelKey& b) {
	return a.x == b.x && a.y == b.y && a.z == b.z;
}

static VoxelKey to_voxel(const Eigen::Vector3f& p, const Eigen::Vector3f& origin, float vs) {
	Eigen::Vector3f q = (p - origin) / vs;
	return{ (int)std::floor(q.x()), (int)std::floor(q.y()), (int)std::floor(q.z()) };
}

static void compute_ivd_multiscale(
	const CloudT::Ptr& cloud,
	float ivd_voxel,
	const std::vector<float>& radii,
	std::vector<std::vector<float>>& ivd_out
) {
	const int N = (int)cloud->size();
	if (N == 0) return;

	std::vector<Eigen::Vector3f> pts(N);
	Eigen::Vector3f mn(1e9, 1e9, 1e9), mx(-1e9, -1e9, -1e9);

	for (int i = 0; i<N; i++) {
		pts[i] = cloud->points[i].getVector3fMap();
		mn = mn.cwiseMin(pts[i]);
		mx = mx.cwiseMax(pts[i]);
	}
	Eigen::Vector3f origin = mn - Eigen::Vector3f(ivd_voxel, ivd_voxel, ivd_voxel);

	std::unordered_set<VoxelKey, VoxelHash> occ;
	std::vector<VoxelKey> vkey(N);
	for (int i = 0; i<N; i++) {
		vkey[i] = to_voxel(pts[i], origin, ivd_voxel);
		occ.insert(vkey[i]);
	}

	ivd_out.assign(radii.size(), std::vector<float>(N, 0.f));

	for (int k = 0; k<(int)radii.size(); k++) {
		float r = radii[k];
		int rv = std::max(1, (int)std::round(r / ivd_voxel));
		std::vector<VoxelKey> offsets;
		int r2 = rv*rv;
		for (int x = -rv; x <= rv; x++)
			for (int y = -rv; y <= rv; y++)
				for (int z = -rv; z <= rv; z++)
					if (x*x + y*y + z*z <= r2) offsets.push_back({ x,y,z });

		float max_vol = (float)offsets.size();

#pragma omp parallel for schedule(dynamic)
		for (int i = 0; i<N; i++) {
			int cnt = 0;
			VoxelKey c = vkey[i];
			for (const auto& dv : offsets) {
				VoxelKey q{ c.x + dv.x, c.y + dv.y, c.z + dv.z };
				if (occ.find(q) != occ.end()) cnt++;
			}
			ivd_out[k][i] = (float)cnt / max_vol;
		}
	}
}

// [�޸ĵ� 3] ���������������������� (��Ӧ���� 3.3.3)
static CloudT::Ptr curvature_guided_sampling(
	const CloudT::Ptr& cloud,
	const std::vector<std::vector<float>>& ivd_data,
	float high_ratio,
	float low_ratio
) {
	if (cloud->empty() || ivd_data.empty()) return cloud;

	int N = cloud->size();
	CloudT::Ptr out(new CloudT);
	out->reserve(N);

	// 1. ����ÿ�����ƽ�� IVD (��Ϊ���ʽ��ƣ�IVDԽС����Խ��)
	std::vector<float> curv(N);
	float min_c = 1e9, max_c = -1e9;
	int K = ivd_data.size();

	for (int i = 0; i<N; i++) {
		float sum = 0;
		for (int k = 0; k<K; k++) sum += ivd_data[k][i];
		curv[i] = sum / K;
		if (curv[i] < min_c) min_c = curv[i];
		if (curv[i] > max_c) max_c = curv[i];
	}

	// 2. ȷ����ֵ�����ָ�����(����)�͵�����(ƽ̹)����
	float threshold = min_c + (max_c - min_c) * 0.4f;

	// 3. �������
	std::mt19937 rng(42);
	std::uniform_real_distribution<float> dist(0.0f, 1.0f);

	for (int i = 0; i<N; i++) {
		// IVDֵС -> ռ���� -> ͹��/��Ե -> ������
		bool is_feature = (curv[i] < threshold);
		float keep_prob = is_feature ? high_ratio : low_ratio;

		if (dist(rng) <= keep_prob) {
			out->push_back(cloud->points[i]);
		}
	}
	return out;
}

// ================== ����ѡ�� ==================
static std::vector<int> select_feature_points_histogram(
	const CloudT::Ptr& cloud,
	const std::vector<std::vector<float>>& ivd,
	const Params& P
) {
	const int N = (int)cloud->size();
	if (N == 0) return{};
	const int K = (int)ivd.size();
	const int bins = 20;

	// Per-scale inverse-bin-frequency rarity and the equal-weight total score.
	std::vector<std::vector<float>> rarity_scale(K, std::vector<float>(N, 0.0f));
	std::vector<float> rarity_score(N, 0.0f);
	for (int k = 0; k<K; k++) {
		std::vector<int> hist(bins, 0);
		std::vector<int> bin_idx(N, 0);
		for (int i = 0; i<N; i++) {
			int b = (int)(ivd[k][i] * bins);
			if (b >= bins) b = bins - 1;
			if (b < 0) b = 0;
			hist[b]++;
			bin_idx[i] = b;
		}
		for (int i = 0; i<N; i++) {
			const int count = hist[bin_idx[i]];
			if (count > 0) {
				rarity_scale[k][i] = 1.0f / (float)count;
				rarity_score[i] += rarity_scale[k][i];
			}
		}
	}

	std::vector<char> keep(N, 1);
	int passed = N;

	// Cross-scale persistence: salient = top persistence_ratio of the
	// scale-specific rarity ranking; a point must be salient in at least
	// persistence_min_scales of the K radii, otherwise it is scale-inconsistent
	// and suppressed.
	if (P.persistence && K > 0) {
		std::vector<int> persistence(N, 0);
		const int salient_count = std::max(1, (int)(P.persistence_ratio * N));
		std::vector<std::pair<float, int>> ranked(N);
		for (int k = 0; k < K; ++k) {
			for (int i = 0; i < N; ++i) ranked[i] = { rarity_scale[k][i], i };
			std::sort(ranked.rbegin(), ranked.rend());
			for (int r = 0; r < salient_count && r < N; ++r) persistence[ranked[r].second]++;
		}
		passed = 0;
		for (int i = 0; i < N; ++i) {
			if (persistence[i] >= P.persistence_min_scales) ++passed;
			else keep[i] = 0;
		}
		if (passed < 50) {
			// Degenerate filter on very small or self-similar clouds: keep all
			// points rather than starve the matcher.
			std::cerr << "[Features] persistence filter too restrictive (" << passed
				<< " pts left); bypassing it.\n";
			std::fill(keep.begin(), keep.end(), 1);
			passed = N;
		}
	}

	// Rank the surviving points by total rarity (deterministic tie-break by index).
	std::vector<std::pair<float, int>> ranked;
	ranked.reserve(passed);
	for (int i = 0; i < N; ++i) if (keep[i]) ranked.push_back({ rarity_score[i], i });
	std::sort(ranked.rbegin(), ranked.rend());

	// Minimum spacing constraint: greedy grid deduplication over the rarity-
	// ranked survivors; a candidate is rejected when an already accepted point
	// lies within min_spacing_mm (checked against the 27 neighbouring cells).
	if (P.min_spacing && P.min_spacing_mm > 0.0f) {
		const float inv = 1.0f / P.min_spacing_mm;
		std::unordered_map<VoxelKey, int, VoxelHash> owner;
		owner.reserve(ranked.size() * 2);
		for (const auto& entry : ranked) {
			const Eigen::Vector3f p = cloud->points[entry.second].getVector3fMap();
			const VoxelKey c{ (int)std::floor(p.x() * inv), (int)std::floor(p.y() * inv), (int)std::floor(p.z() * inv) };
			bool too_close = false;
			for (int dx = -1; dx <= 1 && !too_close; ++dx)
				for (int dy = -1; dy <= 1 && !too_close; ++dy)
					for (int dz = -1; dz <= 1 && !too_close; ++dz) {
						const auto it = owner.find({ c.x + dx, c.y + dy, c.z + dz });
						if (it == owner.end()) continue;
						if ((cloud->points[it->second].getVector3fMap() - p).norm() < P.min_spacing_mm)
							too_close = true;
					}
			if (too_close) keep[entry.second] = 0;
			else owner.emplace(c, entry.second);
		}
	}

	// Paper setting: select the Top-3000 histogram-rarity keypoints.
	const int target_count = std::min(P.max_features, (int)ranked.size());
	std::vector<int> indices;
	indices.reserve(target_count);
	for (int r = 0; r < (int)ranked.size() && (int)indices.size() < target_count; ++r) {
		if (keep[ranked[r].second]) indices.push_back(ranked[r].second);
	}

	int after_spacing = 0;
	for (const auto& entry : ranked) if (keep[entry.second]) ++after_spacing;
	std::cout << "[Features] N=" << N << " persistence=" << (P.persistence ? "on" : "off")
		<< " -> " << passed << " ; spacing=" << (P.min_spacing ? "on" : "off")
		<< " -> " << after_spacing << " ; selected=" << indices.size() << "\n";
	return indices;
}

// ================== ���μ��� ==================
struct PairFeat {
	float dist;
	float n_dot_n;
	float n1_dot_v;
	float n2_dot_v;
};

static PairFeat compute_pair_feat(const PointT& p1, const PointT& p2, const NormalT& n1, const NormalT& n2) {
	Eigen::Vector3f v1 = p1.getVector3fMap();
	Eigen::Vector3f v2 = p2.getVector3fMap();
	Eigen::Vector3f nv1 = n1.getNormalVector3fMap();
	Eigen::Vector3f nv2 = n2.getNormalVector3fMap();

	Eigen::Vector3f diff = v2 - v1;
	float dist = diff.norm();

	Eigen::Vector3f dir = Eigen::Vector3f::Zero();
	if (dist > 1e-5f) dir = diff / dist;

	PairFeat f;
	f.dist = dist;
	f.n_dot_n = nv1.dot(nv2);
	f.n1_dot_v = nv1.dot(dir);
	f.n2_dot_v = nv2.dot(dir);
	return f;
}

static bool is_pair_consistent(const PairFeat& f_src, const PairFeat& f_tgt, const Params& P) {
	if (std::abs(f_src.dist - f_tgt.dist) > P.dist_tol * f_src.dist) return false;
	if (std::abs(f_src.n_dot_n - f_tgt.n_dot_n) > P.dot_tol) return false;
	if (std::abs(f_src.n1_dot_v - f_tgt.n1_dot_v) > P.dot_tol) return false;
	if (std::abs(f_src.n2_dot_v - f_tgt.n2_dot_v) > P.dot_tol) return false;
	return true;
}

static float score_registration(
	const CloudT::Ptr& scene_feat,
	pcl::KdTreeFLANN<PointT>& templ_tree,
	const Eigen::Matrix4f& T,
	float r
) {
	const float th[5] = { 0.10f, 0.25f, 0.50f, 0.75f, 1.00f };
	const int   w[5] = { 16, 8, 4, 2, 1 };

	int hit_count = 0;
	double quality_sum = 0.0;
	std::vector<int> idx(1);
	std::vector<float> sq_dist(1);
	int valid_points = 0;

	for (const auto& p_raw : scene_feat->points) {
		PointT p = transform_point(T, p_raw);
		if (templ_tree.nearestKSearch(p, 1, idx, sq_dist) > 0) {
			float d = std::sqrt(sq_dist[0]);
			if (d <= r) {
				hit_count++;
				int score = 0;
				for (int k = 0; k<5; k++) if (d <= th[k] * r) score += w[k];
				quality_sum += score;
			}
		}
		valid_points++;
	}

	if (valid_points == 0) return 0.0f;
	const float max_quality = 31.0f;
	return 0.5f * ((float)hit_count / valid_points) + 0.5f * ((float)(quality_sum / valid_points) / max_quality);
}

struct RegistrationHypothesis {
	float score = -1.0f;
	Eigen::Matrix4f transform = Eigen::Matrix4f::Identity();
};

static float rotation_difference_degrees(const Eigen::Matrix4f& a, const Eigen::Matrix4f& b) {
	const Eigen::Matrix3f relative = a.block<3, 3>(0, 0).transpose() * b.block<3, 3>(0, 0);
	const float cosine = std::max(-1.0f, std::min(1.0f, (relative.trace() - 1.0f) * 0.5f));
	return std::acos(cosine) * 57.2957795f;
}

static void insert_hypothesis(
	std::vector<RegistrationHypothesis>& hypotheses,
	const RegistrationHypothesis& candidate,
	const Params& P
) {
	for (auto& existing : hypotheses) {
		const float rotation_delta = rotation_difference_degrees(existing.transform, candidate.transform);
		const float translation_delta = (existing.transform.block<3, 1>(0, 3) - candidate.transform.block<3, 1>(0, 3)).norm();
		if (rotation_delta < P.hypothesis_rotation_separation_deg && translation_delta < P.hypothesis_translation_separation) {
			if (candidate.score > existing.score) existing = candidate;
			return;
		}
	}
	hypotheses.push_back(candidate);
	std::sort(hypotheses.begin(), hypotheses.end(), [](const RegistrationHypothesis& a, const RegistrationHypothesis& b) {
		return a.score > b.score;
	});
	if (static_cast<int>(hypotheses.size()) > P.retained_hypotheses) hypotheses.resize(P.retained_hypotheses);
}

struct RegistrationStats {
	float coverage = 0.0f;
	float rmse = std::numeric_limits<float>::infinity();
	int matched = 0;
};

static RegistrationStats evaluate_registration(
	const CloudT::Ptr& scene,
	pcl::KdTreeFLANN<PointT>& templ_tree,
	const Eigen::Matrix4f& T,
	float max_distance
) {
	RegistrationStats stats;
	if (scene->empty()) return stats;

	double squared_error_sum = 0.0;
	std::vector<int> idx(1);
	std::vector<float> sq_dist(1);
	for (const auto& p_raw : scene->points) {
		const PointT p = transform_point(T, p_raw);
		if (templ_tree.nearestKSearch(p, 1, idx, sq_dist) > 0 && sq_dist[0] <= max_distance * max_distance) {
			++stats.matched;
			squared_error_sum += sq_dist[0];
		}
	}

	stats.coverage = static_cast<float>(stats.matched) / static_cast<float>(scene->size());
	if (stats.matched > 0) stats.rmse = static_cast<float>(std::sqrt(squared_error_sum / stats.matched));
	return stats;
}

static bool is_better_registration(const RegistrationStats& candidate, const RegistrationStats& current) {
	const float coverage_epsilon = 1e-4f;
	if (candidate.coverage > current.coverage + coverage_epsilon) return true;
	if (candidate.coverage + coverage_epsilon < current.coverage) return false;
	return candidate.rmse < current.rmse;
}

static bool run_icp_stage(
	const CloudT::Ptr& source,
	const CloudT::Ptr& target,
	const Eigen::Matrix4f& initial_transform,
	float max_correspondence_distance,
	int iterations,
	Eigen::Matrix4f& transform_out
) {
	pcl::IterativeClosestPoint<PointT, PointT> icp;
	icp.setInputSource(source);
	icp.setInputTarget(target);
	icp.setMaxCorrespondenceDistance(max_correspondence_distance);
	icp.setMaximumIterations(iterations);
	pcl::PointCloud<PointT> aligned;
	icp.align(aligned, initial_transform);
	if (!icp.hasConverged()) return false;
	transform_out = icp.getFinalTransformation();
	return true;
}

static Eigen::Matrix4f pca_initial_alignment(
	const CloudT::Ptr& scene, const CloudT::Ptr& templ,
	float score_radius, float& best_score
) {
	auto principal_axes = [](const CloudT::Ptr& cloud, Eigen::Vector3f& center) {
		center.setZero();
		for (const auto& point : cloud->points) center += point.getVector3fMap();
		center /= static_cast<float>(cloud->size());
		Eigen::Matrix3f covariance = Eigen::Matrix3f::Zero();
		for (const auto& point : cloud->points) {
			Eigen::Vector3f delta = point.getVector3fMap() - center;
			covariance += delta * delta.transpose();
		}
		Eigen::SelfAdjointEigenSolver<Eigen::Matrix3f> solver(covariance);
		Eigen::Matrix3f axes = solver.eigenvectors();
		if (axes.determinant() < 0.0f) axes.col(0) *= -1.0f;
		return axes;
	};

	Eigen::Vector3f scene_center, templ_center;
	const Eigen::Matrix3f scene_axes = principal_axes(scene, scene_center);
	const Eigen::Matrix3f templ_axes = principal_axes(templ, templ_center);
	pcl::KdTreeFLANN<PointT> templ_tree;
	templ_tree.setInputCloud(templ);

	best_score = -1.0f;
	Eigen::Matrix4f best_transform = Eigen::Matrix4f::Identity();
	for (int sx : { -1, 1 }) for (int sy : { -1, 1 }) for (int sz : { -1, 1 }) {
		Eigen::Matrix3f signs = Eigen::Matrix3f::Identity();
		signs(0, 0) = static_cast<float>(sx);
		signs(1, 1) = static_cast<float>(sy);
		signs(2, 2) = static_cast<float>(sz);
		Eigen::Matrix3f rotation = templ_axes * signs * scene_axes.transpose();
		if (rotation.determinant() < 0.0f) continue;
		Eigen::Matrix4f transform = Eigen::Matrix4f::Identity();
		transform.block<3, 3>(0, 0) = rotation;
		transform.block<3, 1>(0, 3) = templ_center - rotation * scene_center;
		const float score = score_registration(scene, templ_tree, transform, score_radius);
		if (score > best_score) {
			best_score = score;
			best_transform = transform;
		}
	}
	return best_transform;
}

// ================== ���� RANSAC ==================
static std::vector<RegistrationHypothesis> coarse_match_parallel(
	const CloudT::Ptr& s_pts, const CloudN::Ptr& s_norm,
	const CloudT::Ptr& t_pts, const CloudN::Ptr& t_norm,
	const std::vector<std::vector<float>>& ivd_s,
	const std::vector<std::vector<float>>& ivd_t,
	const Params& P
) {
	int N_s = (int)s_pts->size();
	int N_t = (int)t_pts->size();

	std::cout << "[Coarse] Building candidates (OMP) ...\n";
	std::vector<std::vector<int>> candidates(N_s);

#pragma omp parallel for schedule(dynamic)
	for (int i = 0; i<N_s; i++) {
		std::vector<std::pair<float, int>> dists;
		dists.reserve(N_t);
		for (int j = 0; j<N_t; j++) {
			float d2 = 0.0f;
			for (size_t k = 0; k<ivd_s.size(); k++) {
				float diff = ivd_s[k][i] - ivd_t[k][j];
				d2 += diff*diff;
			}
			dists.push_back({ d2, j });
		}
		int K = std::min(P.knn_candidates, N_t);
		if (K < N_t) {
			std::nth_element(dists.begin(), dists.begin() + K, dists.end());
			std::sort(dists.begin(), dists.begin() + K);
		}
		else {
			std::sort(dists.begin(), dists.end());
		}
		for (int k = 0; k<K; k++) candidates[i].push_back(dists[k].second);
	}

	pcl::KdTreeFLANN<PointT> eval_tree;
	eval_tree.setInputCloud(t_pts);

	std::cout << "[Coarse] Running RANSAC (" << P.hypotheses << " iter) on " << omp_get_max_threads() << " threads...\n";

	// Per-thread hypothesis slots merged deterministically in thread order, so the
	// retained top-K set does not depend on thread scheduling or arrival order.
	const int n_threads = omp_get_max_threads();
	std::vector<std::vector<RegistrationHypothesis>> thread_hypotheses(n_threads);

#pragma omp parallel
	{
		const int tid = omp_get_thread_num();
		std::vector<RegistrationHypothesis>& local_hypotheses = thread_hypotheses[tid];
		std::uniform_int_distribution<int> rand_s(0, N_s - 1);
		std::uniform_real_distribution<float> rank_uniform(0.0f, 1.0f);

		Eigen::MatrixXf src_mat(3, 3);
		Eigen::MatrixXf tgt_mat(3, 3);
		auto sample_separated = [&](std::mt19937& rng, int avoid_a, int avoid_b, int& result) {
			for (int attempt = 0; attempt < 128; ++attempt) {
				int candidate = rand_s(rng);
				if (candidate == avoid_a || candidate == avoid_b) continue;
				if ((s_pts->points[candidate].getVector3fMap() - s_pts->points[avoid_a].getVector3fMap()).norm() < P.sample_min_distance) continue;
				if (avoid_b >= 0 && (s_pts->points[candidate].getVector3fMap() - s_pts->points[avoid_b].getVector3fMap()).norm() < P.sample_min_distance) continue;
				result = candidate;
				return true;
			}
			return false;
		};
		auto sample_ranked_candidate = [&](std::mt19937& rng, const std::vector<int>& ranked_candidates) {
			// The K nearest IVD candidates are retained; sample them with an
			// exponentially decaying probability so descriptor-near matches dominate.
			const float u = std::max(rank_uniform(rng), 1e-7f);
			int rank = static_cast<int>(-P.candidate_rank_scale * std::log(u));
			rank = std::min(rank, static_cast<int>(ranked_candidates.size()) - 1);
			return ranked_candidates[rank];
		};

#pragma omp for schedule(static)
		for (int iter = 0; iter<P.hypotheses; iter++) {
			// Per-iteration seeding: every RANSAC draw is fixed by the iteration
			// index, independent of thread scheduling, so results are reproducible
			// across runs, binaries and machines.
			std::mt19937 rng(12345u + (unsigned int)iter * 2654435761u);
			int i = rand_s(rng);
			int j = -1;
			int k = -1;
			if (!sample_separated(rng, i, -1, j)) continue;
			if (!sample_separated(rng, i, j, k)) continue;
			const Eigen::Vector3f source_cross =
				(s_pts->points[j].getVector3fMap() - s_pts->points[i].getVector3fMap()).cross(
					s_pts->points[k].getVector3fMap() - s_pts->points[i].getVector3fMap());
			if (0.5f * source_cross.norm() < P.min_triangle_area) continue;

			PairFeat fs_ij = compute_pair_feat(s_pts->points[i], s_pts->points[j], s_norm->points[i], s_norm->points[j]);
			PairFeat fs_jk = compute_pair_feat(s_pts->points[j], s_pts->points[k], s_norm->points[j], s_norm->points[k]);

			const auto& c_i = candidates[i];
			const auto& c_j = candidates[j];
			const auto& c_k = candidates[k];
			if (c_i.empty() || c_j.empty() || c_k.empty()) continue;

			for (int attempt = 0; attempt < P.ransac_candidate_trials; attempt++) {
				int ti = sample_ranked_candidate(rng, c_i);
				int tj = sample_ranked_candidate(rng, c_j);
				int tk = sample_ranked_candidate(rng, c_k);
				if (ti == tj || ti == tk || tj == tk) continue;
				const Eigen::Vector3f target_cross =
					(t_pts->points[tj].getVector3fMap() - t_pts->points[ti].getVector3fMap()).cross(
						t_pts->points[tk].getVector3fMap() - t_pts->points[ti].getVector3fMap());
				if (0.5f * target_cross.norm() < P.min_triangle_area) continue;

				PairFeat ft_ij = compute_pair_feat(t_pts->points[ti], t_pts->points[tj], t_norm->points[ti], t_norm->points[tj]);
				if (!is_pair_consistent(fs_ij, ft_ij, P)) continue;
				PairFeat ft_jk = compute_pair_feat(t_pts->points[tj], t_pts->points[tk], t_norm->points[tj], t_norm->points[tk]);
				if (!is_pair_consistent(fs_jk, ft_jk, P)) continue;

				src_mat.col(0) = s_pts->points[i].getVector3fMap();
				src_mat.col(1) = s_pts->points[j].getVector3fMap();
				src_mat.col(2) = s_pts->points[k].getVector3fMap();
				tgt_mat.col(0) = t_pts->points[ti].getVector3fMap();
				tgt_mat.col(1) = t_pts->points[tj].getVector3fMap();
				tgt_mat.col(2) = t_pts->points[tk].getVector3fMap();

				Eigen::Vector3f c_src = src_mat.rowwise().mean();
				Eigen::Vector3f c_tgt = tgt_mat.rowwise().mean();
				Eigen::Matrix3f H = (src_mat.colwise() - c_src) * (tgt_mat.colwise() - c_tgt).transpose();
				Eigen::JacobiSVD<Eigen::Matrix3f> svd(H, Eigen::ComputeFullU | Eigen::ComputeFullV);
				Eigen::Matrix3f R = svd.matrixV() * svd.matrixU().transpose();
				if (R.determinant() < 0) {
					Eigen::Matrix3f V = svd.matrixV();
					V.col(2) *= -1;
					R = V * svd.matrixU().transpose();
				}
				Eigen::Vector3f t = c_tgt - R * c_src;

				Eigen::Matrix4f T_cand = Eigen::Matrix4f::Identity();
				T_cand.block<3, 3>(0, 0) = R;
				T_cand.block<3, 1>(0, 3) = t;

				float score = score_registration(s_pts, eval_tree, T_cand, P.score_radius);
				insert_hypothesis(local_hypotheses, { score, T_cand }, P);
			}
		}
	}

	// Deterministic merge of the per-thread top-K lists in thread order.
	std::vector<RegistrationHypothesis> global_hypotheses;
	for (const auto& local_hypotheses : thread_hypotheses) {
		for (const auto& hypothesis : local_hypotheses) {
			insert_hypothesis(global_hypotheses, hypothesis, P);
		}
	}

	if (!global_hypotheses.empty()) std::cout << "[Coarse] Best Score = " << global_hypotheses.front().score << "\n";
	std::cout << "[Coarse] Retained hypotheses = " << global_hypotheses.size() << "\n";
	return global_hypotheses;
}

// ================== Template cache and matching ==================
struct FeatureSet {
	CloudT::Ptr points{ new CloudT };
	CloudN::Ptr normals{ new CloudN };
	std::vector<std::vector<float>> ivd;
};

static FeatureSet build_feature_set(const CloudT::Ptr& cloud, const CloudN::Ptr& normals,
	const std::vector<std::vector<float>>& ivd, const Params& P) {
	FeatureSet features;
	features.ivd.resize(P.radii.size());
	const auto indices = select_feature_points_histogram(cloud, ivd, P);
	for (int i : indices) {
		features.points->push_back(cloud->points[i]);
		features.normals->push_back(normals->points[i]);
		for (size_t k = 0; k < P.radii.size(); ++k) features.ivd[k].push_back(ivd[k][i]);
	}
	return features;
}

struct TemplateCache {
	CloudT::Ptr coarse{ new CloudT };
	FeatureSet features;
	CloudT::Ptr refine{ new CloudT };
	pcl::KdTreeFLANN<PointT> refine_eval_tree;
};

static bool build_template_cache(const std::string& template_path, const Params& P, TemplateCache& cache) {
	CloudT::Ptr raw(new CloudT);
	if (pcl::io::loadPCDFile(template_path, *raw) < 0 || raw->size() < 3) return false;
	// Data hygiene: non-finite points would poison VoxelGrid indexing and the
	// rarity-histogram sorts downstream.
	raw = keep_finite_points(raw);

	cache.coarse = voxel_down(raw, P.voxel_ds_coarse);
	if (!P.use_macpp) {
		auto normals = estimate_normals(cache.coarse, P.normal_radius_c);
		std::vector<std::vector<float>> ivd;
		compute_ivd_multiscale(cache.coarse, P.ivd_voxel, P.radii, ivd);
		cache.features = build_feature_set(cache.coarse, normals, ivd, P);
	}

	auto refine_base = voxel_down(raw, P.voxel_ds_refine);
	std::vector<std::vector<float>> refine_ivd;
	const std::vector<float> refine_radii = { P.voxel_ds_refine * 2.0f, P.voxel_ds_refine * 4.0f };
	compute_ivd_multiscale(refine_base, P.voxel_ds_refine, refine_radii, refine_ivd);
	cache.refine = curvature_guided_sampling(refine_base, refine_ivd, 0.85f, 0.35f);
	cache.refine_eval_tree.setInputCloud(cache.refine);
	return true;
}

static std::string path_stem(const std::string& path) {
	const size_t slash = path.find_last_of("\\/");
	const size_t begin = (slash == std::string::npos) ? 0 : slash + 1;
	const size_t dot = path.find_last_of('.');
	return path.substr(begin, (dot == std::string::npos || dot < begin) ? std::string::npos : dot - begin);
}

// ================== MAC++ baseline coarse stage ==================
// FPFH (radius P.fpfh_radius) on both coarse clouds, mutual-NN matching in
// descriptor space, export in MAC++ input format (corr.txt / corr_ind.txt /
// label.txt / GTmat.txt / src.pcd / tgt.pcd), run MAC.exe, read est.txt.
// The frozen reference matrix (--macpp-ref) is used ONLY for the inlier-ratio
// report label; the estimated transform comes solely from MAC++ (est.txt).
static bool load_matrix4_macpp(const std::string& path, Eigen::Matrix4f& T) {
	std::ifstream ifs(path);
	if (!ifs.is_open()) return false;
	for (int r = 0; r < 4; ++r)
		for (int c = 0; c < 4; ++c)
			if (!(ifs >> T(r, c))) return false;
	return true;
}

static bool fpfh_descriptor_valid(const pcl::FPFHSignature33& h) {
	for (int k = 0; k < 33; ++k)
		if (!std::isfinite(h.histogram[k])) return false;
	return true;
}

static bool run_macpp_coarse(const CloudT::Ptr& scene_c, const CloudN::Ptr& scene_n,
	const TemplateCache& cache, const std::string& scene_path, const Params& P,
	Eigen::Matrix4f& T_out, double& macpp_seconds) {
	using FpfhCloud = pcl::PointCloud<pcl::FPFHSignature33>;

	if (P.macpp_exe.empty() || P.macpp_workdir.empty()) {
		std::cerr << "[MAC++] --macpp-exe and --macpp-workdir are required in macpp mode.\n";
		return false;
	}

	// 1. FPFH on both coarse clouds
	auto templ_n = estimate_normals(cache.coarse, P.normal_radius_c);
	FpfhCloud::Ptr desc_s(new FpfhCloud), desc_t(new FpfhCloud);
	pcl::FPFHEstimationOMP<PointT, NormalT, pcl::FPFHSignature33> fpfh;
	fpfh.setRadiusSearch(P.fpfh_radius);
	auto search_tree = pcl::search::KdTree<PointT>::Ptr(new pcl::search::KdTree<PointT>);
	fpfh.setSearchMethod(search_tree);
	fpfh.setNumberOfThreads(omp_get_max_threads());
	fpfh.setInputCloud(scene_c);
	fpfh.setInputNormals(scene_n);
	fpfh.compute(*desc_s);
	fpfh.setInputCloud(cache.coarse);
	fpfh.setInputNormals(templ_n);
	fpfh.compute(*desc_t);
	if (desc_s->size() != scene_c->size() || desc_t->size() != cache.coarse->size()) {
		std::cerr << "[MAC++] FPFH size mismatch after compute.\n";
		return false;
	}

	// 2. putative matching: plain nearest neighbour in descriptor space for
	// every valid scene descriptor (MAC++ expects dense putative matches and
	// filters outliers itself; NNDR is degenerate for FPFH on smooth surfaces
	// because many template histograms are near-identical).
	pcl::KdTreeFLANN<pcl::FPFHSignature33> tree_t;
	tree_t.setInputCloud(desc_t);
	std::vector<int> idx(1);
	std::vector<float> sq(1);
	std::vector<int> corr_s, corr_t;
	corr_s.reserve(scene_c->size());
	corr_t.reserve(scene_c->size());
	for (size_t i = 0; i < scene_c->size(); ++i) {
		if (!fpfh_descriptor_valid(desc_s->points[i])) continue;
		if (tree_t.nearestKSearch(desc_s->points[i], 1, idx, sq) != 1) continue;
		if (!fpfh_descriptor_valid(desc_t->points[idx[0]])) continue;
		corr_s.push_back((int)i);
		corr_t.push_back(idx[0]);
	}
	std::cout << "[MAC++] FPFH putative correspondences: " << corr_s.size()
		<< " (scene " << scene_c->size() << ", template " << cache.coarse->size() << ")\n";
	if (corr_s.size() < 10) {
		std::cerr << "[MAC++] too few correspondences (" << corr_s.size() << "); aborting macpp coarse.\n";
		return false;
	}

	// 3. per-scene work dir and MAC++ input files
	Eigen::Matrix4f T_ref = Eigen::Matrix4f::Identity();
	const bool have_ref = !P.macpp_ref.empty() && load_matrix4_macpp(P.macpp_ref, T_ref);
	if (!P.macpp_ref.empty() && !have_ref) {
		std::cerr << "[MAC++] warning: cannot read --macpp-ref, using identity for the report labels.\n";
	}
	const std::string stem = path_stem(scene_path);
	const std::string dir = P.macpp_workdir + "\\" + stem;
	_mkdir(P.macpp_workdir.c_str());
	_mkdir(dir.c_str());
	const std::string src_ply = dir + "\\src.ply";
	const std::string tgt_ply = dir + "\\tgt.ply";
	const std::string src_pcd = dir + "\\src.pcd";
	const std::string tgt_pcd = dir + "\\tgt.pcd";
	const std::string corr_path = dir + "\\corr.txt";
	const std::string corr_ind = dir + "\\corr_ind.txt";
	const std::string label_path = dir + "\\label.txt";
	const std::string gtmat_path = dir + "\\GTmat.txt";
	const std::string out_dir = dir + "\\out";
	const std::string stdout_path = out_dir + "\\mac_stdout.txt";
	const std::string bat_path = dir + "\\run_mac.bat";

	{
		std::ofstream fc(corr_path), fi(corr_ind), fl(label_path);
		if (!fc.is_open() || !fi.is_open() || !fl.is_open()) {
			std::cerr << "[MAC++] cannot write MAC++ input files under " << dir << "\n";
			return false;
		}
		fc << std::setprecision(8);
		int inliers = 0;
		for (size_t k = 0; k < corr_s.size(); ++k) {
			const PointT& ps = scene_c->points[corr_s[k]];
			const PointT& pt = cache.coarse->points[corr_t[k]];
			// coordinates exported in the MAC++ frame (scaled), labels in mm
			fc << ps.x * P.macpp_scale << " " << ps.y * P.macpp_scale << " " << ps.z * P.macpp_scale << " "
				<< pt.x * P.macpp_scale << " " << pt.y * P.macpp_scale << " " << pt.z * P.macpp_scale << "\n";
			fi << corr_s[k] << " " << corr_t[k] << "\n";
			const PointT ps_ref = transform_point(T_ref, ps);
			const float dx = ps_ref.x - pt.x, dy = ps_ref.y - pt.y, dz = ps_ref.z - pt.z;
			const bool inlier = (dx * dx + dy * dy + dz * dz) < P.macpp_inlier_tol * P.macpp_inlier_tol;
			fl << (inlier ? 1 : 0) << "\n";
			if (inlier) ++inliers;
		}
		std::cout << "[MAC++] inlier ratio@" << P.macpp_inlier_tol << "mm (vs frozen paper matrix, "
			<< (have_ref ? P.macpp_ref : "identity") << "): "
			<< (corr_s.empty() ? 0.0f : 100.0f * inliers / (float)corr_s.size()) << "%\n";
	}
	{
		std::ofstream fg(gtmat_path);
		if (!fg.is_open()) {
			std::cerr << "[MAC++] cannot write " << gtmat_path << "\n";
			return false;
		}
		fg << std::setprecision(8);
		for (int r = 0; r < 4; ++r) {
			for (int c = 0; c < 4; ++c) {
				float v = T_ref(r, c);
				if (r < 3 && c == 3) v *= P.macpp_scale;  // translate column only
				fg << v << (c == 3 ? "\n" : " ");
			}
		}
	}
	{
		CloudT::Ptr src_scaled(new CloudT), tgt_scaled(new CloudT);
		pcl::copyPointCloud(*scene_c, *src_scaled);
		pcl::copyPointCloud(*cache.coarse, *tgt_scaled);
		for (auto& p : src_scaled->points) { p.x *= P.macpp_scale; p.y *= P.macpp_scale; p.z *= P.macpp_scale; }
		for (auto& p : tgt_scaled->points) { p.x *= P.macpp_scale; p.y *= P.macpp_scale; p.z *= P.macpp_scale; }
		// MAC++'s "3dmatch" branch loads src/tgt with loadPLYFile (resolution)
		// and expects same-basename .pcd files as the keypoint clouds.
		if (pcl::io::savePLYFileBinary(src_ply, *src_scaled) != 0 ||
			pcl::io::savePLYFileBinary(tgt_ply, *tgt_scaled) != 0 ||
			pcl::io::savePCDFileBinary(src_pcd, *src_scaled) != 0 ||
			pcl::io::savePCDFileBinary(tgt_pcd, *tgt_scaled) != 0) {
			std::cerr << "[MAC++] cannot write src/tgt ply/pcd files.\n";
			return false;
		}
	}
	_mkdir(out_dir.c_str());

	// 4. run MAC.exe via a batch file (estimation; GT/label only feed its
	// RE/TE report). dataset_name must be "3dmatch" so MAC++ takes the branch
	// that reads our putative matches (see its registration.cpp).
	{
		std::ofstream fb(bat_path);
		if (!fb.is_open()) {
			std::cerr << "[MAC++] cannot write " << bat_path << "\n";
			return false;
		}
		fb << "@echo off\r\n"
			<< "\"" << P.macpp_exe << "\" 3dmatch \"" << src_ply << "\" \"" << tgt_ply
			<< "\" \"" << corr_path << "\" \"" << label_path << "\" \"" << gtmat_path
			<< "\" NULL \"" << out_dir << "\" fpfh > \"" << stdout_path << "\" 2>&1\r\n";
	}
	std::ostringstream cmd;
	cmd << "cmd /c \"" << bat_path << "\"";
	const auto t0 = std::chrono::high_resolution_clock::now();
	const int rc = system(cmd.str().c_str());
	macpp_seconds = std::chrono::duration<double>(
		std::chrono::high_resolution_clock::now() - t0).count();
	std::cout << "[Timing] macpp_estimation = " << macpp_seconds << " s (MAC.exe rc=" << rc << ")\n";

	// 5. read est.txt (src -> tgt = scene -> template)
	std::ifstream fe(out_dir + "\\est.txt");
	if (!fe.is_open()) {
		std::cerr << "[MAC++] est.txt not produced; see " << stdout_path << "\n";
		return false;
	}
	for (int r = 0; r < 4; ++r)
		for (int c = 0; c < 4; ++c)
			if (!(fe >> T_out(r, c))) {
				std::cerr << "[MAC++] failed to parse est.txt.\n";
				return false;
			}
	// est.txt is in the scaled (e.g. metre) frame: T_mm = S^-1 * est * S
	// -> rotation unchanged, translation divided by the scale.
	for (int r = 0; r < 3; ++r) T_out(r, 3) /= P.macpp_scale;
	std::cout << "[MAC++] est (unscaled back to mm) = \n" << T_out << "\n";
	return true;
}

static int match_scene_with_cache(const std::string& scene_path, TemplateCache& cache, const Params& P,
	const std::string& result_path_override = std::string()) {
	const auto start_time = std::chrono::high_resolution_clock::now();
	auto stage_start = start_time;
	auto print_stage_time = [&](const char* name) {
		const auto now = std::chrono::high_resolution_clock::now();
		const double seconds = std::chrono::duration<double>(now - stage_start).count();
		std::cout << "[Timing] " << name << " = " << seconds << " s\n";
		stage_start = now;
	};

	CloudT::Ptr scene_raw(new CloudT);
	if (pcl::io::loadPCDFile(scene_path, *scene_raw) < 0 || scene_raw->size() < 3) return -1;
	scene_raw = keep_finite_points(scene_raw);
	print_stage_time("load_scene");

	auto scene_c = voxel_down(scene_raw, P.voxel_ds_coarse);
	print_stage_time("scene_coarse_downsampling");
	std::cout << "Coarse Size: Scene=" << scene_c->size() << " Templ(cached)=" << cache.coarse->size() << "\n";
	auto scene_n = estimate_normals(scene_c, P.normal_radius_c);
	print_stage_time("scene_coarse_normal_estimation");

	std::vector<RegistrationHypothesis> coarse_hypotheses;
	if (P.use_macpp) {
		// R3-7 baseline: FPFH correspondences + MAC++ (no IVD/RANSAC coarse).
		double macpp_seconds = 0.0;
		Eigen::Matrix4f T_macpp;
		if (!run_macpp_coarse(scene_c, scene_n, cache, scene_path, P, T_macpp, macpp_seconds)) {
			std::cerr << "MAC++ coarse registration failed; aborting (no IVD fallback for a clean baseline).\n";
			return 2;
		}
		coarse_hypotheses.push_back({ 1.0f, T_macpp });
	}
	else {
		std::vector<std::vector<float>> ivd_s;
		compute_ivd_multiscale(scene_c, P.ivd_voxel, P.radii, ivd_s);
		print_stage_time("scene_coarse_ivd");
		const FeatureSet scene_features = build_feature_set(scene_c, scene_n, ivd_s, P);
		std::cout << "Features: Scene=" << scene_features.points->size()
			<< " Templ(cached)=" << cache.features.points->size() << "\n";
		print_stage_time("scene_feature_selection");

		coarse_hypotheses = coarse_match_parallel(scene_features.points, scene_features.normals,
			cache.features.points, cache.features.normals, scene_features.ivd, cache.features.ivd, P);
		if (coarse_hypotheses.empty()) {
			float coarse_score = -1.0f;
			std::cout << "[Coarse] RANSAC found no valid hypothesis; trying PCA initialization...\n";
			const Eigen::Matrix4f pca_transform = pca_initial_alignment(scene_features.points, cache.features.points,
				P.score_radius, coarse_score);
			std::cout << "[Coarse] PCA Score = " << coarse_score << "\n";
			if (coarse_score > 0.0f) coarse_hypotheses.push_back({ coarse_score, pca_transform });
		}
		print_stage_time("coarse_ransac");
		if (coarse_hypotheses.empty()) {
			std::cerr << "Unable to find a valid coarse alignment. Check cloud overlap and scale.\n";
			return 2;
		}
	}
	const Eigen::Matrix4f T_coarse = coarse_hypotheses.front().transform;
	pcl::KdTreeFLANN<PointT> coarse_eval_tree;
	coarse_eval_tree.setInputCloud(cache.coarse);
	const RegistrationStats coarse_stats = evaluate_registration(scene_c, coarse_eval_tree, T_coarse, P.icp_max_corr_r);
	std::cout << "[Coarse] Coverage@" << P.icp_max_corr_r << "mm = " << coarse_stats.coverage
		<< " RMSE@" << P.icp_max_corr_r << "mm = " << coarse_stats.rmse
		<< " (" << coarse_stats.matched << "/" << scene_c->size() << ")\n";
	print_stage_time("coarse_metric_evaluation");

	std::cout << "\n[Refine] Starting Curvature-Guided Sampling...\n";
	auto scene_base = voxel_down(scene_raw, P.voxel_ds_refine);
	std::vector<std::vector<float>> ivd_s_refine;
	const std::vector<float> refine_radii = { P.voxel_ds_refine * 2.0f, P.voxel_ds_refine * 4.0f };
	compute_ivd_multiscale(scene_base, P.voxel_ds_refine, refine_radii, ivd_s_refine);
	auto scene_r = curvature_guided_sampling(scene_base, ivd_s_refine, 0.85f, 0.35f);
	print_stage_time("scene_refine_preparation");
	std::cout << "  Refine Cloud Size: Scene=" << scene_r->size()
		<< " Templ(cached)=" << cache.refine->size() << " (Curvature Guided)\n";

	// [Robustness fix] The five-level feature score alone can rank a wrong
	// hypothesis first (or miss the correct basin entirely), and ICP cannot
	// recover from a wrong basin. Re-rank the retained pool by coarse-cloud
	// coverage (a direct geometric-fit measure), ICP-validate only the most
	// promising ones, and keep the best final alignment.
	std::vector<RegistrationStats> pool_stats(coarse_hypotheses.size());
	for (int h = 0; h < (int)coarse_hypotheses.size(); ++h) {
		pool_stats[h] = evaluate_registration(scene_c, coarse_eval_tree, coarse_hypotheses[h].transform, P.icp_max_corr_r);
	}
	std::vector<int> order(coarse_hypotheses.size());
	for (int h = 0; h < (int)order.size(); ++h) order[h] = h;
	std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
		if (pool_stats[a].coverage != pool_stats[b].coverage) return pool_stats[a].coverage > pool_stats[b].coverage;
		return pool_stats[a].rmse < pool_stats[b].rmse;
	});
	const int validate_count = std::min<int>((int)order.size(), P.icp_validate_top);
	// [Selection fix + experiment] Every candidate is measured on the SAME cloud
	// pair (refine cloud vs refine target); the raw pool transform is re-measured
	// here instead of reusing its coarse-cloud stats, which inflated its coverage
	// and let an unrefined ~1mm-off alignment beat correct ICP results.
	// The final pick follows --hyp-select: cov (coverage-first), rmse (lowest
	// RMSE), window (coverage within 0.01 of the best candidate, then RMSE).
	const Eigen::Matrix4f raw_T = coarse_hypotheses[order.front()].transform;
	std::vector<std::pair<RegistrationStats, Eigen::Matrix4f>> candidates;
	candidates.push_back({ evaluate_registration(scene_r, cache.refine_eval_tree, raw_T, P.icp_max_corr_r), raw_T });
	std::cout << "[Coarse-rank] best pool coverage@" << P.icp_max_corr_r << "mm = " << pool_stats[order.front()].coverage
		<< " RMSE=" << pool_stats[order.front()].rmse << " (hypothesis " << order.front()
		<< ", score=" << coarse_hypotheses[order.front()].score << ")\n";
	print_stage_time("pre_icp_metric_evaluation");

	for (int r = 0; r < validate_count; ++r) {
		const int h = order[r];
		Eigen::Matrix4f T_icp;
		if (!run_icp_stage(scene_r, cache.refine, coarse_hypotheses[h].transform, P.icp_max_corr_r, P.icp_iter_r, T_icp)) {
			std::cout << "[ICP-validate] rank " << r << " (hypothesis " << h << ") did not converge\n";
			continue;
		}
		const RegistrationStats stats = evaluate_registration(
			scene_r, cache.refine_eval_tree, T_icp, P.icp_max_corr_r);
		std::cout << "[ICP-validate] rank " << r << " (hypothesis " << h
			<< ", coarse_cov=" << pool_stats[h].coverage
			<< ", score=" << coarse_hypotheses[h].score
			<< ") -> Coverage@" << P.icp_max_corr_r << "mm = " << stats.coverage
			<< " RMSE=" << stats.rmse << "\n";
		candidates.push_back({ stats, T_icp });
	}
	if (candidates.size() <= 1) {
		std::cerr << "ICP did not converge for any hypothesis; no transform was saved.\n";
		return 3;
	}
	size_t best_idx = 0;
	if (P.hyp_select == 1) {          // rmse-first
		for (size_t i = 1; i < candidates.size(); ++i)
			if (candidates[i].first.rmse < candidates[best_idx].first.rmse) best_idx = i;
	}
	else if (P.hyp_select == 2) {     // coverage window then rmse
		float max_cov = 0.0f;
		for (const auto& c : candidates) max_cov = std::max(max_cov, c.first.coverage);
		bool have = false;
		double best_rmse = 0.0;
		for (size_t i = 0; i < candidates.size(); ++i) {
			if (candidates[i].first.coverage < max_cov - 0.01f) continue;
			if (!have || candidates[i].first.rmse < best_rmse) {
				best_rmse = candidates[i].first.rmse;
				best_idx = i;
				have = true;
			}
		}
	}
	else {                            // coverage-first (previous behaviour, same metric now)
		for (size_t i = 1; i < candidates.size(); ++i)
			if (is_better_registration(candidates[i].first, candidates[best_idx].first)) best_idx = i;
	}
	const RegistrationStats best_stats = candidates[best_idx].first;
	const Eigen::Matrix4f T_final = candidates[best_idx].second;
	std::cout << "[Select] mode=" << (P.hyp_select == 1 ? "rmse" : P.hyp_select == 2 ? "window" : "cov")
		<< " candidate " << best_idx << (best_idx == 0 ? " (raw pool best)" : " (ICP result)")
		<< "\n";
	print_stage_time("icp");
	std::cout << "[Metrics] Best ICP Coverage@" << P.icp_max_corr_r << "mm = "
		<< best_stats.coverage << " RMSE=" << best_stats.rmse << "\n";
	print_stage_time("post_icp_metric_evaluation");
	std::cout << T_final << "\n";

	const std::string output_path = result_path_override.empty()
		? "T_" + path_stem(scene_path) + "_to_template.txt"
		: result_path_override;
	save_matrix_txt(output_path, T_final);
	std::cout << "[Output] Transform saved to " << output_path << "\n";
	const auto end_time = std::chrono::high_resolution_clock::now();
	const double seconds = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time).count() / 1000.0;
	std::cout << "\n[Success] Total Time: " << seconds << " s\n";
	return 0;
}

// ================== Fusion and evaluation ==================
static bool load_matrix_txt(const std::string& path, Eigen::Matrix4f& T) {
	std::ifstream ifs(path);
	if (!ifs.is_open()) return false;
	for (int r = 0; r < 4; ++r) {
		for (int c = 0; c < 4; ++c) {
			if (!(ifs >> T(r, c))) return false;
		}
	}
	return true;
}

static CloudT::Ptr load_cloud_or_warn(const std::string& path) {
	CloudT::Ptr cloud(new CloudT);
	if (pcl::io::loadPCDFile(path, *cloud) < 0) {
		std::cerr << "Unable to load point cloud: " << path << "\n";
		return CloudT::Ptr();
	}
	return cloud;
}

static CloudT::Ptr transform_cloud(const CloudT::Ptr& in, const Eigen::Matrix4f& T) {
	CloudT::Ptr out(new CloudT);
	out->reserve(in->size());
	for (const auto& p : in->points) {
		out->push_back(transform_point(T, p));
	}
	return out;
}

static std::vector<std::pair<std::string, std::string>> parse_view_pairs(char** argv, int begin, int end) {
	std::vector<std::pair<std::string, std::string>> views;
	for (int i = begin; i + 1 < end; i += 2) views.push_back({ argv[i], argv[i + 1] });
	return views;
}

struct DistanceSummary {
	size_t recorded = 0; // queries with a usable NN distance
	double mae = 0.0;
	double rmse = 0.0;
	double stddev = 0.0;
	float median = 0.0f;
	float p90 = 0.0f;
	float p95 = 0.0f;
	float p99 = 0.0f;
	std::vector<float> distances; // per query point, -1 = not recorded
};

// Nearest-neighbour distance of every query point against a tree built on the
// reference cloud. With record_limit > 0 only distances within that radius are
// kept (overlap-region mode); with record_limit <= 0 every distance is kept.
static void compute_nn_distances(const CloudT::Ptr& query, pcl::KdTreeFLANN<PointT>& tree,
	float record_limit, DistanceSummary& out) {
	const int N = (int)query->size();
	out = DistanceSummary();
	out.distances.assign(N, -1.0f);
	if (N == 0) return;
	std::vector<int> idx(1);
	std::vector<float> sq(1);
#pragma omp parallel for schedule(static) firstprivate(idx, sq)
	for (int i = 0; i < N; ++i) {
		if (tree.nearestKSearch(query->points[i], 1, idx, sq) > 0) {
			const float d = std::sqrt(sq[0]);
			if (record_limit <= 0.0f || d <= record_limit) out.distances[i] = d;
		}
	}
}

static void summarize_distances(DistanceSummary& s) {
	std::vector<float> valid;
	valid.reserve(s.distances.size());
	for (float d : s.distances) if (d >= 0.0f) valid.push_back(d);
	s.recorded = valid.size();
	if (valid.empty()) return;
	double sum = 0.0, sum_sq = 0.0;
	for (float d : valid) { sum += d; sum_sq += (double)d * d; }
	s.mae = sum / (double)s.recorded;
	s.rmse = std::sqrt(sum_sq / (double)s.recorded);
	double variance = sum_sq / (double)s.recorded - s.mae * s.mae;
	s.stddev = std::sqrt(variance > 0.0 ? variance : 0.0);
	std::sort(valid.begin(), valid.end());
	s.median = valid[(size_t)(0.50 * (double)(valid.size() - 1))];
	s.p90 = valid[(size_t)(0.90 * (double)(valid.size() - 1))];
	s.p95 = valid[(size_t)(0.95 * (double)(valid.size() - 1))];
	s.p99 = valid[(size_t)(0.99 * (double)(valid.size() - 1))];
}

static float coverage_at(const DistanceSummary& s, float tau) {
	size_t total = 0, within = 0;
	for (float d : s.distances) {
		if (d < 0.0f) continue;
		++total;
		if (d <= tau) ++within;
	}
	return total ? (float)within / (float)total : 0.0f;
}

static void write_histogram(std::ostream& os, const DistanceSummary& s, float bin_width, float max_range) {
	const int bins = (int)(max_range / bin_width);
	std::vector<size_t> counts(bins + 1, 0); // last bin = overflow
	size_t total = 0;
	for (float d : s.distances) {
		if (d < 0.0f) continue;
		++total;
		int b = (int)(d / bin_width);
		if (b < 0) b = 0;
		if (b > bins) b = bins;
		++counts[b];
	}
	os << "# histogram\n";
	os << "# bin_center_mm,count,fraction\n";
	for (int b = 0; b <= bins; ++b) {
		const float center = (b == bins) ? max_range : (b + 0.5f) * bin_width;
		os << center << "," << counts[b] << ","
			<< (total ? (float)counts[b] / (float)total : 0.0f) << "\n";
	}
}

// Paper Sec. 3.4 evaluation: cloud-to-reference statistics over the full-density
// fused cloud (no resampling): MAE / RMSE / Std / Coverage@tau + error histogram.
static int run_evaluate_mode(const std::string& test_path, const std::string& template_path,
	const std::string& csv_path, float tau, const std::string& transform_path) {
	CloudT::Ptr test = load_cloud_or_warn(test_path);
	if (!test) return -1;
	if (!transform_path.empty() && transform_path != "-") {
		Eigen::Matrix4f T;
		if (!load_matrix_txt(transform_path, T)) {
			std::cerr << "Unable to load matrix: " << transform_path << "\n";
			return -1;
		}
		test = transform_cloud(test, T);
	}
	CloudT::Ptr templ = load_cloud_or_warn(template_path);
	if (!templ) return -1;
	test = keep_finite_points(test);
	templ = keep_finite_points(templ);
	if (test->empty() || templ->empty()) {
		std::cerr << "Empty point cloud after finite filtering.\n";
		return -1;
	}

	// Density floor of the reference sampling: point-based C2P distances cannot
	// go below roughly half of this spacing; final paper numbers use C2M on the CAD mesh.
	const float template_spacing = median_nearest_neighbor_distance(templ);
	pcl::KdTreeFLANN<PointT> tree;
	tree.setInputCloud(templ);
	DistanceSummary stats;
	compute_nn_distances(test, tree, 0.0f, stats);
	summarize_distances(stats);
	const float coverage = coverage_at(stats, tau);

	std::cout << "[Evaluate] test = " << test_path << " (" << test->size() << " pts)\n";
	std::cout << "[Evaluate] template = " << template_path << " (" << templ->size()
		<< " pts, median NN spacing = " << template_spacing << " mm)\n";
	std::cout << "[Evaluate] N = " << stats.recorded << "\n";
	std::cout << "[Evaluate] MAE = " << stats.mae << " mm, RMSE = " << stats.rmse
		<< " mm, Std = " << stats.stddev << " mm\n";
	std::cout << "[Evaluate] P50 = " << stats.median << " mm, P90 = " << stats.p90
		<< " mm, P95 = " << stats.p95 << " mm, P99 = " << stats.p99 << " mm\n";
	std::cout << "[Evaluate] Coverage@" << tau << "mm = " << coverage << "\n";

	std::ofstream ofs(csv_path);
	if (!ofs.is_open()) {
		std::cerr << "Unable to write report: " << csv_path << "\n";
		return -1;
	}
	ofs << "# C2P evaluation summary\n";
	ofs << "# test," << test_path << "\n";
	ofs << "# template," << template_path << "\n";
	ofs << "# transform," << (transform_path.empty() ? "none" : transform_path) << "\n";
	ofs << "# N," << stats.recorded << "\n";
	ofs << "# template_median_nn_mm," << template_spacing << "\n";
	ofs << "# MAE_mm," << stats.mae << "\n";
	ofs << "# RMSE_mm," << stats.rmse << "\n";
	ofs << "# Std_mm," << stats.stddev << "\n";
	ofs << "# P50_mm," << stats.median << "\n";
	ofs << "# P90_mm," << stats.p90 << "\n";
	ofs << "# P95_mm," << stats.p95 << "\n";
	ofs << "# P99_mm," << stats.p99 << "\n";
	ofs << "# tau_mm," << tau << "\n";
	ofs << "# Coverage," << coverage << "\n";
	ofs << "# coverage_ladder\n";
	ofs << "# tau_mm,coverage\n";
	const float ladder[] = { 0.10f, 0.25f, 0.50f, 0.75f, 1.00f, 1.50f, 2.00f, 3.00f };
	for (float t : ladder) ofs << t << "," << coverage_at(stats, t) << "\n";
	write_histogram(ofs, stats, 0.02f, 3.0f);
	std::cout << "[Evaluate] report written to " << csv_path << "\n";
	return 0;
}

// Paper Sec. 3.4: T_i = inv(M_r) * M_i, L_i' = T_i * L_i, fused = U(L_i').
// Default output is the merged cloud in the CAD template frame (used for
// evaluation against the template and for overlay visualization); with
// --ref-frame the merged cloud in the reference frame (paper Eq.11 output)
// is additionally written as <output_base>_ref.pcd.
static int run_fuse_mode(const std::vector<std::pair<std::string, std::string>>& views,
	int ref_index, const std::string& output_base, bool save_ref_frame) {
	if (views.size() < 2) {
		std::cerr << "Fusion requires at least two (scene, matrix) pairs.\n";
		return 1;
	}
	if (ref_index < 0 || ref_index >= (int)views.size()) {
		std::cerr << "Reference index must be in [0, " << views.size() - 1 << "].\n";
		return 1;
	}

	std::vector<Eigen::Matrix4f> matrices(views.size());
	for (size_t i = 0; i < views.size(); ++i) {
		if (!load_matrix_txt(views[i].second, matrices[i])) {
			std::cerr << "Unable to load matrix: " << views[i].second << "\n";
			return -1;
		}
	}

	const Eigen::Matrix4f M_ref_inv = matrices[ref_index].inverse();
	CloudT::Ptr fused_ref(new CloudT);
	size_t total = 0;
	for (size_t i = 0; i < views.size(); ++i) {
		CloudT::Ptr scene = load_cloud_or_warn(views[i].first);
		if (!scene) return -1;
		scene = keep_finite_points(scene);
		const Eigen::Matrix4f T_i = M_ref_inv * matrices[i];
		const CloudT::Ptr transformed = transform_cloud(scene, T_i);
		total += transformed->size();
		std::cout << "[Fuse] view " << i << ": " << views[i].first << " -> "
			<< transformed->size() << " pts\n";
		*fused_ref += *transformed;
	}
	const CloudT::Ptr fused_cad = transform_cloud(fused_ref, matrices[ref_index]);

	const std::string cad_path = output_base + ".pcd";
	if (pcl::io::savePCDFileBinary(cad_path, *fused_cad) != 0) {
		std::cerr << "Unable to save " << cad_path << "\n";
		return -1;
	}
	std::cout << "[Fuse] fused (CAD frame, for evaluation/visualization) = " << cad_path
		<< " (" << fused_cad->size() << " pts)\n";
	if (save_ref_frame) {
		const std::string ref_path = output_base + "_ref.pcd";
		if (pcl::io::savePCDFileBinary(ref_path, *fused_ref) != 0) {
			std::cerr << "Unable to save " << ref_path << "\n";
			return -1;
		}
		std::cout << "[Fuse] fused (reference frame, paper Eq.11) = " << ref_path << "\n";
	}
	return 0;
}

// Deterministic random subsample (Fisher-Yates, fixed seed) used to cap the
// number of query points per direction in the overlap-consistency metric.
static CloudT::Ptr subsample_cloud(const CloudT::Ptr& in, int max_points, unsigned int seed) {
	if (max_points <= 0 || (int)in->size() <= max_points) return in;
	std::vector<int> order(in->size());
	for (int i = 0; i < (int)order.size(); ++i) order[i] = i;
	std::mt19937 rng(seed);
	for (int i = (int)order.size() - 1; i > 0; --i) {
		std::uniform_int_distribution<int> pick(0, i);
		std::swap(order[i], order[pick(rng)]);
	}
	CloudT::Ptr out(new CloudT);
	out->reserve(max_points);
	for (int i = 0; i < max_points; ++i) out->push_back(in->points[order[i]]);
	return out;
}

// Hash-grid downsample keeping one representative point per occupied voxel.
// Used instead of pcl::VoxelGrid, whose int32 grid-index overflow guard makes it
// silently pass the cloud through unchanged at sub-0.1mm leaf sizes.
static CloudT::Ptr hash_grid_downsample(const CloudT::Ptr& in, float leaf) {
	if (leaf <= 0.0f || in->empty()) return in;
	const float inv = 1.0f / leaf;
	std::unordered_map<VoxelKey, int, VoxelHash> first_of_voxel;
	first_of_voxel.reserve(in->size());
	CloudT::Ptr out(new CloudT);
	for (int i = 0; i < (int)in->size(); ++i) {
		const Eigen::Vector3f& p = in->points[i].getVector3fMap();
		VoxelKey k{ (int)std::floor(p.x() * inv), (int)std::floor(p.y() * inv), (int)std::floor(p.z() * inv) };
		if (first_of_voxel.emplace(k, i).second) out->push_back(in->points[i]);
	}
	return out;
}

// CAD-independent quality metric: after all views are placed in one common frame
// (here: the CAD frame via their M_i), nearest-neighbour distances inside the
// overlap regions measure pure stitching consistency between view pairs.
// Cost control for repeated experiments: both sides are downsampled to
// kOverlapVoxel mm (introducing a ~kOverlapVoxel/2 distance floor, far below the
// measured mismatches) and at most kOverlapMaxQueries query points per direction
// (fixed seed) are evaluated; the reported statistic is unchanged in expectation.
static int run_overlap_mode(float radius, const std::string& csv_path,
	const std::vector<std::pair<std::string, std::string>>& views) {
	if (views.size() < 2) {
		std::cerr << "Overlap consistency requires at least two (scene, matrix) pairs.\n";
		return 1;
	}
	const float kOverlapVoxel = 0.05f;
	const int kOverlapMaxQueries = 300000;
	const size_t V = views.size();
	std::vector<CloudT::Ptr> clouds(V);
	std::vector<pcl::KdTreeFLANN<PointT>> trees(V);
	for (size_t i = 0; i < V; ++i) {
		CloudT::Ptr scene = load_cloud_or_warn(views[i].first);
		if (!scene) return -1;
		Eigen::Matrix4f M;
		if (!load_matrix_txt(views[i].second, M)) {
			std::cerr << "Unable to load matrix: " << views[i].second << "\n";
			return -1;
		}
		clouds[i] = hash_grid_downsample(transform_cloud(keep_finite_points(scene), M), kOverlapVoxel);
		trees[i].setInputCloud(clouds[i]);
		std::cout << "[Overlap] view " << i << ": " << views[i].first << " -> "
			<< clouds[i]->size() << " pts (voxel " << kOverlapVoxel << "mm)\n";
	}

	std::ofstream ofs(csv_path);
	if (!ofs.is_open()) {
		std::cerr << "Unable to write report: " << csv_path << "\n";
		return -1;
	}
	ofs << "# inter-view overlap consistency (CAD-independent)\n";
	ofs << "# radius_mm," << radius << "\n";
	ofs << "# note: both sides voxel-downsampled to " << kOverlapVoxel << "mm (floor ~"
		<< kOverlapVoxel * 0.5f << "mm); query points subsampled to <= " << kOverlapMaxQueries
		<< " per direction (fixed seed)\n";
	ofs << "# pair,points_i,points_j,overlap_frac_i_to_j,mae_i_to_j,rmse_i_to_j,std_i_to_j,"
		<< "overlap_frac_j_to_i,mae_j_to_i,rmse_j_to_i,std_j_to_i,mae_both,rmse_both,std_both\n";

	for (size_t i = 0; i + 1 < V; ++i) {
		for (size_t j = i + 1; j < V; ++j) {
			const CloudT::Ptr query_i = subsample_cloud(clouds[i], kOverlapMaxQueries, 4200u + (unsigned int)(i * 17 + j));
			const CloudT::Ptr query_j = subsample_cloud(clouds[j], kOverlapMaxQueries, 4200u + (unsigned int)(j * 17 + i));
			DistanceSummary ij, ji;
			compute_nn_distances(query_i, trees[j], radius, ij);
			summarize_distances(ij);
			compute_nn_distances(query_j, trees[i], radius, ji);
			summarize_distances(ji);
			DistanceSummary both;
			both.distances = ij.distances;
			both.distances.insert(both.distances.end(), ji.distances.begin(), ji.distances.end());
			summarize_distances(both);

			std::cout << "[Overlap] pair " << i << "-" << j << ": overlap " << ij.recorded
				<< "/" << query_i->size() << " and " << ji.recorded << "/" << query_j->size()
				<< " (r=" << radius << "mm), combined MAE = " << both.mae
				<< " mm, RMSE = " << both.rmse << " mm, Std = " << both.stddev << " mm\n";

			ofs << i << "-" << j << ","
				<< query_i->size() << "," << query_j->size() << ","
				<< (float)ij.recorded / (float)query_i->size() << ","
				<< ij.mae << "," << ij.rmse << "," << ij.stddev << ","
				<< (float)ji.recorded / (float)query_j->size() << ","
				<< ji.mae << "," << ji.rmse << "," << ji.stddev << ","
				<< both.mae << "," << both.rmse << "," << both.stddev << "\n";
		}
	}
	std::cout << "[Overlap] report written to " << csv_path << "\n";
	return 0;
}

// ================== MAIN ==================
int main(int argc, char** argv) {
	std::cout << "==========================================\n";
	std::cout << "Detected CPU Threads: " << omp_get_max_threads() << "\n";
	std::cout << (omp_get_max_threads() == 1 ? "!!! WARNING: SINGLE THREAD MODE !!!\n" : "PARALLEL MODE: ENABLED (Full Speed)\n");
	std::cout << "==========================================\n\n";
	if (argc < 3) {
		std::cout << "Usage: cad_match.exe scene.pcd template.pcd\n"
			<< "   or: cad_match.exe --batch template.pcd scene1.pcd [scene2.pcd ...]\n"
			<< "   or: cad_match.exe --noise-batch template.pcd output_dir sigma_ratio scene1.pcd [scene2.pcd ...]\n"
			<< "   or: cad_match.exe --fuse <reference_index> <output_base> [--ref-frame] (<scene.pcd> <matrix.txt> x N, N>=2)\n"
			<< "   or: cad_match.exe --evaluate <test.pcd> <template.pcd> <report.csv> [tau_mm=0.5] [to_template_matrix.txt]\n"
			<< "   or: cad_match.exe --overlap <radius_mm> <report.csv> (<scene.pcd> <matrix.txt> x N, N>=2)\n"
			<< "   Feature-selection switches (usable with any mode): --persistence 0|1 --persistence-ratio 0.30\n"
			<< "     --persistence-min-scales 2 --min-spacing 0|1 --min-spacing-mm 1.5\n"
			<< "     --hyp-select cov|rmse|window  (hypothesis selection criterion experiment)\n"
			<< "   MAC++ baseline (R3-7): --macpp --macpp-exe <MAC.exe> --macpp-workdir <dir>\n"
			<< "     [--macpp-ref <frozen_matrix.txt>] [--fpfh-radius 5.0] [--macpp-inlier-tol 0.5]\n"
			<< "     [--matrix-output <T.txt>]\n";
		return 0;
	}

	const std::string mode = argv[1];
	if (mode == "--fuse") {
		bool save_ref_frame = false;
		std::vector<char*> pair_args;
		for (int i = 4; i < argc; ++i) {
			if (std::string(argv[i]) == "--ref-frame") save_ref_frame = true;
			else pair_args.push_back(argv[i]);
		}
		if (pair_args.size() < 4 || pair_args.size() % 2 != 0) {
			std::cerr << "Fuse mode: --fuse <reference_index> <output_base> [--ref-frame] (<scene.pcd> <matrix.txt> x N, N>=2)\n";
			return 1;
		}
		std::vector<std::pair<std::string, std::string>> views;
		for (size_t i = 0; i + 1 < pair_args.size(); i += 2) views.push_back({ pair_args[i], pair_args[i + 1] });
		return run_fuse_mode(views, std::atoi(argv[2]), argv[3], save_ref_frame);
	}
	if (mode == "--evaluate") {
		if (argc < 5) {
			std::cerr << "Evaluate mode: --evaluate <test.pcd> <template.pcd> <report.csv> [tau_mm=0.5] [to_template_matrix.txt]\n";
			return 1;
		}
		const float tau = argc > 5 ? (float)std::atof(argv[5]) : 0.5f;
		return run_evaluate_mode(argv[2], argv[3], argv[4], tau, argc > 6 ? argv[6] : std::string());
	}
	if (mode == "--overlap") {
		if (argc < 8 || ((argc - 4) % 2) != 0) {
			std::cerr << "Overlap mode: --overlap <radius_mm> <report.csv> (<scene.pcd> <matrix.txt> x N, N>=2)\n";
			return 1;
		}
		return run_overlap_mode((float)std::atof(argv[2]), argv[3], parse_view_pairs(argv, 4, argc));
	}

	const bool batch_mode = std::string(argv[1]) == "--batch";
	const bool noise_batch_mode = std::string(argv[1]) == "--noise-batch";
	if (batch_mode && argc < 4) {
		std::cerr << "Batch mode requires one template and at least one scene.\n";
		return 1;
	}
	if (noise_batch_mode && argc < 6) {
		std::cerr << "Noise batch requires template, output directory, sigma ratio, and at least one scene.\n";
		return 1;
	}
	const std::string template_path = argv[2];
	const std::string noise_output_dir = noise_batch_mode ? argv[3] : std::string();
	const float noise_sigma_ratio = noise_batch_mode ? static_cast<float>(std::atof(argv[4])) : 0.0f;
	if (noise_batch_mode && noise_sigma_ratio < 0.0f) {
		std::cerr << "Noise sigma ratio must be non-negative.\n";
		return 1;
	}
	const int scene_start = noise_batch_mode ? 5 : (batch_mode ? 3 : 1);
	// Optional feature-selection switches (used by the ablation experiments) are
	// stripped from the command line wherever they appear, so they can never
	// leak into the positional scene lists of --batch/--noise-batch.
	Params P;
	std::string matrix_output_override;
	std::vector<std::string> clean_args;
	for (int i = 1; i < argc; ++i) {
		const std::string a = argv[i];
		if (a == "--persistence" && i + 1 < argc) P.persistence = std::atoi(argv[++i]) != 0;
		else if (a == "--persistence-ratio" && i + 1 < argc) P.persistence_ratio = (float)std::atof(argv[++i]);
		else if (a == "--persistence-min-scales" && i + 1 < argc) P.persistence_min_scales = std::atoi(argv[++i]);
		else if (a == "--min-spacing" && i + 1 < argc) P.min_spacing = std::atoi(argv[++i]) != 0;
		else if (a == "--min-spacing-mm" && i + 1 < argc) P.min_spacing_mm = (float)std::atof(argv[++i]);
		else if (a == "--icp-validate-top" && i + 1 < argc) P.icp_validate_top = std::atoi(argv[++i]);
		else if (a == "--hyp-select" && i + 1 < argc) {
			const std::string v = argv[++i];
			P.hyp_select = (v == "rmse") ? 1 : (v == "window") ? 2 : 0;
		}
		else if (a == "--macpp") P.use_macpp = true;
		else if (a == "--macpp-exe" && i + 1 < argc) P.macpp_exe = argv[++i];
		else if (a == "--macpp-ref" && i + 1 < argc) P.macpp_ref = argv[++i];
		else if (a == "--macpp-workdir" && i + 1 < argc) P.macpp_workdir = argv[++i];
		else if (a == "--fpfh-radius" && i + 1 < argc) P.fpfh_radius = (float)std::atof(argv[++i]);
		else if (a == "--macpp-inlier-tol" && i + 1 < argc) P.macpp_inlier_tol = (float)std::atof(argv[++i]);
		else if (a == "--macpp-scale" && i + 1 < argc) P.macpp_scale = (float)std::atof(argv[++i]);
		else if (a == "--matrix-output" && i + 1 < argc) matrix_output_override = argv[++i];
		else clean_args.push_back(a);
	}
	std::vector<char*> clean_argv;
	clean_argv.push_back(argv[0]);
	for (const auto& a : clean_args) clean_argv.push_back(const_cast<char*>(a.c_str()));
	argc = (int)clean_argv.size();
	argv = clean_argv.data();
	// The positional scene range was initially derived from the original argv.
	// Recompute its end after option stripping so the batch loop never indexes
	// past the compacted argument array.
	const int cleaned_scene_end = batch_mode || noise_batch_mode ? argc : 2;

	std::cout << "[Parameters] mode=fixed coarse_voxel=" << P.voxel_ds_coarse << "mm"
		<< " ivd_voxel=" << P.ivd_voxel << "mm ivd_radii={2,4,8}mm keypoints=" << P.max_features
		<< " ransac_iterations=" << P.hypotheses << " knn_candidates=" << P.knn_candidates
		<< " candidate_trials=" << P.ransac_candidate_trials << " candidate_rank_scale=" << P.candidate_rank_scale
		<< " score_radius=" << P.score_radius << "mm icp_max_corr=" << P.icp_max_corr_r << "mm"
		<< " persistence=" << (P.persistence ? "on" : "off") << "(" << P.persistence_ratio
		<< ",>=" << P.persistence_min_scales << ")"
		<< " min_spacing=" << (P.min_spacing ? "on" : "off") << "(" << P.min_spacing_mm << "mm)"
		<< " hyp_select=" << (P.hyp_select == 1 ? "rmse" : P.hyp_select == 2 ? "window" : "cov") << "\n";

	const auto cache_start = std::chrono::high_resolution_clock::now();
	TemplateCache cache;
	if (!build_template_cache(template_path, P, cache)) {
		std::cerr << "Unable to load or prepare template cloud.\n";
		return -1;
	}
	const double cache_seconds = std::chrono::duration<double>(
		std::chrono::high_resolution_clock::now() - cache_start).count();
	std::cout << "[Timing] template_cache_build = " << cache_seconds << " s"
		<< " (coarse=" << cache.coarse->size() << ", features=" << cache.features.points->size()
		<< ", refine=" << cache.refine->size() << ")\n";

	int result = 0;
	for (int i = scene_start; i < cleaned_scene_end; ++i) {
		std::string scene_to_match = argv[i];
		if (noise_batch_mode) {
			CloudT::Ptr raw_scene(new CloudT);
			if (pcl::io::loadPCDFile(scene_to_match, *raw_scene) < 0 || raw_scene->size() < 3) {
				std::cerr << "Unable to load scene for noise generation: " << scene_to_match << "\n";
				result = -1;
				continue;
			}
			const float nearest_neighbor = median_nearest_neighbor_distance(raw_scene);
			const float sigma = noise_sigma_ratio * nearest_neighbor;
			const std::string noisy_path = noise_output_dir + "\\noisy_" + path_stem(scene_to_match) + ".pcd";
			const CloudT::Ptr noisy_scene = add_gaussian_noise(raw_scene, sigma, 4200u + static_cast<unsigned int>(i - scene_start));
			if (pcl::io::savePCDFileBinary(noisy_path, *noisy_scene) != 0) {
				std::cerr << "Unable to save noisy scene: " << noisy_path << "\n";
				result = -1;
				continue;
			}
			std::cout << "[Noise] source=" << scene_to_match << " sigma=" << sigma
				<< " (ratio=" << noise_sigma_ratio << ", median_nn=" << nearest_neighbor << ")\n"
				<< "[Noise] saved=" << noisy_path << "\n";
			scene_to_match = noisy_path;
		}
		std::cout << "\n========== Scene " << (i - scene_start + 1) << ": " << scene_to_match << " ==========\n";
		std::string result_path;
		if (noise_batch_mode) {
			const char* labels[] = { "left", "middle", "right" };
			const int label_index = i - scene_start;
			const std::string label = label_index < 3 ? labels[label_index] : ("scene" + std::to_string(label_index + 1));
			result_path = noise_output_dir + "\\T_" + label + "_to_template.txt";
		}
		else if (!matrix_output_override.empty()) {
			result_path = matrix_output_override;
		}
		const int scene_result = match_scene_with_cache(scene_to_match, cache, P, result_path);
		if (scene_result != 0) result = scene_result;
	}
	return result;
}
