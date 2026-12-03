# 噪声鲁棒性实验 manifest

- 生成时间: 2026-08-30 23:01:22
- exe: historical frozen build of CADBridge3D (binary is not redistributed)
- 模板(C2P 参考): `data/vr_frame/cad/cad_template_poisson_r0.5mm.pcd` (sha256=1cc48b2ae9d6c9990b7901611a70c6e30df796b050be162cc7c834bfaf8ad2ac)
- 干净场景源: `left_cleaned.pcd` (sha256=b4afcb88cf5b424984577505899a823806947a60918e7d483361947c484ec6) | `middle_cleaned.pcd` (sha256=467397de8c0e7c0e325ff6d6ae943ae09ec1cc22e909ad70314b971dc076e42c) | `right_cleaned.pcd` (sha256=e02718acb81b1ef6767d5cee555e24f0d3cc59af9530d866ab9ce92d72506e47)
- sigma(mm): 0.1, 0.5, 1
- seed_offset: 0, 1, 2 (噪声种子 = 4200 + offset*1000 + 视角序号)
- 配置: window: "(默认)"; alloff: "--persistence 0 --min-spacing 0"
- 加噪场景目录: noise_robustness_gen/s<sigma>_seed<seed>/ (每种 sigma×seed 只生成一次, 两配置复用)
- 指标口径: 融合云 C2P 对模板点云 tau=0.5mm; 单视角 C2P tau=3.0mm (全分辨率); icp_cov3_* 为 step1 日志 [Metrics] 口径(与既有基线可比)
- 运行明细: noise_robustness_runs.csv; 汇总: noise_robustness_summary.csv
