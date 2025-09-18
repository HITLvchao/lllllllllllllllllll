#include <active_perception/frontier_finder.h>
#include <plan_env/sdf_map.h>
#include <plan_env/raycast.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <plan_env/edt_environment.h>
#include <active_perception/perception_utils.h>
#include <active_perception/graph_node.h>
#include <pcl/filters/voxel_grid.h>
#include <Eigen/Eigenvalues>
#include <cmath>
// 在文件顶部添加
#include <pcl/kdtree/kdtree_flann.h>
// 在现有#include下方补充以下2个头文件
#include <pcl/features/moment_of_inertia_estimation.h>


namespace fast_planner
{
  // 构造函数实现
  FrontierFinder::FrontierFinder(const EDTEnvironment::Ptr &edt, ros::NodeHandle &nh):nh_(nh)
  {
    this->edt_env_ = edt;
int voxel_num = edt->sdf_map_->getVoxelNum();
    frontier_flag_ = vector<char>(voxel_num, 0);
    fill(frontier_flag_.begin(), frontier_flag_.end(), 0);
  // 原有参数直接赋值
    nh.param("frontier/cluster_min", cluster_min_, 20);
    nh.param("frontier/cluster_size_xy", cluster_size_xy_, 3.0);
    nh.param("frontier/cluster_size_z", cluster_size_z_, 2.0);
    
    // 新增连通性参数初始化
    connectivity_threshold_ = 5.0;   // 区域连通阈值(米)
    spiral_step_scale_ = 2.0;        // 螺旋步长(分辨率倍数)
    
    // 加载原有参数
    nh.param("frontier/cluster_min", cluster_min_, -1);
    nh.param("frontier/cluster_size_xy", cluster_size_xy_, -1.0);
    nh.param("frontier/cluster_size_z", cluster_size_z_, -1.0);
    nh.param("frontier/min_candidate_dist", min_candidate_dist_, -1.0);
    nh.param("frontier/min_candidate_clearance", min_candidate_clearance_, -1.0);
    nh.param("frontier/candidate_dphi", candidate_dphi_, -1.0);
    nh.param("frontier/candidate_rmax", candidate_rmax_, -1.0);
    nh.param("frontier/candidate_rmin", candidate_rmin_, -1.0);
    nh.param("frontier/candidate_rnum", candidate_rnum_, -1);
    nh.param("frontier/down_sample", down_sample_, -1);
    nh.param("frontier/min_visib_num", min_visib_num_, -1);
    nh.param("frontier/min_view_finish_fraction", min_view_finish_fraction_, -1.0);
    nh.param("frontier/x_bound_min", x_bound_min, -1.0);
    nh.param("frontier/y_bound_min", y_bound_min, -1.0);
    nh.param("frontier/x_bound_max", x_bound_max, -1.0);
    nh.param("frontier/y_bound_max", y_bound_max, -1.0);
// 在构造函数中添加
nh.param("spiral/archimedes_a", this->archimedes_a_, 0.0);
nh.param("spiral/archimedes_b", this->archimedes_b_, 2.0);
nh.param("spiral/theta_step", this->theta_step_, M_PI/36);
  // 新增易遗漏区域奖励参数
  nh.param("missed_reward/w_curvature", w_curvature_, 3.0);
  nh.param("missed_reward/w_deadend", w_deadend_, 5.0);
  nh.param("missed_reward/w_heatmap", w_heatmap_, 4.0);
  nh.param("missed_reward/w_deviation", w_deviation_, 2.0);
  nh.param("missed_reward/w_unknown", w_unknown_, 1.5);
    // 初始化分支相关参数与权重（非静态成员）
    nh.param("branch_cost/w_b", this->w_b_, 1.0);
    nh.param("branch_cost/w_f", this->w_f_, 1.0);
    nh.param("branch_cost/w_c", this->w_c_, 1.0);
    nh.param("branch_cost/w_lb", this->w_lb_, 1.0);
    nh.param("branch_param/search_radius", this->branch_search_radius_, 5.0);
    nh.param("branch_param/axis_angle_thresh", this->branch_axis_angle_thresh_, M_PI/6);
        nh.param("frontier/connectivity_threshold", connectivity_threshold_, 5.0);
    // 初始化主隧道轴线
    this->predicted_axis_dir_ = Eigen::Vector3d(1.0, 0.0, 0.0);
    this->axis_origin_ = Eigen::Vector3d(0.0, 0.0, 0.0);

    raycaster_.reset(new RayCaster);
    resolution_ = edt_env_->sdf_map_->getResolution();
    Eigen::Vector3d origin, size;
    edt_env_->sdf_map_->getRegion(origin, size);
    raycaster_->setParams(resolution_, origin);

    percep_utils_.reset(new PerceptionUtils(nh));

  visit_heatmap_ = vector<double>(voxel_num, 0.0);
  }

  FrontierFinder::~FrontierFinder()
  {
  }
void FrontierFinder::updateHeatMap(const Vector3d& pos) {
  Eigen::Vector3i idx;
  edt_env_->sdf_map_->posToIndex(pos, idx);
  int adr = toadr(idx);
  
  // 指数衰减更新
  for (int i = 0; i < visit_heatmap_.size(); ++i) {
    visit_heatmap_[i] *= 0.95;  // 衰减系数
  }
  visit_heatmap_[adr] = min(1.0, visit_heatmap_[adr] + 0.2);
}
  // 辅助函数：计算两个向量的夹角（弧度，取锐角）
  double FrontierFinder::angleBetweenVectors(const Eigen::Vector3d& v1, const Eigen::Vector3d& v2)
  {
    if (v1.norm() < 1e-6 || v2.norm() < 1e-6) return 0.0;
    double dot = v1.normalized().dot(v2.normalized());
    dot = std::max(std::min(dot, 1.0), -1.0);  // 防止数值溢出
    double angle = acos(dot);
    return std::min(angle, M_PI - angle);  // 取锐角
  }

  void FrontierFinder::searchFrontiers()
  {
    ros::Time t1 = ros::Time::now();
    tmp_frontiers_.clear();

    // Bounding box of updated region
    Vector3d update_min, update_max;
    edt_env_->sdf_map_->getUpdatedBox(update_min, update_max, true);

    // Removed changed frontiers in updated map
    auto resetFlag = [&](list<Frontier>::iterator &iter, list<Frontier> &frontiers)
    {
      Eigen::Vector3i idx;
      for (auto cell : iter->cells_)
      {
        edt_env_->sdf_map_->posToIndex(cell, idx);
        frontier_flag_[toadr(idx)] = 0;
      }
      iter = frontiers.erase(iter);
    };

    removed_ids_.clear();
    int rmv_idx = 0;
    for (auto iter = frontiers_.begin(); iter != frontiers_.end();)
    {
      if (haveOverlap(iter->box_min_, iter->box_max_, update_min, update_max) &&
          isFrontierChanged(*iter))
      {
        resetFlag(iter, frontiers_);
        removed_ids_.push_back(rmv_idx);
      }
      else
      {
        ++rmv_idx;
        ++iter;
      }
    }
    for (auto iter = dormant_frontiers_.begin(); iter != dormant_frontiers_.end();)
    {
      if (haveOverlap(iter->box_min_, iter->box_max_, update_min, update_max) &&
          isFrontierChanged(*iter))
        resetFlag(iter, dormant_frontiers_);
      else
        ++iter;
    }

    // Search new frontier within box slightly inflated from updated box
    Vector3d search_min = update_min - Vector3d(1, 1, 0.5);
    Vector3d search_max = update_max + Vector3d(1, 1, 0.5);
    Vector3d box_min, box_max;
    edt_env_->sdf_map_->getBox(box_min, box_max);
    for (int k = 0; k < 3; ++k)
    {
      search_min[k] = max(search_min[k], box_min[k]);
      search_max[k] = min(search_max[k], box_max[k]);
    }
    Eigen::Vector3i min_id, max_id;
    edt_env_->sdf_map_->posToIndex(search_min, min_id);
    edt_env_->sdf_map_->posToIndex(search_max, max_id);

    for (int x = min_id(0); x <= max_id(0); ++x)
      for (int y = min_id(1); y <= max_id(1); ++y)
        for (int z = min_id(2); z <= max_id(2); ++z)
        {
          // Scanning the updated region to find seeds of frontiers
          Eigen::Vector3i cur(x, y, z);
          if (frontier_flag_[toadr(cur)] == 0 && knownfree(cur) && isNeighborUnknown(cur))
          {
            // Expand from the seed cell to find a complete frontier cluster
            expandFrontier(cur);
          }
        }
    splitLargeFrontiers(tmp_frontiers_);
    detectConnectedRegions();
    ROS_WARN_THROTTLE(5.0, "Frontier t: %lf", (ros::Time::now() - t1).toSec());
  }
void FrontierFinder::detectConnectedRegions()
{
    connected_regions_.clear();
    
    // 创建点云用于KD树
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>());
    for (const auto& frontier : frontiers_) {
        pcl::PointXYZ pt;
        pt.x = frontier.average_.x();
        pt.y = frontier.average_.y();
        pt.z = frontier.average_.z();
        cloud->push_back(pt);
    }
    
    // 创建KD树
    pcl::KdTreeFLANN<pcl::PointXYZ> kdtree;
    kdtree.setInputCloud(cloud);
    
    vector<bool> visited(frontiers_.size(), false);
    
    for (size_t i = 0; i < frontiers_.size(); ++i) {
        if (visited[i]) continue;
        
        ConnectedRegion new_region;
        queue<int> region_queue;
        region_queue.push(i);
        visited[i] = true;
        
        while (!region_queue.empty()) {
            int idx = region_queue.front();
            region_queue.pop();
            
            // 获取当前边界点
            auto it = frontiers_.begin();
            advance(it, idx);
            Frontier &ftr = *it;
            new_region.frontiers.push_back(ftr);
            
            // 使用KD树进行半径搜索
            vector<int> pointIdxRadiusSearch;
            vector<float> pointRadiusSquaredDistance;
            
            pcl::PointXYZ searchPoint = cloud->points[idx];
            if (kdtree.radiusSearch(searchPoint, connectivity_threshold_, 
                                   pointIdxRadiusSearch, pointRadiusSquaredDistance) > 0) {
                for (size_t j = 0; j < pointIdxRadiusSearch.size(); ++j) {
                    int nbr_idx = pointIdxRadiusSearch[j];
                    if (!visited[nbr_idx]) {
                        region_queue.push(nbr_idx);
                        visited[nbr_idx] = true;
                    }
                }
            }
        }
        
        computeRegionProperties(new_region);
        connected_regions_.push_back(new_region);
    }
    
    mergeCloseRegions();
}
  // 新增：计算区域属性
void FrontierFinder::computeRegionProperties(ConnectedRegion &region)
{
    region.centroid.setZero();
    region.box_min = region.frontiers.front().box_min_;
    region.box_max = region.frontiers.front().box_max_;
    region.area = 0.0;
    
    for (auto &ftr : region.frontiers) {
        region.centroid += ftr.average_;
        
        // 更新包围盒
        for (int i = 0; i < 3; ++i) {
            region.box_min[i] = min(region.box_min[i], ftr.box_min_[i]);
            region.box_max[i] = max(region.box_max[i], ftr.box_max_[i]);
        }
        
        // 累加面积
        Vector3d size = ftr.box_max_ - ftr.box_min_;
        region.area += size[0] * size[1];
    }
    
    region.centroid /= region.frontiers.size();
    
    // 修正中心点位置（确保在自由空间）
    if (edt_env_->sdf_map_->getInflateOccupancy(region.centroid) != 0) {
        Vector3d nearest_free = region.centroid;
        double min_dist = numeric_limits<double>::max();
        
        for (auto &ftr : region.frontiers) {
            for (auto &cell : ftr.cells_) {
                if (edt_env_->sdf_map_->getInflateOccupancy(cell) == 0) {
                    double dist = (cell - region.centroid).norm();
                    if (dist < min_dist) {
                        min_dist = dist;
                        nearest_free = cell;
                    }
                }
            }
        }
        region.centroid = nearest_free;
    }
    
    generateSpiralCoveragePath(region);
}
  // 新增：生成螺旋覆盖路径
// 修复后的generateSpiralCoveragePath
void FrontierFinder::generateSpiralCoveragePath(ConnectedRegion &region) {
    region.coverage_path.clear();
    
    // 计算最大半径
    Eigen::Vector3d region_size = region.box_max - region.box_min;
    double max_radius = std::max(region_size.x(), region_size.y()) / 2.0;
    
    // 使用区域中心
    Eigen::Vector3d center = region.centroid;
    
    // 阿基米德螺旋参数
    double max_theta = max_radius / archimedes_b_;
    
    // 生成路径点
    for (double theta = 0; theta <= max_theta; theta += theta_step_) {
        double rho = archimedes_a_ + archimedes_b_ * theta;
        Vector3d point;
        point[0] = center[0] + rho * cos(theta);
        point[1] = center[1] + rho * sin(theta);
        point[2] = center[2];
        
        // 边界检查和安全检测
        if (point[0] < region.box_min[0] || point[0] > region.box_max[0] ||
            point[1] < region.box_min[1] || point[1] > region.box_max[1] ||
            edt_env_->sdf_map_->getInflateOccupancy(point) != 0) {
            continue;
        }
        
        region.coverage_path.push_back(point);
    }
}
// 视点位置安全检测
bool FrontierFinder::isSamplePositionValid(const Vector3d& pos) {
    return edt_env_->sdf_map_->isInBox(pos) &&
           edt_env_->sdf_map_->getInflateOccupancy(pos) == 0 &&
           !isNearUnknown(pos);
}

// 视点参数计算
Viewpoint FrontierFinder::calculateViewpoint(const Vector3d& sample_pos, Frontier& frontier) {
    auto &cells = frontier.filtered_cells_;
    if (cells.empty()) return {sample_pos, 0.0, 0};
    
    Eigen::Vector3d ref_dir = (cells.front() - sample_pos).normalized();
    double avg_yaw = 0.0;
    
    for (size_t i = 1; i < cells.size(); ++i) {
        Eigen::Vector3d dir = (cells[i] - sample_pos).normalized();
        double yaw = acos(dir.dot(ref_dir));
        if (ref_dir.cross(dir)[2] < 0) yaw = -yaw;
        avg_yaw += yaw;
    }
    
    avg_yaw = avg_yaw / (cells.size()-1) + atan2(ref_dir[1], ref_dir[0]);
    wrapYaw(avg_yaw);
    
    int visib_num = countVisibleCells(sample_pos, avg_yaw, cells);
    return {sample_pos, avg_yaw, visib_num};
}
 // 新增：合并邻近区域
void FrontierFinder::mergeCloseRegions()
{
    if (connected_regions_.size() < 2) return;
    
    vector<bool> merged(connected_regions_.size(), false);
    vector<ConnectedRegion> new_regions;
    
    for (size_t i = 0; i < connected_regions_.size(); ++i) {
        if (merged[i]) continue;
        
        ConnectedRegion merged_region = connected_regions_[i];
        merged[i] = true;
        
        for (size_t j = i+1; j < connected_regions_.size(); ++j) {
            if (merged[j]) continue;
            
            // 检查区域间距离
            double dist = (merged_region.centroid - connected_regions_[j].centroid).norm();
            if (dist < connectivity_threshold_ * 1.5) {
                // 合并区域
                merged_region.frontiers.insert(merged_region.frontiers.end(),
                                              connected_regions_[j].frontiers.begin(),
                                              connected_regions_[j].frontiers.end());
                merged[j] = true;
            }
        }
        
        // 重新计算属性
        computeRegionProperties(merged_region);
        new_regions.push_back(merged_region);
    }
    
    connected_regions_ = new_regions;
}
  void FrontierFinder::expandFrontier(const Eigen::Vector3i &first)
  {
    auto t1 = ros::Time::now();

    // Data for clustering
    queue<Eigen::Vector3i> cell_queue;
    vector<Eigen::Vector3d> expanded;
    Vector3d pos;

    edt_env_->sdf_map_->indexToPos(first, pos);
    expanded.push_back(pos);
    cell_queue.push(first);
    frontier_flag_[toadr(first)] = 1;

    // Search frontier cluster based on region growing (distance clustering)
    while (!cell_queue.empty())
    {
      auto cur = cell_queue.front();
      cell_queue.pop();
      auto nbrs = allNeighbors(cur);
      for (auto nbr : nbrs)
      {
        // Qualified cell should be inside bounding box and frontier cell not clustered
        int adr = toadr(nbr);
        if (frontier_flag_[adr] == 1 || !edt_env_->sdf_map_->isInBox(nbr) ||
            !(knownfree(nbr) && isNeighborUnknown(nbr)))
          continue;

        edt_env_->sdf_map_->indexToPos(nbr, pos);
        expanded.push_back(pos);
        cell_queue.push(nbr);
        frontier_flag_[adr] = 1;
      }
    }
    if (static_cast<int>(expanded.size()) > cluster_min_)
    {
      // Compute detailed info
      Frontier frontier;
      frontier.cells_ = expanded;
      computeFrontierInfo(frontier);
      tmp_frontiers_.push_back(frontier);
    }
  }

  void FrontierFinder::splitLargeFrontiers(list<Frontier> &frontiers)
  {
    list<Frontier> splits, tmps;
    for (auto it = frontiers.begin(); it != frontiers.end(); ++it)
    {
      // Check if each frontier needs to be split horizontally
      if (splitHorizontally(*it, splits))
      {
        tmps.insert(tmps.end(), splits.begin(), splits.end());
        splits.clear();
      }
      else
        tmps.push_back(*it);
    }
    frontiers = tmps;
  }

  bool FrontierFinder::splitHorizontally(const Frontier &frontier, list<Frontier> &splits)
  {
    // Split a frontier into small piece if it is too large
    auto mean = frontier.average_.head<2>();
    bool need_split = false;
    for (auto cell : frontier.filtered_cells_)
    {
      if ((cell.head<2>() - mean).norm() > cluster_size_xy_)
      {
        need_split = true;
        break;
      }
    }
    if (!need_split)
      return false;

    // Compute principal component
    Eigen::Matrix2d cov;
    cov.setZero();
    for (auto cell : frontier.filtered_cells_)
    {
      Eigen::Vector2d diff = cell.head<2>() - mean;
      cov += diff * diff.transpose();
    }
    cov /= double(frontier.filtered_cells_.size());

    // Find eigenvector corresponds to maximal eigenvector
    Eigen::EigenSolver<Eigen::Matrix2d> es(cov);
    auto values = es.eigenvalues().real();
    auto vectors = es.eigenvectors().real();
    int max_idx;
    double max_eigenvalue = -1000000;
    for (int i = 0; i < values.rows(); ++i)
    {
      if (values[i] > max_eigenvalue)
      {
        max_idx = i;
        max_eigenvalue = values[i];
      }
    }
    Eigen::Vector2d first_pc = vectors.col(max_idx);

    // Split the frontier into two groups along the first PC
    Frontier ftr1, ftr2;
    for (auto cell : frontier.cells_)
    {
      if ((cell.head<2>() - mean).dot(first_pc) >= 0)
        ftr1.cells_.push_back(cell);
      else
        ftr2.cells_.push_back(cell);
    }
    computeFrontierInfo(ftr1);
    computeFrontierInfo(ftr2);

    // Recursive call to split frontier that is still too large
    list<Frontier> splits2;
    if (splitHorizontally(ftr1, splits2))
    {
      splits.insert(splits.end(), splits2.begin(), splits2.end());
      splits2.clear();
    }
    else
      splits.push_back(ftr1);

    if (splitHorizontally(ftr2, splits2))
      splits.insert(splits.end(), splits2.begin(), splits2.end());
    else
      splits.push_back(ftr2);

    return true;
  }

  bool FrontierFinder::isInBoxes(
      const vector<pair<Vector3d, Vector3d>> &boxes, const Eigen::Vector3i &idx)
  {
    Vector3d pt;
    edt_env_->sdf_map_->indexToPos(idx, pt);
    for (auto box : boxes)
    {
      bool inbox = true;
      for (int i = 0; i < 3; ++i)
      {
        inbox = inbox && pt[i] > box.first[i] && pt[i] < box.second[i];
        if (!inbox)
          break;
      }
      if (inbox)
        return true;
    }
    return false;
  }

 // 核心修改：更新成本矩阵，加入分支边界代价修正项
  void FrontierFinder::updateFrontierCostMatrix()
  {
    if (!removed_ids_.empty())
    {
      for (auto it = frontiers_.begin(); it != first_new_ftr_; ++it)
      {
        auto cost_iter = it->costs_.begin();
        auto path_iter = it->paths_.begin();
        int iter_idx = 0;
            for (size_t i = 0; i < removed_ids_.size(); ++i)
        {
          while (iter_idx < removed_ids_[i])
          {
            ++cost_iter;
            ++path_iter;
            ++iter_idx;
          }
          cost_iter = it->costs_.erase(cost_iter);
          path_iter = it->paths_.erase(path_iter);
        }
      }
      removed_ids_.clear();
    }

    auto updateCost = [&](const list<Frontier>::iterator &it1, const list<Frontier>::iterator &it2)
    {
      Viewpoint &vui = it1->viewpoints_.front();
      Viewpoint &vuj = it2->viewpoints_.front();
      vector<Vector3d> path_ij;
 // ===== 新增：易遗漏区域奖励 =====
    
    
      // 原有基础成本计算
      double C_original = ViewNode::computeCost(
          vui.pos_, vuj.pos_, vui.yaw_, vuj.yaw_, Vector3d(0, 0, 0), 0, path_ij);
double missed_reward = computeMissedReward(*it2);
double C_new = C_original - missed_reward; // 基于原始成本调整
      // 分支边界代价修正项计算
      Frontier &ftr_i = *it1;
      Frontier &ftr_j = *it2;
      double delta_C_branch = 0.0;
 // 3. 新增：全局覆盖意图修正项（惩罚偏离区域覆盖路径的视点）
  double delta_C_coverage = 0.0;
  // 取两个视点所属区域的覆盖路径（优先用vuj的区域，因vuj是目标视点）
if (it2->region_id != -1 && it2->region_id < static_cast<int>(connected_regions_.size()))
  {
    ConnectedRegion &region = connected_regions_[it2->region_id];
    if (!region.coverage_path.empty())
    {
      // 计算目标视点（vuj）到覆盖路径的最短距离
      double min_dist_to_cp = 1e9;
      for (auto &cp_point : region.coverage_path)
      {
        double dist = (vuj.pos_ - cp_point).norm();
        if (dist < min_dist_to_cp) min_dist_to_cp = dist;
      }
      // 距离越远，惩罚越大（权重可通过参数配置，默认0.5）
      double coverage_weight = 0.5;
      nh_.param("frontier/coverage_cost_weight", coverage_weight, 0.5);
      delta_C_coverage = coverage_weight * min_dist_to_cp;
    }
  }
      // 几何特征计算
      Eigen::Vector3d dir_ij = ftr_j.average_ - ftr_i.average_;
      double D_ij = dir_ij.norm();
      double S_j = ftr_j.cells_.size();
      double theta_ij = 0.0;

      if (D_ij > 1e-3)
      {
        // 使用this指针明确引用类成员函数和变量
        theta_ij = this->angleBetweenVectors(dir_ij, this->predicted_axis_dir_);
      }

      // 三个修正项（使用this指针明确引用类成员变量）
      double term1 = this->w_b_ * ftr_j.boundary_cost * sin(theta_ij);
      double small_area_bonus = ftr_j.smallArea ? 0.5 : 0.0;
      double term2 = -this->w_f_ * ftr_j.small_area_prob * (1 + small_area_bonus);
      double term3 = this->w_c_ * (D_ij / (S_j + 1));
      delta_C_branch = -1*term1  +0*term2+ 2*term3;

      // 最终成本
C_new += delta_C_branch + delta_C_coverage;
	//C_original
      // 更新成本矩阵
      it1->costs_.push_back(C_new);
      it1->paths_.push_back(path_ij);
      reverse(path_ij.begin(), path_ij.end());
      it2->costs_.push_back(C_new);
      it2->paths_.push_back(path_ij);
    };

    // 计算旧边界与新边界的成本
    for (auto it1 = frontiers_.begin(); it1 != first_new_ftr_; ++it1)
      for (auto it2 = first_new_ftr_; it2 != frontiers_.end(); ++it2)
        updateCost(it1, it2);

    // 计算新边界之间的成本
    for (auto it1 = first_new_ftr_; it1 != frontiers_.end(); ++it1)
      for (auto it2 = it1; it2 != frontiers_.end(); ++it2)
      {
        if (it1 == it2)
        {
          it1->costs_.push_back(0);
          it1->paths_.push_back({});
        }
        else
          updateCost(it1, it2);
      }
  }

  void FrontierFinder::mergeFrontiers(Frontier &ftr1, const Frontier &ftr2)
  {
    ftr1.average_ =
        (ftr1.average_ * double(ftr1.cells_.size()) + ftr2.average_ * double(ftr2.cells_.size())) /
        (double(ftr1.cells_.size() + ftr2.cells_.size()));
    ftr1.cells_.insert(ftr1.cells_.end(), ftr2.cells_.begin(), ftr2.cells_.end());
    computeFrontierInfo(ftr1);
  }

  bool FrontierFinder::canBeMerged(const Frontier &ftr1, const Frontier &ftr2)
  {
    Vector3d merged_avg =
        (ftr1.average_ * double(ftr1.cells_.size()) + ftr2.average_ * double(ftr2.cells_.size())) /
        (double(ftr1.cells_.size() + ftr2.cells_.size()));
    for (auto c1 : ftr1.cells_)
    {
      auto diff = c1 - merged_avg;
      if (diff.head<2>().norm() > cluster_size_xy_ || diff[2] > cluster_size_z_)
        return false;
    }
    for (auto c2 : ftr2.cells_)
    {
      auto diff = c2 - merged_avg;
      if (diff.head<2>().norm() > cluster_size_xy_ || diff[2] > cluster_size_z_)
        return false;
    }
    return true;
  }

  bool FrontierFinder::haveOverlap(
      const Vector3d &min1, const Vector3d &max1, const Vector3d &min2, const Vector3d &max2)
  {
    Vector3d bmin, bmax;
    for (int i = 0; i < 3; ++i)
    {
      bmin[i] = max(min1[i], min2[i]);
      bmax[i] = min(max1[i], max2[i]);
      if (bmin[i] > bmax[i] + 1e-3)
        return false;
    }
    return true;
  }

  bool FrontierFinder::isFrontierChanged(const Frontier &ft)
  {
    for (auto cell : ft.cells_)
    {
      Eigen::Vector3i idx;
      edt_env_->sdf_map_->posToIndex(cell, idx);
      if (!(knownfree(idx) && isNeighborUnknown(idx)))
        return true;
    }
    return false;
  }

    void FrontierFinder::computeFrontierInfo(Frontier &ftr)
  {
    // 原有逻辑：计算平均位置和包围盒
// 在计算 ftr.average_ 的代码处添加初始化
ftr.average_.setZero();  // 先初始化为零向量
int valid_count = 0;
for (const auto& cell : ftr.filtered_cells_) {
  ftr.average_ += cell;  // 累加细胞位置
  valid_count++;
}
if (valid_count > 0) {
  ftr.average_ /= valid_count;  // 计算平均值（避免除以零）
} else {
  // 无有效细胞时，设默认平均位置（如原点）
  ftr.average_ = Vector3d(0, 0, 0);
}

    ftr.box_max_ = ftr.cells_.front();
    ftr.box_min_ = ftr.cells_.front();
    for (auto cell : ftr.cells_)
    {
      ftr.average_ += cell;
      for (int i = 0; i < 3; ++i)
      {
        ftr.box_min_[i] = min(ftr.box_min_[i], cell[i]);
        ftr.box_max_[i] = max(ftr.box_max_[i], cell[i]);
      }
    }
    ftr.average_ /= double(ftr.cells_.size());

    // 原有逻辑：下采样
    downsample(ftr.cells_, ftr.filtered_cells_);
// ===== 边界曲率计算（完整修正版） =====
pcl::PointCloud<pcl::PointXYZ> cloud;
for (auto& cell : ftr.filtered_cells_) {
  cloud.points.push_back(pcl::PointXYZ(cell.x(), cell.y(), cell.z()));
}

// 初始化曲率默认值（避免未赋值风险）
ftr.curvature = 0.0;

if (!cloud.points.empty()) {  // 仅当点云非空时计算
  // 1. 计算点云质心
  Eigen::Vector3f centroid(0, 0, 0);
  for (const auto& pt : cloud.points) {
    centroid.x() += pt.x;
    centroid.y() += pt.y;
    centroid.z() += pt.z;
  }
  centroid /= cloud.points.size();

  // 2. 计算协方差矩阵
  Eigen::Matrix3f covariance_matrix = Eigen::Matrix3f::Zero();
  for (const auto& pt : cloud.points) {
    Eigen::Vector3f pt_vec(pt.x, pt.y, pt.z);
    Eigen::Vector3f diff = pt_vec - centroid;
    covariance_matrix += diff * diff.transpose();
  }
  covariance_matrix /= (cloud.points.size() - 1);  // 样本协方差归一化

  // 3. 计算特征值并排序（所有操作都在else块内，变量作用域覆盖使用）
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3f> eigen_solver(covariance_matrix);
  Eigen::Vector3f eigen_values = eigen_solver.eigenvalues();
  
  // 特征值降序排序（此时eigen_values已在当前作用域内定义）
  std::sort(eigen_values.data(), eigen_values.data() + 3, std::greater<float>());
  
  // 计算曲率（避免除以0）
  ftr.curvature = eigen_values[1] / (eigen_values[0] + 1e-6);
}

// 后续代码（末端衰减检测等）不变...

  // 2. 末端衰减检测
// 修正代码（先判断容器非空）
if (ftr.viewpoints_.empty()) {
  // 容器为空时的降级处理（如设默认方向，避免崩溃）
  ftr.deadend_score = 0.0;  // 末端衰减分数设为默认值
  return;  // 跳过后续计算
}

// 容器非空时再计算方向
Vector3d pos_diff = ftr.average_ - ftr.viewpoints_.front().pos_;
// 3. 新增：提前声明 dir 变量（关键！在使用前定义）
Vector3d dir;  // 声明方向向量，未初始化（后续会赋值）
const double eps = 1e-6;  // 极小值阈值，避免浮点误差
if (pos_diff.norm() < eps) {
  // 向量接近零，设默认方向（如沿z轴）
  dir = Vector3d(0, 0, 1);  // 可根据实际场景调整默认方向
} else {
  // 非零向量，正常归一化
  dir = pos_diff.normalized();
}
  for (int i = 1; i <= 5; ++i) {
    Vector3d probe = ftr.viewpoints_.front().pos_ + i * 0.5 * resolution_ * dir;
    if (edt_env_->sdf_map_->getInflateOccupancy(probe) == 1) {
      ftr.is_dead_end = true;
      break;
    }
  }
  
  // 3. 轴线偏离度计算
  Vector3d region_dir = ftr.average_ - axis_origin_;
  ftr.axis_deviation = angleBetweenVectors(region_dir, predicted_axis_dir_);
  
  // 4. 访问密度计算
  Eigen::Vector3i idx;
  edt_env_->sdf_map_->posToIndex(ftr.average_, idx);
  int adr = toadr(idx);
  ftr.visit_density = min(1.0, visit_heatmap_[adr]);
    // 新增：分支特征计算
    // 1. 边界成本
    ftr.boundary_cost = 0.0;

    for (const auto& cell : ftr.cells_)
    {

      if (isNeighborOccupied(idx))
      {
        ftr.boundary_cost += 1.0;
      }
    }
    ftr.boundary_cost /= (ftr.cells_.size() + 1e-6);

    // 2. 小区域概率
    Eigen::Vector3d box_size = ftr.box_max_ - ftr.box_min_;
    double volume = box_size.x() * box_size.y() * box_size.z();
    ftr.small_area_prob = std::exp(-volume / 10.0);

    // 3. 与主轴线夹角（使用this指针明确引用类成员）
    Eigen::Vector3d dir_from_axis = ftr.average_ - this->axis_origin_;
    ftr.axis_angle = this->angleBetweenVectors(dir_from_axis, this->predicted_axis_dir_);
   // +++ 新增：标记边界点所属区域 +++
 
  
      // 新增：计算当前区域内所有候选视点的「可见未知体素数」统计（用于筛选）
  // 转换为int类型后比较（需确保connected_regions_数量不超过int最大值，实际场景中通常满足）
if (ftr.region_id != -1 && ftr.region_id < static_cast<int>(connected_regions_.size()))
  {
    ConnectedRegion &region = connected_regions_[ftr.region_id];
    // 收集该区域内所有前沿的候选视点的visib_num
    vector<int> all_visib_nums;
    for (auto &region_ftr : region.frontiers)
    {
      for (auto &vp : region_ftr.viewpoints_)
      {
        all_visib_nums.push_back(vp.visib_num_);
      }
    }
    // 计算均值μ和标准差σ
    if (!all_visib_nums.empty())
    {
      double mean = std::accumulate(all_visib_nums.begin(), all_visib_nums.end(), 0.0) / all_visib_nums.size();
      double std_dev = 0.0;
      for (int num : all_visib_nums) std_dev += pow(num - mean, 2);
      std_dev = sqrt(std_dev / all_visib_nums.size());
      // 存储区域统计结果（用于后续筛选）
      region.visib_mean_ = mean;
      region.visib_std_ = std_dev;
    }
  }
   // / +++ 新增：标记边界点所属区域 +++
    ftr.region_id = -1; // 默认值
    
    for (size_t i = 0; i < connected_regions_.size(); ++i) {
        for (auto &region_ftr : connected_regions_[i].frontiers) {
            if (ftr.id_ == region_ftr.id_) {
                ftr.region_id = i;
                break;
            }
        }
        if (ftr.region_id != -1) break;
    }
  }
// 新增函数：计算易遗漏区域奖励
double FrontierFinder::computeMissedReward(const Frontier& ftr) {
  double reward = 0.0;
  
  // 1. 曲率奖励（非线性增强）
  reward += w_curvature_ * min(1.0, pow(ftr.curvature, 2));
  
  // 2. 末端衰减奖励
  if (ftr.is_dead_end) {
    reward += w_deadend_;
  }
  
  // 3. 访问频率奖励（访问越少奖励越高）
  reward += w_heatmap_ * (1.0 - ftr.visit_density);
  
  // 4. 方向偏离奖励
  reward += w_deviation_ * ftr.axis_deviation;
  
  // 5. 未知比例奖励
  int unknown_count = 0;
  for (auto cell : ftr.cells_) {
    Eigen::Vector3i idx;
    edt_env_->sdf_map_->posToIndex(cell, idx);
    if (edt_env_->sdf_map_->getOccupancy(idx) == SDFMap::UNKNOWN)
      unknown_count++;
  }
  double unknown_ratio = static_cast<double>(unknown_count) / ftr.cells_.size();
  reward += w_unknown_ * unknown_ratio;
  
  return reward;
}
  // 新增：获取连通区域的覆盖路径
void FrontierFinder::getCoveragePaths(vector<vector<Vector3d>> &paths)
{
    paths.clear();
    for (auto &region : connected_regions_) {
        paths.push_back(region.coverage_path);
    }
}
  void FrontierFinder::computeFrontiersToVisit()
  {
    first_new_ftr_ = frontiers_.end();
    int new_num = 0;
    int new_dormant_num = 0;
     // 新增：从参数服务器加载标准分z（控制筛选严格程度，默认1.0）
  double z_score = 1.0;
  nh_.param("frontier/visib_z_score", z_score, 1.0); // 需在构造函数中初始化nh_为类成员

     for (auto &tmp_ftr : tmp_frontiers_)
  {
    sampleViewpoints(tmp_ftr);
    if (!tmp_ftr.viewpoints_.empty())
    {
      // 新增：区域级统计筛选（淘汰低价值视点）
      if (tmp_ftr.region_id != -1 && tmp_ftr.region_id < (int)connected_regions_.size())
      {
        ConnectedRegion &region = connected_regions_[tmp_ftr.region_id];
        if (region.visib_std_ > 1e-3) // 确保统计有效
        {
          double threshold = region.visib_mean_ - z_score * region.visib_std_;
          vector<Viewpoint> high_value_vps;
          for (auto &vp : tmp_ftr.viewpoints_)
          {
            // 保留「可见未知体素数≥阈值」的高价值视点
            if (vp.visib_num_ >= threshold)
            {
              high_value_vps.push_back(vp);
            }
          }
          // 替换为筛选后的高价值视点
          tmp_ftr.viewpoints_.swap(high_value_vps);
        }
      }

      // 原有逻辑：排序并插入前沿列表（保留）
      if (!tmp_ftr.viewpoints_.empty())
      {
        ++new_num;
        list<Frontier>::iterator inserted = frontiers_.insert(frontiers_.end(), tmp_ftr);
        sort(inserted->viewpoints_.begin(), inserted->viewpoints_.end(),
             [](const Viewpoint &v1, const Viewpoint &v2) { return v1.visib_num_ > v2.visib_num_; });
        if (first_new_ftr_ == frontiers_.end())
          first_new_ftr_ = inserted;
      }
      else
      {
        dormant_frontiers_.push_back(tmp_ftr);
        ++new_dormant_num;
      }
    }
    // ... 原有ID分配逻辑 ...
    int idx = 0;
    for (auto &ft : frontiers_)
    {
      ft.id_ = idx++;
    }
  }
  }

  void FrontierFinder::getTopViewpointsInfo(
      const Vector3d &cur_pos, vector<Eigen::Vector3d> &points, vector<double> &yaws,
      vector<Eigen::Vector3d> &averages)
  {
    points.clear();
    yaws.clear();
    averages.clear();
    for (auto frontier : frontiers_)
    {
      bool no_view = true;
      for (auto view : frontier.viewpoints_)
      {
        if ((view.pos_ - cur_pos).norm() < min_candidate_dist_)
          continue;
        points.push_back(view.pos_);
        yaws.push_back(view.yaw_);
        averages.push_back(frontier.average_);
        no_view = false;
        break;
      }
      if (no_view)
      {
        auto view = frontier.viewpoints_.front();
        points.push_back(view.pos_);
        yaws.push_back(view.yaw_);
        averages.push_back(frontier.average_);
      }
    }
  }

  void FrontierFinder::getViewpointsInfo(
      const Vector3d &cur_pos, const vector<int> &ids, const int &view_num, const double &max_decay,
      vector<vector<Eigen::Vector3d>> &points, vector<vector<double>> &yaws, vector<bool> &small_area)
  {
    points.clear();
    yaws.clear();
    for (auto id : ids)
    {
      for (auto frontier : frontiers_)
      {
        if (frontier.id_ == id)
        {
          vector<Eigen::Vector3d> pts;
          vector<double> ys;
          int visib_thresh = frontier.viewpoints_.front().visib_num_ * max_decay;
          for (auto view : frontier.viewpoints_)
          {
		if (pts.size() >= (size_t)view_num || view.visib_num_ <= visib_thresh)
              break;
            if ((view.pos_ - cur_pos).norm() < min_candidate_dist_)
              continue;
            pts.push_back(view.pos_);
            ys.push_back(view.yaw_);
          }
          if (pts.empty())
          {
            for (auto view : frontier.viewpoints_)
            {
		if (pts.size() >= (size_t)view_num || view.visib_num_ <= visib_thresh)
                break;
              pts.push_back(view.pos_);
              ys.push_back(view.yaw_);
            }
          }
          points.push_back(pts);
          yaws.push_back(ys);
          small_area.push_back(frontier.smallArea);
        }
      }
    }
  }

  void FrontierFinder::getFrontiers(vector<vector<Eigen::Vector3d>> &clusters)
  {
    clusters.clear();
    for (auto frontier : frontiers_)
      clusters.push_back(frontier.cells_);
  }

  void FrontierFinder::getDormantFrontiers(vector<vector<Vector3d>> &clusters)
  {
    clusters.clear();
    for (auto ft : dormant_frontiers_)
      clusters.push_back(ft.cells_);
  }

  void FrontierFinder::getFrontierBoxes(vector<pair<Eigen::Vector3d, Eigen::Vector3d>> &boxes)
  {
    boxes.clear();
    for (auto frontier : frontiers_)
    {
      Vector3d center = (frontier.box_max_ + frontier.box_min_) * 0.5;
      Vector3d scale = frontier.box_max_ - frontier.box_min_;
      boxes.push_back(make_pair(center, scale));
    }
  }

  void FrontierFinder::getPathForTour(
      const Vector3d &pos, const vector<int> &frontier_ids, vector<Vector3d> &path)
  {
    vector<list<Frontier>::iterator> frontier_indexer;
    for (auto it = frontiers_.begin(); it != frontiers_.end(); ++it)
      frontier_indexer.push_back(it);

    vector<Vector3d> segment;
    ViewNode::searchPath(pos, frontier_indexer[frontier_ids[0]]->viewpoints_.front().pos_, segment);
    path.insert(path.end(), segment.begin(), segment.end());

for (size_t i = 0; i < frontier_ids.size() - 1; ++i)
    {
      auto path_iter = frontier_indexer[frontier_ids[i]]->paths_.begin();
      int next_idx = frontier_ids[i + 1];
      for (int j = 0; j < next_idx; ++j)
        ++path_iter;
      path.insert(path.end(), path_iter->begin(), path_iter->end());
    }
  }

void FrontierFinder::getFullCostMatrix(
      const Vector3d &cur_pos, const Vector3d &cur_vel, const Vector3d cur_yaw,
      Eigen::MatrixXd &mat)
  {
    if (false)
    {
      int dim = frontiers_.size() + 2;
      mat.resize(dim, dim);

      int i = 1, j = 1;
      for (auto ftr : frontiers_)
      {
        for (auto cs : ftr.costs_)
          mat(i, j++) = cs;
        ++i;
        j = 1;
      }

      for (auto ftr : frontiers_)
      {
        Viewpoint vj = ftr.viewpoints_.front();
        vector<Vector3d> path;
        mat(0, j) = mat(j, 0) =
            ViewNode::computeCost(cur_pos, vj.pos_, cur_yaw[0], vj.yaw_, cur_vel, cur_yaw[1], path);
        ++j;
      }
      for (j = 1; j < dim - 1; ++j)
      {
        mat(dim - 1, j) = mat(j, dim - 1) = 100;
      }
      mat(0, dim - 1) = mat(dim - 1, 0) = -10000;
    }
    else
    {
      int dimen = frontiers_.size();
      mat.resize(dimen + 1, dimen + 1);
      
      int i = 1, j = 1;
      for (auto ftr : frontiers_)
      {
        for (auto cs : ftr.costs_)
        {
          mat(i, j++) = cs;
        }
        ++i;
        j = 1;
      }

      mat.leftCols<1>().setZero();
      for (auto &ftr : frontiers_)
      {
        Viewpoint vj = ftr.viewpoints_.front();
        vector<Vector3d> path;

        double ftr_x = ftr.average_[0];
        double ftr_y = ftr.average_[1];
        double min_x = std::min(x_bound_max - ftr_x, ftr_x - x_bound_min);
        double min_y = std::min(y_bound_max - ftr_y, ftr_y - y_bound_min);

        double min_dis_edge = std::min(min_x, min_y);
        if ((min_x < 4 || min_y < 4) && (cur_pos - vj.pos_).norm() < 3)
        {
          if (min_dis_edge == min_x)
            min_dis_edge -= ((y_bound_max - y_bound_min) / 2 - min_y) * 3.0;
          else
            min_dis_edge -= ((x_bound_max - x_bound_min) / 2 - min_x) * 3.0;
        }

        if (min_x < 4 && min_y < 4 && (cur_pos - vj.pos_).norm() < 3)
        {
          min_dis_edge -= 20;
        }

        Vector3d pos_dir = (cur_pos - vj.pos_).normalized();
        double angle = fabs(acos(pos_dir.dot(cur_vel.normalized())));
        if (angle > M_PI)
          angle = 2 * M_PI - angle;

        Eigen::Vector3d ftr_dir = (ftr.average_ - vj.pos_).normalized();

        double pre_info = 5;

        if ((cur_pos - vj.pos_).norm() > 3 && (cur_pos - vj.pos_).norm() < 8 && min_dis_edge > 5)
          min_dis_edge *= 1.3;
        
        if ((cur_pos - vj.pos_).norm() > 8)
          min_dis_edge *= 1.5;

        if(vj.pos_[2] > 2.5  && vj.pos_[2] <= 4)
          min_dis_edge += 10;
        if(vj.pos_[2] > 4)
          min_dis_edge += 20;

        double pre_para = 5;
        if ((cur_pos - vj.pos_).norm() < 3 && ftr.average_[2] < 2)
        {
          for (int i = 1; i < 30; i++)
          {
            //int temp_num = 0;
            Eigen::Vector3d temp_pos = ftr.average_ + ftr_dir * 0.1 * i;
            if (!edt_env_->sdf_map_->isInBox(temp_pos) || edt_env_->sdf_map_->getInflateOccupancy(temp_pos) == 1)
            {
              ftr.smallArea = true;
              if (i > 5)
              {
                pre_info = 0.1 * i;
                if (i < 15)
                  pre_para = 15;
              }
              break;
            }

            if (i > 5 && edt_env_->sdf_map_->getOccupancy(temp_pos) == SDFMap::FREE)
            {
              ftr.smallArea = true;
              if (i > 15 && i < 30)
                pre_info = 3.5;
              break;
            }
          }
        }

        bool recovery = false;
        if (recovery)
        {
          min_dis_edge = 0;
          angle = 0;
          pre_info = 5;
        }

        double flyCost = ViewNode::computeCost(cur_pos, vj.pos_, cur_yaw[0], vj.yaw_, cur_vel, cur_yaw[1], path) - (5 - pre_info) * pre_para ;
        //+ min_dis_edge * 0.5 + angle * 0.05 - (5 - pre_info) * pre_para;
        mat(0, j++) = flyCost;
      }
    }
  }

  void FrontierFinder::findViewpoints(
      const Vector3d &sample, const Vector3d &ftr_avg, vector<Viewpoint> &vps)
  {
    if (!edt_env_->sdf_map_->isInBox(sample) ||
        edt_env_->sdf_map_->getInflateOccupancy(sample) == 1 || isNearUnknown(sample))
      return;

    double left_angle_, right_angle_, vertical_angle_, ray_length_;
    auto dir = ftr_avg - sample;
    double hc = atan2(dir[1], dir[0]);

    vector<int> slice_gains;
    for (double phi_h = -M_PI_2; phi_h <= M_PI_2 + 1e-3; phi_h += M_PI / 18)
    {
      int gain = 0;
      for (double phi_v = -vertical_angle_; phi_v <= vertical_angle_; phi_v += vertical_angle_ / 3)
      {
        Vector3d end;
        end[0] = sample[0] + ray_length_ * cos(phi_v) * cos(hc + phi_h);
        end[1] = sample[1] + ray_length_ * cos(phi_v) * sin(hc + phi_h);
        end[2] = sample[2] + ray_length_ * sin(phi_v);

        Vector3i idx;
        raycaster_->input(sample, end);
        while (raycaster_->nextId(idx))
        {
          if (edt_env_->sdf_map_->getInflateOccupancy(idx) == 1 || !edt_env_->sdf_map_->isInBox(idx))
            break;
          if (edt_env_->sdf_map_->getOccupancy(idx) == SDFMap::UNKNOWN)
            ++gain;
        }
      }
      slice_gains.push_back(gain);
    }

    vector<pair<double, int>> yaw_gains;
    for (int i = 0; i < 6; ++i)
    {
      double yaw = hc - M_PI_2 + M_PI / 9.0 * i + right_angle_;
      int gain = 0;
      for (int j = 2 * i; j < 2 * i + 9; ++j)
        gain += slice_gains[j];
      yaw_gains.push_back(make_pair(yaw, gain));
    }

    vps.clear();
    sort(
        yaw_gains.begin(), yaw_gains.end(),
        [](const pair<double, int> &p1, const pair<double, int> &p2)
        {
          return p1.second > p2.second;
        });
    for (int i = 0; i < 3; ++i)
    {
      if (yaw_gains[i].second < min_visib_num_)
        break;
      Viewpoint vp = {sample, yaw_gains[i].first, yaw_gains[i].second};
      while (vp.yaw_ < -M_PI)
        vp.yaw_ += 2 * M_PI;
      while (vp.yaw_ > M_PI)
        vp.yaw_ -= 2 * M_PI;
      vps.push_back(vp);
    }
  }

 void FrontierFinder::sampleViewpoints(Frontier &frontier)
{
  // 1. 原有逻辑：围绕前沿平均位置采样（保留）
  for (double rc = candidate_rmin_, dr = (candidate_rmax_ - candidate_rmin_) / candidate_rnum_;
       rc <= candidate_rmax_ + 1e-3; rc += dr)
    for (double phi = -M_PI; phi < M_PI; phi += candidate_dphi_)
    {
      const Vector3d sample_pos = frontier.average_ + rc * Vector3d(cos(phi), sin(phi), 0);
      // 原有安全性筛选（保留）
      if (!edt_env_->sdf_map_->isInBox(sample_pos) ||
          edt_env_->sdf_map_->getInflateOccupancy(sample_pos) == 1 || isNearUnknown(sample_pos))
        continue;
      // ... 原有偏航角计算、可见性统计 ...
       // 补全：计算偏航角avg_yaw（原有逻辑遗漏）
      auto &cells = frontier.filtered_cells_;
      if (cells.empty()) continue; // 避免空指针访问
      Eigen::Vector3d ref_dir = (cells.front() - sample_pos).normalized();
      double avg_yaw = 0.0;
      for (int i = 1; i < cells.size(); ++i)
      {
        Eigen::Vector3d dir = (cells[i] - sample_pos).normalized();
        double yaw = acos(dir.dot(ref_dir));
        if (ref_dir.cross(dir)[2] < 0) yaw = -yaw;
        avg_yaw += yaw;
      }
      avg_yaw = avg_yaw / cells.size() + atan2(ref_dir[1], ref_dir[0]);
      wrapYaw(avg_yaw);

      // 补全：计算可见未知体素数visib_num（原有逻辑遗漏）
      int visib_num = countVisibleCells(sample_pos, avg_yaw, cells);

      if (visib_num > min_visib_num_)
      {
        Viewpoint vp = {sample_pos, avg_yaw, visib_num};
        frontier.viewpoints_.push_back(vp);
      }
    }

   // 2. 升级：阿基米德螺旋路径采样
    // 新增：从螺旋覆盖路径采样
    if (frontier.region_id != -1 && 
        static_cast<size_t>(frontier.region_id) < connected_regions_.size()) 
    {
        ConnectedRegion &region = connected_regions_[frontier.region_id];
        int step = (region.area > 100.0) ? 1 : 2;
        
        for (size_t i = 0; i < region.coverage_path.size(); i += step) {
            const Vector3d sample_pos = region.coverage_path[i];
            
            // 使用内联的安全检测
            if (!edt_env_->sdf_map_->isInBox(sample_pos) ||
                edt_env_->sdf_map_->getInflateOccupancy(sample_pos) != 0 ||
                isNearUnknown(sample_pos)) {
                continue;
            }
            
            // 使用内联的视点计算
            auto &cells = frontier.filtered_cells_;
            if (cells.empty()) continue;
            
            Eigen::Vector3d ref_dir = (cells.front() - sample_pos).normalized();
            double avg_yaw = 0.0;
            for (size_t j = 1; j < cells.size(); ++j) {
                Eigen::Vector3d dir = (cells[j] - sample_pos).normalized();
                double yaw = acos(dir.dot(ref_dir));
                if (ref_dir.cross(dir)[2] < 0) yaw = -yaw;
                avg_yaw += yaw;
            }
            avg_yaw = avg_yaw / (cells.size()-1) + atan2(ref_dir[1], ref_dir[0]);
            wrapYaw(avg_yaw);
            
            int visib_num = countVisibleCells(sample_pos, avg_yaw, cells);
            if (visib_num > min_visib_num_) {
                Viewpoint vp = {sample_pos, avg_yaw, visib_num};
                frontier.viewpoints_.push_back(vp);
            }
        }
    }
}

  bool FrontierFinder::isFrontierCovered()
  {
    Vector3d update_min, update_max;
    edt_env_->sdf_map_->getUpdatedBox(update_min, update_max);

    auto checkChanges = [&](const list<Frontier> &frontiers)
    {
      for (auto ftr : frontiers)
      {
        if (!haveOverlap(ftr.box_min_, ftr.box_max_, update_min, update_max))
          continue;
        const int change_thresh = min_view_finish_fraction_ * ftr.cells_.size();
        int change_num = 0;
        for (auto cell : ftr.cells_)
        {
          Eigen::Vector3i idx;
          edt_env_->sdf_map_->posToIndex(cell, idx);
          if (!(knownfree(idx) && isNeighborUnknown(idx)) && ++change_num >= change_thresh)
            return true;
        }
      }
      return false;
    };

    if (checkChanges(frontiers_) || checkChanges(dormant_frontiers_))
      return true;

    return false;
  }

  bool FrontierFinder::isNearUnknown(const Eigen::Vector3d &pos)
  {
    const int vox_num = floor(min_candidate_clearance_ / resolution_);
    for (int x = -vox_num; x <= vox_num; ++x)
      for (int y = -vox_num; y <= vox_num; ++y)
        for (int z = -1; z <= 1; ++z)
        {
          Eigen::Vector3d vox;
          vox << pos[0] + x * resolution_, pos[1] + y * resolution_, pos[2] + z * resolution_;
          if (edt_env_->sdf_map_->getOccupancy(vox) == SDFMap::UNKNOWN)
            return true;
        }
    return false;
  }

  int FrontierFinder::countVisibleCells(
      const Eigen::Vector3d &pos, const double &yaw, const vector<Eigen::Vector3d> &cluster)
  {
    percep_utils_->setPose(pos, yaw);
    int visib_num = 0;
    Eigen::Vector3i idx;
    for (auto cell : cluster)
    {
      if (!percep_utils_->insideFOV(cell))
        continue;

      raycaster_->input(cell, pos);
      bool visib = true;
      while (raycaster_->nextId(idx))
      {
        if (edt_env_->sdf_map_->getInflateOccupancy(idx) == 1 ||
            edt_env_->sdf_map_->getOccupancy(idx) == SDFMap::UNKNOWN)
        {
          visib = false;
          break;
        }
      }
      if (visib)
        visib_num += 1;
    }
    return visib_num;
  }

  void FrontierFinder::downsample(
      const vector<Eigen::Vector3d> &cluster_in, vector<Eigen::Vector3d> &cluster_out)
  {
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloudf(new pcl::PointCloud<pcl::PointXYZ>);
    for (auto cell : cluster_in)
      cloud->points.emplace_back(cell[0], cell[1], cell[2]);

    const double leaf_size = edt_env_->sdf_map_->getResolution() * down_sample_;
    pcl::VoxelGrid<pcl::PointXYZ> sor;
    sor.setInputCloud(cloud);
    sor.setLeafSize(leaf_size, leaf_size, leaf_size);
    sor.filter(*cloudf);

    cluster_out.clear();
    for (auto pt : cloudf->points)
      cluster_out.emplace_back(pt.x, pt.y, pt.z);
  }

  void FrontierFinder::wrapYaw(double &yaw)
  {
    while (yaw < -M_PI)
      yaw += 2 * M_PI;
    while (yaw > M_PI)
      yaw -= 2 * M_PI;
  }

  Eigen::Vector3i FrontierFinder::searchClearVoxel(const Eigen::Vector3i &pt)
  {
    queue<Eigen::Vector3i> init_que;
    vector<Eigen::Vector3i> nbrs;
    Eigen::Vector3i cur, start_idx;
    init_que.push(pt);

    while (!init_que.empty())
    {
      cur = init_que.front();
      init_que.pop();
      if (knownfree(cur))
      {
        start_idx = cur;
        break;
      }

      nbrs = sixNeighbors(cur);
      for (auto nbr : nbrs)
      {
        int adr = toadr(nbr);
      }
    }
    return start_idx;
  }

  inline vector<Eigen::Vector3i> FrontierFinder::sixNeighbors(const Eigen::Vector3i &voxel)
  {
    vector<Eigen::Vector3i> neighbors(6);
    Eigen::Vector3i tmp;

    tmp = voxel - Eigen::Vector3i(1, 0, 0);
    neighbors[0] = tmp;
    tmp = voxel + Eigen::Vector3i(1, 0, 0);
    neighbors[1] = tmp;
    tmp = voxel - Eigen::Vector3i(0, 1, 0);
    neighbors[2] = tmp;
    tmp = voxel + Eigen::Vector3i(0, 1, 0);
    neighbors[3] = tmp;
    tmp = voxel - Eigen::Vector3i(0, 0, 1);
    neighbors[4] = tmp;
    tmp = voxel + Eigen::Vector3i(0, 0, 1);
    neighbors[5] = tmp;

    return neighbors;
  }

  inline vector<Eigen::Vector3i> FrontierFinder::tenNeighbors(const Eigen::Vector3i &voxel)
  {
    vector<Eigen::Vector3i> neighbors(10);
    Eigen::Vector3i tmp;
    int count = 0;

    for (int x = -1; x <= 1; ++x)
    {
      for (int y = -1; y <= 1; ++y)
      {
        if (x == 0 && y == 0)
          continue;
        tmp = voxel + Eigen::Vector3i(x, y, 0);
        neighbors[count++] = tmp;
      }
    }
    neighbors[count++] = tmp - Eigen::Vector3i(0, 0, 1);
    neighbors[count++] = tmp + Eigen::Vector3i(0, 0, 1);
    return neighbors;
  }

  inline vector<Eigen::Vector3i> FrontierFinder::allNeighbors(const Eigen::Vector3i &voxel)
  {
    vector<Eigen::Vector3i> neighbors(26);
    Eigen::Vector3i tmp;
    int count = 0;
    for (int x = -1; x <= 1; ++x)
      for (int y = -1; y <= 1; ++y)
        for (int z = -1; z <= 1; ++z)
        {
          if (x == 0 && y == 0 && z == 0)
            continue;
          tmp = voxel + Eigen::Vector3i(x, y, z);
          neighbors[count++] = tmp;
        }
    return neighbors;
  }

  inline bool FrontierFinder::isNeighborUnknown(const Eigen::Vector3i &voxel)
  {
    auto nbrs = sixNeighbors(voxel);
    for (auto nbr : nbrs)
    {
      if (edt_env_->sdf_map_->getOccupancy(nbr) == SDFMap::UNKNOWN)
        return true;
    }
    return false;
  }

  inline bool FrontierFinder::isNeighborOccupied(const Eigen::Vector3i &voxel)
  {
    auto nbrs = allNeighbors(voxel);
    for (auto nbr : nbrs)
    {
      if ((edt_env_->sdf_map_->getOccupancy(nbr) == SDFMap::OCCUPIED || !edt_env_->sdf_map_->isInMap(nbr)) && nbr[2] > 10)
      {
        return true;
      }
    }
    return false;
  }

  inline int FrontierFinder::toadr(const Eigen::Vector3i &idx)
  {
    return edt_env_->sdf_map_->toAddress(idx);
  }

  inline bool FrontierFinder::knownfree(const Eigen::Vector3i &idx)
  {
    return edt_env_->sdf_map_->getOccupancy(idx) == SDFMap::FREE;
  }

  inline bool FrontierFinder::inmap(const Eigen::Vector3i &idx)
  {
    return edt_env_->sdf_map_->isInMap(idx);
  }

} // namespace fast_planner

