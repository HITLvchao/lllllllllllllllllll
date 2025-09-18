#ifndef _FRONTIER_FINDER_H_
#define _FRONTIER_FINDER_H_

#include <ros/ros.h>
#include <Eigen/Eigen>
#include <memory>
#include <vector>
#include <list>
#include <utility>
#include <cmath>  // 用于数学常量和函数

// 引入EDTEnvironment的定义（确保路径正确）
#include "plan_env/edt_environment.h"

using Eigen::Vector3d;
using Eigen::Vector3i;
using std::shared_ptr;
using std::unique_ptr;
using std::vector;
using std::list;
using std::pair;

class RayCaster;

namespace fast_planner {
class PerceptionUtils;

// 先声明Frontier，因为ConnectedRegion依赖它
struct Frontier;

// Viewpoint to cover a frontier cluster
struct Viewpoint {
  Vector3d pos_;          // 位置
  double yaw_;            // 偏航角
  int visib_num_;         // 可见体素数量
};

// 连通区域数据结构（放在Frontier之后声明，避免未声明错误）
struct ConnectedRegion {
  vector<Frontier> frontiers;  // 属于该区域的边界点（需Frontier先声明）
  vector<Vector3d> coverage_path; // 覆盖路径
  Vector3d centroid; // 区域中心
  Vector3d box_min, box_max; // 区域包围盒
  double area; // 区域面积
  // 视点统计成员
  double visib_mean_ = 0.0;  // 区域内所有视点的visib_num均值
  double visib_std_ = 0.0;   // 区域内所有视点的visib_num标准差
};

// A frontier cluster, the viewpoints to cover it
struct Frontier {
  double curvature = 0.0;      // 边界曲率
  bool is_dead_end = false;     // 是否末端区域
  double axis_deviation = 0.0;  // 轴线偏离度) const { return frontiers_; }
  double visit_density = 0.0;   // 访问密度
  vector<Vector3d> cells_;               // 属于该簇的所有体素
  vector<Vector3d> filtered_cells_;      // 下采样后的体素
  Vector3d average_;                     // 所有体素的平均位置
  int id_;                               // 簇索引
  vector<Viewpoint> viewpoints_;         // 可覆盖该簇的观测点
  Vector3d box_min_, box_max_;           // 包围盒
  list<vector<Vector3d>> paths_;         // 路径
  list<double> costs_;                   // 成本
  bool smallArea = false;                // 是否为小区域
  double boundary_cost = 0.0;            // 边界成本
  double small_area_prob = 0.0;          // 小区域概率
  double axis_angle = 0.0;               // 与主轴线夹角
  int region_id = -1; // 所属区域ID
  double deadend_score;  // 末端衰减分数
};

class FrontierFinder {
public:
  FrontierFinder(const shared_ptr<EDTEnvironment>& edt, ros::NodeHandle& nh);
  ~FrontierFinder();

// 在FrontierFinder类的public部分添加
const list<Frontier>& getFrontierList() const { return frontiers_; }



  void searchFrontiers();
  void computeFrontiersToVisit();
  void updateHeatMap(const Eigen::Vector3d& pos);  // 显式指定Eigen::

  // 新增公共方法
  const std::vector<ConnectedRegion>& getConnectedRegions() const { return connected_regions_; }
  void visualizeCoveragePaths(ros::Publisher& pub);
  double computeMissedReward(const Frontier& ftr);
  bool isSamplePositionValid(const Eigen::Vector3d& pos);
  Viewpoint calculateViewpoint(const Eigen::Vector3d& sample_pos, Frontier& frontier);
  void getCoveragePaths(vector<vector<Vector3d>> &paths);

  void getFrontiers(vector<vector<Vector3d>>& clusters);
  void getDormantFrontiers(vector<vector<Vector3d>>& clusters);
  void getFrontierBoxes(vector<pair<Vector3d, Vector3d>>& boxes);
  void getTopViewpointsInfo(const Vector3d& cur_pos, vector<Vector3d>& points, vector<double>& yaws,
                            vector<Vector3d>& averages);
  void getViewpointsInfo(const Vector3d& cur_pos, const vector<int>& ids, const int& view_num,
                         const double& max_decay, vector<vector<Vector3d>>& points,
                         vector<vector<double>>& yaws, vector<bool>& small_area);
  void updateFrontierCostMatrix();
  void getFullCostMatrix(const Vector3d& cur_pos, const Vector3d& cur_vel, const Vector3d cur_yaw,
                         Eigen::MatrixXd& mat);
  void getPathForTour(const Vector3d& pos, const vector<int>& frontier_ids, vector<Vector3d>& path);

  void setNextFrontier(const int& id);
  bool isFrontierCovered();
  void wrapYaw(double& yaw);

  shared_ptr<PerceptionUtils> percep_utils_;

  bool isNeighborOccupied(const Vector3i& voxel);
  double angleBetweenVectors(const Vector3d& v1, const Vector3d& v2);
  
private:
  vector<double> visit_heatmap_; // 访问热力图
  // 易遗漏区域奖励的权重参数
  double w_curvature_;    // 曲率权重
  double w_deadend_;      // 末端衰减权重
  double w_heatmap_;      // 访问热度图权重
  double w_deviation_;    // 轴线偏离权重
  double w_unknown_;      // 未知区域比例权重

  // 分支相关成员变量
  Vector3d predicted_axis_dir_ = Vector3d(1.0, 0.0, 0.0);  // 主隧道轴线方向
  Vector3d axis_origin_ = Vector3d(0.0, 0.0, 0.0);         // 轴线原点
  double w_b_ = 1.0;                                       // 边界成本权重
  double w_f_ = 1.0;                                       // 小区域价值权重
  double w_c_ = 1.0;                                       // 方向/折返成本权重
  double w_lb_ = 1.0;                                      // 飞行时间权重
  double branch_search_radius_ = 5.0;                      // 分支搜索半径
  double branch_axis_angle_thresh_ = M_PI / 6;             // 分支角度阈值（30度）

  // 连通性参数
  double connectivity_threshold_;   // 区域连通阈值
  double spiral_step_scale_;         // 螺旋步长缩放因子
  ros::NodeHandle nh_; // 用于加载参数
  vector<ConnectedRegion> connected_regions_; // 连通区域列表

  // 阿基米德螺旋参数
  double archimedes_a_;
  double archimedes_b_;
  double theta_step_;  

  // 新增方法
  void detectConnectedRegions();
  void computeRegionProperties(ConnectedRegion &region);
  void generateSpiralCoveragePath(ConnectedRegion &region);
  void mergeCloseRegions();

  // 其他成员函数
  void splitLargeFrontiers(list<Frontier>& frontiers);
  bool splitHorizontally(const Frontier& frontier, list<Frontier>& splits);
  void mergeFrontiers(Frontier& ftr1, const Frontier& ftr2);
  bool isFrontierChanged(const Frontier& ft);
  bool haveOverlap(const Vector3d& min1, const Vector3d& max1, const Vector3d& min2,
                   const Vector3d& max2);
  void computeFrontierInfo(Frontier& frontier);
  void downsample(const vector<Vector3d>& cluster_in, vector<Vector3d>& cluster_out);
  void sampleViewpoints(Frontier& frontier);

  int countVisibleCells(const Vector3d& pos, const double& yaw, const vector<Vector3d>& cluster);
  bool isNearUnknown(const Vector3d& pos);
  vector<Vector3i> sixNeighbors(const Vector3i& voxel);
  vector<Vector3i> tenNeighbors(const Vector3i& voxel);
  vector<Vector3i> allNeighbors(const Vector3i& voxel);
  bool isNeighborUnknown(const Vector3i& voxel);
  void expandFrontier(const Vector3i& first);

  // SDF地图相关包装函数
  int toadr(const Vector3i& idx);
  bool knownfree(const Vector3i& idx);
  bool inmap(const Vector3i& idx);

  // 其他工具函数
  Vector3i searchClearVoxel(const Vector3i& pt);
  bool isInBoxes(const vector<pair<Vector3d, Vector3d>>& boxes, const Vector3i& idx);
  bool canBeMerged(const Frontier& ftr1, const Frontier& ftr2);
  void findViewpoints(const Vector3d& sample, const Vector3d& ftr_avg, vector<Viewpoint>& vps);

  // 数据成员
  vector<char> frontier_flag_;
  list<Frontier> frontiers_, dormant_frontiers_, tmp_frontiers_;
  vector<int> removed_ids_;
  list<Frontier>::iterator first_new_ftr_;
  Frontier next_frontier_;

  // 参数
  int cluster_min_;
  double cluster_size_xy_, cluster_size_z_;
  double candidate_rmax_, candidate_rmin_, candidate_dphi_, min_candidate_dist_,
      min_candidate_clearance_;
  int down_sample_;
  double min_view_finish_fraction_, resolution_;
  int min_visib_num_, candidate_rnum_;
  double x_bound_min, x_bound_max, y_bound_min, y_bound_max;

  // 工具类
  shared_ptr<EDTEnvironment> edt_env_;
  unique_ptr<RayCaster> raycaster_;
};

}  // namespace fast_planner
#endif

