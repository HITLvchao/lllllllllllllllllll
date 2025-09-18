from math import *
import numpy as np

# 替换为Falcon的相机内参
cam_fx = 343.7
cam_fy = 439.6
cam_cx = 320.0
cam_cy = 240.0
cam_width = 640
cam_height = 480

# 重新计算视场角（验证是否匹配Falcon的43°左/右、28.5°上视角）
left = atan2(cam_cx, cam_fx)  # 左半视角（应≈0.7505弧度）
right = atan2(cam_width - cam_cx, cam_fx)  # 右半视角（应≈0.7505弧度）
up = atan2(cam_cy, cam_fy)  # 上半视角（应≈0.4974弧度）
print left
print right
print up
print left * 57.3
print up * 57.3
# print 0.5 * (left - right)
# up = atan2(236.743, 257.296)

print exp(0.5)**2
print exp(0.2)**5

a1 = np.array([29.08, 31.51, 32.22, 28.65, 28.95, 28.7, 30.84, 34.29])
a2 = np.array([31.50, 27.20, 30.90, 32.74, 29.65, 30.6, 29.93])

print a1.mean()
print a1.var()
print a1.max()

print a2.mean()
print a2.var()
print a2.max()
