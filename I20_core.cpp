#pragma once

#include "I20_core.h"

int sample_ivs_facedet_init(int grp_num) {
    int ret = 0;

    ret = IMP_IVS_CreateGroup(grp_num);
    if (ret < 0) {
        IMP_LOG_ERR(TAG, "IMP_IVS_CreateGroup(%d) failed\n", grp_num);
        return -1;
    }

    return 0;
}

int sample_ivs_facedet_exit(int grp_num) {
    int ret = 0;
    ret = IMP_IVS_DestroyGroup(grp_num);
    if (ret < 0) {
        IMP_LOG_ERR(TAG, "IMP_IVS_DestroyGroup(%d) failed\n", grp_num);
        return -1;
    }
    return 0;
}

int sample_ivs_facedet_start(int grp_num, int chn_num, IMPIVSInterface **interface, int im_size) {
    //check ivs version
    //FACEDET_VERSION_NUM defined in ivs_inf_faceDet.h .
    uint32_t facedet_ver = facedet_get_version_info();
    if (facedet_ver != FACEDET_VERSION_NUM) {
        printf("The version numbers of head file and lib do not match, head file version: %08x, lib version: %08x\n",
               FACEDET_VERSION_NUM, facedet_ver);
        return -1;
    }
    //check ivs version
    int ret = 0;
    facedet_param_input_t param;

    memset(&param, 0, sizeof(facedet_param_input_t));
    param.frameInfo.width = im_size; //recommend 720P
    param.frameInfo.height = im_size;

    param.model_path = "/lib/modules/face_det.bin";
    param.skip_num = 0;
    param.max_face_box = 10;
    param.sense = 3;
    param.detdist = 1;//改成3会立即引发错误
    param.switch_track = true;
    param.ptime = false;
    param.rot90 = false; // reserved
    param.switch_liveness = false; // reserved
    param.switch_face_pose = false; // reserved
    param.switch_face_blur = false; // reserved
    param.nmem_size = (int) (8.5 * 1024 * 1024);//8.5*1024*1024;
    //param.nmem_size = 0;
    param.share_mem_mode = 4;

    *interface = FaceDetInterfaceInit(&param);
    if (*interface == NULL) {
        IMP_LOG_ERR(TAG, "IMP_IVS_CreateGroup(%d) failed\n", grp_num);
        return -1;
    }

    ret = (*interface)->init(*interface);
    if (ret < 0) {
        printf("interface_init error\n");
        return -1;
    }

    return 0;
}

int openHCG(bool open) {
    std::ofstream ispFile("/proc/jz/isp/isp-w00");
    if (!ispFile.is_open()) {
        std::cerr << "无法打开文件 /proc/jz/isp/isp-w00" << std::endl;
        return -1;
    }
    if (open)
        ispFile << "w sen_reg 0x3030 0x01";// 写入指令到设备文件
    else
        ispFile << "w sen_reg 0x3030 0x00";// 写入指令到设备文件
    ispFile.close();
    return 0;
}

int sample_ivs_facedet_stop(int chn_num, IMPIVSInterface *interface) {
    int ret = 0;

    FaceDetInterfaceExit(interface);

    return 0;
}

// 结构体：用于保存人脸信息
typedef struct face_box {
    magik::venus::Bbox_t face_roi;       // 人脸在图像中的位置和大小
    float conf;           //置信度
    int track_id;         // 跟踪人脸的ID
    int no_face_num;      // 连续未检测到该脸的帧数
    int index;            // 与该面部相关的其他信息的索引
    float cached_area;    // 缓存的人脸面积，避免重复计算
} Face_box;

float calculateArea(const magik::venus::Bbox_t &box) {
    return (box.x1 - box.x0) * (box.y1 - box.y0);
}

// 更新face_boxes列表
void updateFaceBoxes(std::vector <Face_box> &face_boxes, facedet_param_output_t *result_det) {
    std::vector<int> to_remove; // 用于保存需要删除的face_boxes的索引
    static const int threshold_to_remove = fps * 1;//但是由于是隔帧检测，实际上是2秒

    for (auto &face_box: face_boxes) {
        face_box.no_face_num++;
    }

    // 遍历所有检测到的人脸
    for (int i = 0; i < result_det->count; i++) {
        // 忽略track_id为-1的人脸 什么情况是-1
        if (result_det->face[i].track_id == -1) {
            continue;
        }

        // 忽略class_id不是0的人脸
        if (result_det->face[i].class_id != 0) {
            continue;
        }

        if (result_det->face[i].confidence > face_conf) {
            // 计算人脸的ROI
            magik::venus::Bbox_t this_face_ROI = {
                    result_det->face[i].show_box.ul.x,
                    result_det->face[i].show_box.ul.y,
                    result_det->face[i].show_box.br.x,
                    result_det->face[i].show_box.br.y
            };

            bool found = false;
            // 在face_boxes中查找该人脸
            for (int j = 0; j < face_boxes.size(); j++) {

                // 如果找到了匹配的人脸
                if (face_boxes.at(j).track_id == result_det->face[i].track_id) {
                    face_boxes.at(j).face_roi = this_face_ROI;
                    face_boxes.at(j).no_face_num = 0;
                    face_boxes.at(j).cached_area = calculateArea(this_face_ROI); // 更新缓存的面积
                    face_boxes.at(j).conf = result_det->face[i].confidence;
                    found = true;
                    break;
                }
            }

            // 如果未在face_boxes中找到该人脸，则添加新的Face_box
            if (!found) {
                Face_box new_face;
                new_face.face_roi = this_face_ROI;
                new_face.track_id = result_det->face[i].track_id;
                new_face.no_face_num = 0;
                new_face.index = i;
                new_face.cached_area = calculateArea(this_face_ROI); // 缓存人脸面积
                new_face.conf = result_det->face[i].confidence;
                face_boxes.push_back(new_face);
            }
        }
    }

    // 删除连续多帧未检测到的人脸
    for (int i = face_boxes.size() - 1; i >= 0; i--) {
        if (face_boxes[i].no_face_num > threshold_to_remove) {
            face_boxes.erase(face_boxes.begin() + i);
        }
    }
}

Face_box
findLargestAndClosestCenterFace(const std::vector <Face_box> &face_boxes, int image_width, int image_height) {//先面积 后距离
    if (face_boxes.empty()) {
        return {}; // 如果列表为空，直接返回默认构造的Face_box
    }

    // 首先按面积降序排序
    std::vector <Face_box> sorted_boxes(face_boxes);
    std::sort(sorted_boxes.begin(), sorted_boxes.end(),
              [](const Face_box &a, const Face_box &b) {
                  return a.cached_area > b.cached_area;
              });

    // 选取前三个，或者较少的面积最大的人脸
    int count = std::min(3, static_cast<int>(sorted_boxes.size()));
    std::vector <Face_box> top_faces(sorted_boxes.begin(), sorted_boxes.begin() + count);

    // 计算图像中心点
    float center_x = image_width / 2.0f;
    float center_y = image_height / 2.0f;

    // 选择最接近中心的人脸
    Face_box closest_face;
    float min_distance = std::numeric_limits<float>::max();
    for (const auto &face: top_faces) {
        float face_center_x = (face.face_roi.x1 + face.face_roi.x0) / 2.0f;
        float face_center_y = (face.face_roi.y1 + face.face_roi.y0) / 2.0f;
        float distance = std::sqrt(std::pow(face_center_x - center_x, 2) + std::pow(face_center_y - center_y, 2));

        if (distance < min_distance) {
            min_distance = distance;
            closest_face = face;
        }
    }

    return closest_face;
}

struct FaceFilter {
    _1EuroFilter<int, int64_t> x0_filter;
    _1EuroFilter<int, int64_t> y0_filter;
    _1EuroFilter<int, int64_t> x1_filter;
    _1EuroFilter<int, int64_t> y1_filter;

    FaceFilter(double Fcmin, double beta)
            : x0_filter(Fcmin, beta), y0_filter(Fcmin, beta),
              x1_filter(Fcmin, beta), y1_filter(Fcmin, beta) {}

    magik::venus::Bbox_t calculate(const magik::venus::Bbox_t &face_box, int64_t t_now) {
        float x0 = static_cast<float>(x0_filter.calculate(static_cast<int>(face_box.x0), t_now));
        float y0 = static_cast<float>(y0_filter.calculate(static_cast<int>(face_box.y0), t_now));
        float x1 = static_cast<float>(x1_filter.calculate(static_cast<int>(face_box.x1), t_now));
        float y1 = static_cast<float>(y1_filter.calculate(static_cast<int>(face_box.y1), t_now));

        return {x0, y0, x1, y1};
    }
};

void checkAndCorrectBox(magik::venus::Bbox_t &roi, int imageWidth, int imageHeight) {//这个函数太笨了吧

    // 先确保x0 < x1 和 y0 < y1
    if (roi.x0 > roi.x1) {
        std::swap(roi.x0, roi.x1);
    }
    if (roi.y0 > roi.y1) {
        std::swap(roi.y0, roi.y1);
    }

    //计算ROI长宽
    float roiWidth = roi.x1 - roi.x0;
    float roiHeight = roi.y1 - roi.y0;

    //计算ROI中心
    float centerX = roi.x0 + roiWidth / 2.0f;
    float centerY = roi.y0 + roiHeight / 2.0f;

    // 增加20%的padding
    float paddingWidth = roiWidth * 0.05f;
    float paddingHeight = roiHeight * 0.05f;
    roi.x0 -= paddingWidth;
    roi.x1 += paddingWidth;
    roi.y0 -= paddingHeight;
    roi.y1 += paddingHeight;

    // 重新计算ROI的宽度和高度
    roiWidth = roi.x1 - roi.x0;
    roiHeight = roi.y1 - roi.y0;

    // 确保ROI的宽度和高度相等
    float newLength = std::max(roiWidth, roiHeight);

    // 限制 newLength 使其不超过图像尺寸
    newLength = std::min(newLength, static_cast<float>(imageWidth));
    newLength = std::min(newLength, static_cast<float>(imageHeight));

    // 使用新的 newLength 更新 ROI
    roi.x0 = centerX - newLength / 2.0f;
    roi.y0 = centerY - newLength / 2.0f;
    roi.x1 = roi.x0 + newLength;
    roi.y1 = roi.y0 + newLength;

    // 确保框坐标在图像范围内
    if (roi.x0 < 0) {
        roi.x0 = 0;
        roi.x1 = newLength;
    }
    if (roi.y0 < 0) {
        roi.y0 = 0;
        roi.y1 = newLength;
    }

    if (roi.x1 > imageWidth) {
        roi.x1 = imageWidth - 1;
        roi.x0 = roi.x1 - newLength;
    }
    if (roi.y1 > imageHeight) {
        roi.y1 = imageHeight - 1;
        roi.y0 = roi.y1 - newLength;
    }

    if (roi.x0 > imageWidth) {
        roi.x0 = imageWidth - 1;
    }
    if (roi.y0 > imageHeight) {
        roi.y0 = imageHeight - 1;
    }

    // 将坐标转换为整数
    int int_x0 = static_cast<int>(roi.x0);
    int int_y0 = static_cast<int>(roi.y0);
    int int_x1 = static_cast<int>(roi.x1);
    int int_y1 = static_cast<int>(roi.y1);

    // 确保坐标是偶数
    int_x0 = (int_x0 % 2 == 0) ? int_x0 : int_x0 + 1;
    int_y0 = (int_y0 % 2 == 0) ? int_y0 : int_y0 + 1;
    int_x1 = (int_x1 % 2 == 0) ? int_x1 : int_x1 - 1;
    int_y1 = (int_y1 % 2 == 0) ? int_y1 : int_y1 - 1;

    // 最后，再将这些整数坐标赋值回 roi 的浮点数坐标
    roi.x0 = static_cast<float>(int_x0);
    roi.y0 = static_cast<float>(int_y0);
    roi.x1 = static_cast<float>(int_x1);
    roi.y1 = static_cast<float>(int_y1);
}

void softmax(cv::Point2f *point) {//这个可以换成君正自己的
    float exp_x = std::exp(point->x);
    float exp_y = std::exp(point->y);
    float sum = exp_x + exp_y;

    point->x = exp_x / sum;
    point->y = exp_y / sum;
}

float get_conf(facedet_param_output_t *result_det, float &max_area_out) {//其实应该对比每个方向的面积是否近似 面积已经输出了
    float max_area = 0.0f;
    float corresponding_metric = 0.0f;  // 与最大面积对应的度量值

    for (int i = 0; i < result_det->count; i++) {
        if (result_det->face[i].class_id != 0)//只有ID是0才是人脸
            continue;

        if (result_det->face[i].confidence > face_conf) {
            magik::venus::Bbox_t this_face_ROI = {
                    result_det->face[i].show_box.ul.x,
                    result_det->face[i].show_box.ul.y,
                    result_det->face[i].show_box.br.x,
                    result_det->face[i].show_box.br.y
            };

            float area = calculateArea(this_face_ROI);
            float metric = result_det->face[i].confidence;;  // 置信度评分

            if (area > max_area) {
                max_area = area;
                corresponding_metric = metric;
            }
        }
    }

    max_area_out = max_area;  // 更新外部变量
//    std::cout << "conf = " << corresponding_metric << "," << result_det->count << std::endl;//每个方向找面积最大的人脸对应的置信度
    return corresponding_metric;
}

int detectFace(IMPIVSInterface *interface, IMPFrameInfo *frameInfo, facedet_param_output_t **result) {
    int ret = interface->preProcessSync(interface, frameInfo);
    if (ret < 0) {
        IMP_LOG_ERR(TAG, "preProcessSync_err\n");
        return ret; // 返回错误码
    }

    ret = interface->processAsync(interface, frameInfo);
    if (ret < 0) {
        IMP_LOG_ERR(TAG, "processAsync_err\n");
        return ret; // 返回错误码
    }

    ret = interface->getResult(interface, (void **) result);
    if (ret < 0) {
        IMP_LOG_ERR(TAG, "getResult_err\n");
        return ret; // 返回错误码
    }

    return 0; // 成功执行
}

int releaseFaceDetectionResult(IMPIVSInterface *interface, facedet_param_output_t **result) {
    int ret = interface->releaseResult(interface, (void **) result);
    if (ret < 0) {
        IMP_LOG_ERR(TAG, "releaseResult failed\n");
        return ret; // 返回错误码
    }

    return 0; // 成功执行
}

float detect_conf(IMPIVSInterface *inf, IMPFrameInfo *frame, float &max_area_out) {//把检测 分析 清空 结合到一起了
    facedet_param_output_t *facedet_result = NULL;

    // 使用封装的detectFace函数进行人脸检测
    int ret = detectFace(inf, frame, &facedet_result);
    if (ret != 0) {
        IMP_LOG_ERR(TAG, "detectFace failed\n");
        return -1.0f;
    }

    // 调用get_conf函数以获取置信度和最大面积
    float conf = get_conf(facedet_result, max_area_out);

    // 使用封装的releaseFaceDetectionResult函数释放检测结果
    ret = releaseFaceDetectionResult(inf, &facedet_result);
    if (ret != 0) {
        IMP_LOG_ERR(TAG, "releaseFaceDetectionResult failed\n");
        return -1.0f;
    }

    return conf;
}

int check_rotation_angle(IMPIVSInterface *facedet_interface, magik::venus::Tensor padding_tensor,
                         magik::venus::Tensor affine_tensor, int padding_size, magik::venus::BsExtendParam affine_param,
                         std::vector <magik::venus::Tensor> matrixs) {
    int ret = 0;
    bool faceDetected = false;

    std::map<int, float> accumulated_scores = {{0,   0.0f},
                                               {45,  0.0f},
                                               {90,  0.0f},
                                               {135, 0.0f},
                                               {180, 0.0f},
                                               {225, 0.0f},
                                               {270, 0.0f},
                                               {315, 0.0f}};

    // 对每个旋转角度执行一次检测
    for (int i = 0; i < matrixs.size(); i++) {
        float max_area = 0.0f;  // 每次旋转初始化
        ret = warp_affine(padding_tensor, affine_tensor, matrixs.at(i), &affine_param);

        IMPFrameInfo nv12_frameinfo;
        nv12_frameinfo.width = padding_size;
        nv12_frameinfo.height = padding_size;
        nv12_frameinfo.virAddr = (uint32_t) affine_tensor.mudata<uint8_t>();
        nv12_frameinfo.pixfmt = PIX_FMT_NV12;

        float conf = detect_conf(facedet_interface, &nv12_frameinfo, max_area);

        if (max_area > 0.0f) {  // 检查是否在某个角度下检测到人脸
            faceDetected = true;
        }

        accumulated_scores[i * 45] = conf;  // 假设matrixs的索引与角度乘以45对应
    }

    if (!faceDetected) {
        return -1;  // 如果没有检测到人脸，返回-1
    }

    int best_angle = std::max_element(accumulated_scores.begin(), accumulated_scores.end(),
                                      [](const std::pair<const int, float> &p1, const std::pair<const int, float> &p2) {
                                          return p1.second < p2.second;
                                      })->first;

    return best_angle;
}

cv::Point2f rotatePoint(const cv::Point2f &point, int angle, const cv::Size &imageSize) {
    // 将角度转换为弧度
    double angleRad = angle * CV_PI / 180.0;

    // 计算图像中心点
    cv::Point2f imageCenter(imageSize.width / 2.0f, imageSize.height / 2.0f);

    // 计算旋转后的点
    cv::Point2f rotatedPoint;
    rotatedPoint.x = std::cos(angleRad) * (point.x - imageCenter.x) - std::sin(angleRad) * (point.y - imageCenter.y) +
                     imageCenter.x;
    rotatedPoint.y = std::sin(angleRad) * (point.x - imageCenter.x) + std::cos(angleRad) * (point.y - imageCenter.y) +
                     imageCenter.y;

    return rotatedPoint;
}

cv::Rect UnpadRect(const cv::Rect &rect, const cv::Size &imageSize, const cv::Size &paddingSize) {
    // 计算垂直方向和水平方向的填充高度和宽度
    int verticalPadding = (paddingSize.height - imageSize.height) / 2;
    int horizontalPadding = (paddingSize.width - imageSize.width) / 2;

    // 创建 rect 的副本进行操作
    cv::Rect adjustedRect = rect;

    // 减去填充的尺寸以调整位置
    adjustedRect.x -= horizontalPadding;
    adjustedRect.y -= verticalPadding;

    // 确保框的位置和尺寸在原始图像范围内
    adjustedRect = adjustedRect & cv::Rect(0, 0, imageSize.width, imageSize.height);

    return adjustedRect;
}

cv::Rect rotateFaceBox(const cv::Rect &faceBox, int angle, const cv::Size &imageSize, const cv::Size &paddingSize) {
    // 计算人脸框中心点
    cv::Point2f center(faceBox.x + faceBox.width / 2.0f, faceBox.y + faceBox.height / 2.0f);

    // 计算旋转后的中心点
    cv::Point2f rotatedCenter = rotatePoint(center, angle, paddingSize);

    // 创建新的旋转后的人脸框
    cv::Rect rotatedBox(rotatedCenter.x - faceBox.width / 2.0f, rotatedCenter.y - faceBox.height / 2.0f, faceBox.width,
                        faceBox.height);

    rotatedBox = UnpadRect(rotatedBox, imageSize, paddingSize);

    return rotatedBox;
}

cv::Rect calculateChestBox(const cv::Rect &faceBox, int angle, const cv::Size &imageSize, const cv::Size &paddingSize) {
    // 计算人脸框的中心点
    cv::Point2f center(faceBox.x + faceBox.width / 2.0f, faceBox.y + faceBox.height / 2.0f);

    // 定义胸部框的大小和初始位置
    int chestWidth = faceBox.width * 3;
    int chestHeight = faceBox.height * 3;
    cv::Point2f chestCenter(center.x, center.y);

    // 计算旋转后的胸部框中心点
    cv::Point2f rotatedCenter = rotatePoint(chestCenter, angle, paddingSize);

    // 创建新的旋转后的胸部框
    cv::Rect rotatedChestBox(rotatedCenter.x - chestWidth / 2.0f, rotatedCenter.y - chestHeight / 2.0f, chestWidth,
                             chestHeight);

    rotatedChestBox = UnpadRect(rotatedChestBox, imageSize, paddingSize);

    return rotatedChestBox;
}

int Auto_brightness_control(cv::Mat gray) {
    float P = 0.2f;
    // 增益调节范围为1-255，218为保持不变，大于128变亮，小于128变暗
    static float currentGain = 128;  // 当前增益值
    const float minGain = 80;   // 增益的最小值
    const float maxGain = 128;  // 增益的最大值
    const float targetBrightness = night_flag.load(std::memory_order_acquire) ? 130 : 130;  // 目标平均亮度
    const float threshold = 1;  // 亮度调节阈值

    // 计算直方图
    int histSize = 256;
    float range[] = {0, 256};
    const float *histRange = {range};
    cv::Mat hist;
    cv::calcHist(&gray, 1, 0, cv::Mat(), hist, 1, &histSize, &histRange, true, false);

    // 计算加权平均亮度
    float weightedSum = 0;
    int totalPixels = gray.rows * gray.cols;
    for (int i = 0; i < histSize; ++i) {
        weightedSum += i * hist.at<float>(i);
    }
    float averageBrightness = weightedSum / totalPixels;

    // 根据加权平均亮度与目标亮度的差值决定是否调节增益
    int error = targetBrightness - averageBrightness;
    if (std::abs(error) > threshold) {
        currentGain += error * P;  // 尝试增加或减少增益
    }

    // 限制增益值在合理的范围内
    currentGain = std::max(minGain, std::min(currentGain, maxGain));

    return currentGain;
}


void set_Auto_EXP() {
    IMPISPAEExprInfo EXP_info;

    IMP_ISP_Tuning_GetAeExprInfo(IMPVI_NUM::IMPVI_MAIN, &EXP_info);

    //std::cout << " exp = " << EXP_info.AeIntegrationTime << " total gain = " << EXP_info.TotalGainDb << " A = " << EXP_info.AeAGain << " D = " << EXP_info.AeDGain << " isp D = " << EXP_info.AeIspDGain << std::endl;

//    EXP_info.AeIspDGain = IspD_gain * 1024;
    EXP_info.AeMaxIspDGain = 10 * 1024;
    EXP_info.AeIspDGain = 1 * 1024;
    EXP_info.AeMode = IMPISPTuningOpsType::IMPISP_TUNING_OPS_TYPE_AUTO;
    EXP_info.AeIntegrationTimeMode = IMPISPTuningOpsType::IMPISP_TUNING_OPS_TYPE_AUTO;//自动
    EXP_info.AeAGainManualMode = IMPISPTuningOpsType::IMPISP_TUNING_OPS_TYPE_AUTO;
    EXP_info.AeDGainManualMode = IMPISPTuningOpsType::IMPISP_TUNING_OPS_TYPE_AUTO;
    EXP_info.AeIspDGainManualMode = IMPISPTuningOpsType::IMPISP_TUNING_OPS_TYPE_MANUAL;//君正不控制这个
    EXP_info.AeIntegrationTimeUnit = IMPISPAEIntegrationTimeUnit::ISP_CORE_EXPR_UNIT_LINE;

    IMP_ISP_Tuning_SetAeExprInfo(IMPVI_NUM::IMPVI_MAIN, &EXP_info);
}

static int thread_exposure() {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(0, &mask);
    if (sched_setaffinity(0, sizeof(mask), &mask) == -1) {
        printf("warning: could not set CPU affinity, continuing...\n");
    }

    prctl(PR_SET_NAME, "thread_exposure");
    printf("\nExposure start!");

    IMPFrameInfo *frame;
    Data_of_yuv frame_temp;
    int ret;
    double t_last = (double) cv::getTickCount();
    for (int frame_idx = 0; run_flag.load(std::memory_order_acquire); frame_idx++) {
        // get NV12 frame
        ret = IMP_FrameSource_GetFrameEx(chn_for_npu, &frame);
        if (ret < 0) {
            IMP_LOG_ERR(TAG, "IMP_FrameSource_GetFrameEx failed\n");
            return NULL;
        }
        // calculate FPS
        double t_now_ = (double) cv::getTickCount();
        double t_s = (t_now_ - t_last) / cv::getTickFrequency();
        real_fps_exposure = 1 / t_s;
        t_last = t_now_;

//        if (frame_idx % 5 == 0) {
//            cv::Mat gray = cv::Mat(frame->height, frame->width, CV_8UC1, (void *) frame->virAddr);
//            uchar YUVBrightnessGain = Auto_brightness_control(gray);
//            IMP_ISP_Tuning_SetBrightness(IMPVI_NUM::IMPVI_MAIN, &YUVBrightnessGain);
//        }
        frame_temp.im_yuv = cv::Mat(1, frame->size, CV_32SC1, (void *) frame->virAddr);
        frame_temp.size = frame->size;
        frame_temp.timeStamp = frame->timeStamp;

        /*release frame*/
        ret = IMP_FrameSource_ReleaseFrameEx(chn_for_npu, frame);
        if (ret < 0) {
            IMP_LOG_ERR(TAG, "IMP_FrameSource_ReleaseFrameEx failed\n");
            return NULL;
        }

        video_buf_exposure.push_back(frame_temp.clone());
        if (video_buf_exposure.size() > 2) {
            video_buf_exposure.pop_front(frame_temp);
        }
    }
}

static int thread_NPU() {
    /*set CPU affinity*/
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(0, &mask);
    if (sched_setaffinity(0, sizeof(mask), &mask) == -1) {
        printf("warning: could not set CPU affinity, continuing...\n");
    }

    /*set thread name*/
    prctl(PR_SET_NAME, "thread_NPU");
    printf("\nNPU start!");

    /*parameter of 1EuroFilter*/
    const double face_Fcmin = 0.00001;
    const double face_beta = 0.00000001;
    FaceFilter face_filter(face_Fcmin, face_beta);

    int ret = 0;

    IMPFrameInfo *frame = NULL;//意义不明
    IMPFrameInfo rotation_frameinfo;
    IMPIVSInterface *facecap_interface = NULL;
    facedet_param_output_t *facedet_result = NULL;
    std::vector <Face_box> face_boxes;
    Face_box best_face_box;
    best_face_box.track_id = -2;//意义不明的-2
    static int64_t t_now = 0;
    static int previous_largest_face_id = -1; // Assuming -1 means no face detected previously
    static int rotation_angle = -1;
    static Data_of_yuv yuv_data;
    magik::venus::Bbox_t roi = {0, 0, 0, 0};
    magik::venus::Bbox_t roi_nopad = {0, 0, 0, 0};
    cv::Point2f *scores = new cv::Point2f(0.0f, 0.0f);
    VoteSystem voteSystem;

    /*size*/
    const int patch_wh = 224;
    int padding_wh = std::max(npu_size.width, npu_size.height);
    cv::Size padding_size = cv::Size(padding_wh, padding_wh);
    static int NV12_mem_size = npu_size.height * npu_size.width * 1.5 * sizeof(uchar);
    static int patch_mem_size = patch_wh * patch_wh;

    /*venus Init*/
    ret = venus::venus_init();
    if (ret < 0) {
        fprintf(stderr, "venus init failed.\n");
        exit(0);
    }

    /*padding Para*/
    magik::venus::BsExtendParam padding_param;
    padding_param.pad_val = 0;
    padding_param.coef_off_enable = false;//禁用色彩校正
    padding_param.pad_type = magik::venus::BsPadType::SYMMETRY;//上下对称填充
    padding_param.in_layout = magik::venus::ChannelLayout::NV12;//输入类型
    padding_param.out_layout = magik::venus::ChannelLayout::NV12;//输出类型

    /*full rotation Param*/
    magik::venus::BsExtendParam full_rotation_param;
    full_rotation_param.pad_val = 0;
    full_rotation_param.coef_off_enable = false;//禁用色彩校正
    full_rotation_param.pad_type = magik::venus::BsPadType::NONE;//旋转不涉及填补
    full_rotation_param.in_layout = magik::venus::ChannelLayout::NV12;//输入类型
    full_rotation_param.out_layout = magik::venus::ChannelLayout::NV12;//输出类型

    /*crop resize Para*/
    magik::venus::BsExtendParam crop_resize_param;
    crop_resize_param.pad_val = 0;
    crop_resize_param.coef_off_enable = false;//禁用颜色校正
    crop_resize_param.pad_type = magik::venus::BsPadType::BOTTOM_RIGHT;//数据增强里是这么做的
    crop_resize_param.in_layout = magik::venus::ChannelLayout::NV12;//输入类型
    crop_resize_param.out_layout = magik::venus::ChannelLayout::NV12;//输出类型

    /*full tensor(NV12) -> padding tensor(NV12) -> affine tensor(nv12) -> detection(NV12 input)*/
    /*full tensor(NV12) -> crop& resize tensor(GRAY)->model input tensor(4chn)*/

    /*tensors*/
    magik::venus::Tensor full_image({1, npu_size.height, npu_size.width, 1},
                                    magik::venus::TensorFormat::NV12);//这里的 height 不需要 * 1.5
    magik::venus::Tensor padding_full_image({1, padding_wh, padding_wh, 1}, magik::venus::TensorFormat::NV12);
    magik::venus::Tensor affine_full_image({1, padding_wh, padding_wh, 1}, magik::venus::TensorFormat::NV12);
    magik::venus::Tensor crop_resize_patch({1, patch_wh, patch_wh, 1}, magik::venus::TensorFormat::NV12);
    std::vector <magik::venus::Bbox_t> boxs;
    std::vector <venus::Tensor> tensors;
    //uint8_t* gray_addr = gray_img.mudata<uint8_t>();//bug?我不理解这个为什么会引发错误  answer:tensor指向的位置可能会变的

    /*load model*/
    std::unique_ptr <venus::BaseNet> model;
    std::string model_path = "/lib/modules/model_3.bin";
    model = venus::net_create(magik::venus::TensorFormat::NHWC);
    ret = model->load_model(model_path.c_str());
    if (ret < 0) {
        fprintf(stderr, "load model failed.\n");
        return NULL;
    }

    /*get model input*/
    auto model_input_ptr = model->get_input(0);
    uint8_t *model_input_addr = model_input_ptr.get()->mudata<uint8_t>();
    model_input_ptr->reshape({1, patch_wh, patch_wh, 4});//venus NHWC只支持4通道输入
    std::memset((void *) model_input_addr, 0, patch_wh * patch_wh * 4);

    /*load model for IVS*/
    sample_ivs_facedet_init(grp_num);

    sample_ivs_facedet_start(grp_num, chn_for_npu, &facecap_interface, padding_wh);

    //IMP_FrameSource_SetFrameDepth(chn_for_npu, 0);//不知道有什么用

    /*gen rotation matrices*/
    std::vector <magik::venus::Tensor> full_rotation_matrices;
    float centerX = padding_wh / 2.0;
    float centerY = padding_wh / 2.0;
    int angles[] = {0, 45, 90, 135, 180, 225, 270, 315};

    for (int angle: angles) {
        magik::venus::Tensor matrix({1, 2, 3, 1}, magik::venus::TensorFormat::NHWC);
        magik::venus::get_affine_rotation_matrix(angle, 1, centerX, centerY, matrix.mudata<float>());
        full_rotation_matrices.push_back(matrix);
    }

    std::vector <magik::venus::Tensor> patch_rotation_matrices;

    bool detect_face = true; // 初始设置为 true，意味着第一帧执行人脸检测
    int detect_face_count = 0;

    KCFTracker tracker(true, false);
    cv::Rect roi_rect = cv::Rect(0, 0, 0, 0);
    float vote_score = -2;//意义不明的-2
    double t_last = (double) cv::getTickCount();
    for (int frame_idx = 0; run_flag.load(std::memory_order_acquire); frame_idx++) {
        /*check rotation angle*/
        if (best_face_box.track_id != previous_largest_face_id) {
            std::cout << "current ID = " << best_face_box.track_id << " previous ID = " << previous_largest_face_id
                      << std::endl;
            rotation_angle = -1;
            face_boxes.clear();
            detect_face_count = 0;
            tracker.init_flag = false;
            roi_rect = cv::Rect(0, 0, 0, 0);
            det_angle_flag.store(true, std::memory_order_release);
            /*ID has changed, detect direction*/
            std::map<int, int> angleVotes;

            {
                std::lock_guard <std::mutex> lock(npu_raw_mutex);
                for (int i = 0; i < fps / 3; i++)//检测5次 并不是连续5帧，因为每次检测耗时较长
                {
                    /*get a NV12 frame*/
                    if (video_buf_exposure.empty()) {
                        continue;
                    }
                    video_buf_exposure.pop_front_clone(yuv_data);
                    magik::venus::memcopy((void *) full_image.mudata<uint8_t>(), (void *) yuv_data.im_yuv.data,
                                          NV12_mem_size);

                    /*padding & affine*/
                    ret = warp_resize(full_image, padding_full_image, &padding_param);
                    ret = warp_affine(padding_full_image, affine_full_image,
                                      full_rotation_matrices.at(rotation_angle / 45), &full_rotation_param);

                    int detectedAngle = check_rotation_angle(facecap_interface, padding_full_image, affine_full_image,
                                                             padding_wh, full_rotation_param, full_rotation_matrices);

                    // 如果检测到有效的角度，则对该角度进行投票
                    if (detectedAngle != -1) {
                        angleVotes[detectedAngle]++;
                    }
                }
            }

            // 找出获得最多票的角度
            int maxVotesAngle = 0;
            for (const auto &vote: angleVotes) {
                if (vote.second > maxVotesAngle) {
                    rotation_angle = vote.first;
                    maxVotesAngle = vote.second;
                }
            }

            // 打印最终选定的角度
            std::cout << "Best detected angle: " << rotation_angle << " with " << maxVotesAngle << " votes."
                      << std::endl;

            if (rotation_angle == -1) {
//                if (frame_idx % 5 == 0) {
//                    cv::Mat gray = cv::Mat(yuv_data.height, yuv_data.width, CV_8UC1, (void *) yuv_data.im_yuv.data);
//                    uchar YUVBrightnessGain = Auto_brightness_control(gray);
//                    IMP_ISP_Tuning_SetBrightness(IMPVI_NUM::IMPVI_MAIN, &YUVBrightnessGain);
//                }
                set_Auto_EXP();//防止过曝欠曝导致检测不到
                continue;//检测不出来就一直检测
            }

            det_angle_flag.store(false, std::memory_order_release);


            /*start cooling*/
            std::map<int, int> faceIdVotes;
            for (int i = 0; i < fps; ++i) {
                /*get a NV12 frame*/
                if (video_buf_exposure.empty()) {
                    usleep(10);
                    continue;
                }
                video_buf_exposure.pop_front_clone(yuv_data);

                t_now = yuv_data.timeStamp;
                magik::venus::memcopy((void *) full_image.mudata<uint8_t>(), (void *) yuv_data.im_yuv.data,
                                      NV12_mem_size);

                /*padding & affine*/
                ret = warp_resize(full_image, padding_full_image, &padding_param);
                ret = warp_affine(padding_full_image, affine_full_image, full_rotation_matrices.at(rotation_angle / 45),
                                  &full_rotation_param);

                rotation_frameinfo.width = padding_wh;
                rotation_frameinfo.height = padding_wh;
                rotation_frameinfo.virAddr = (uint32_t) affine_full_image.mudata<uint8_t>();
                rotation_frameinfo.pixfmt = PIX_FMT_NV12;

                int ret = detectFace(facecap_interface, &rotation_frameinfo, &facedet_result);
                updateFaceBoxes(face_boxes, facedet_result);
                ret = releaseFaceDetectionResult(facecap_interface, &facedet_result);

                if (!face_boxes.empty())
                    best_face_box = findLargestAndClosestCenterFace(face_boxes, padding_wh, padding_wh);

                //不等冷却 直接传出去
                roi = best_face_box.face_roi;
                if (calculateArea(roi) != 0) {
                    roi = face_filter.calculate(roi, t_now);

                    int x = static_cast<int>(roi.x0);//npu的分辨率是960*540
                    int y = static_cast<int>(roi.y0);
                    int width = static_cast<int>(roi.x1 - roi.x0);
                    int height = static_cast<int>(roi.y1 - roi.y0);//这里是按照大图算的坐标，得换算回去
                    cv::Rect face_roi = rotateFaceBox(cv::Rect(x, y, width, height), rotation_angle, npu_size,
                                                      padding_size);
                    cv::Rect chest_roi = calculateChestBox(cv::Rect(x, y, width, height), rotation_angle, npu_size,
                                                           padding_size);

                    {
                        std::lock_guard <std::mutex> lock(npu_data_mutex);
                        NPU_data.face_ROI = cv::Rect(face_roi.x, face_roi.y, face_roi.width,
                                                     face_roi.height);//960 -> 960
                        NPU_data.chest_ROI = cv::Rect(chest_roi.x, chest_roi.y, chest_roi.width,
                                                      chest_roi.height);//960 -> 960
                        NPU_data.rotation_angle = rotation_angle;
                    }
                }

                // 进行投票 为什么还要再投票一次
                if (best_face_box.track_id != -1) { // 确保track_id有效
                    faceIdVotes[best_face_box.track_id]++;
                }
            }

            // 确定获得最多票数的ID
            int mostVotedId = -1;
            int maxVotesId = 0;
            for (const auto &vote: faceIdVotes) {
                if (vote.second > maxVotesId) {
                    mostVotedId = vote.first;
                    maxVotesId = vote.second;
                }
            }
            previous_largest_face_id = mostVotedId; // Update the previous ID
            std::cout << "Selected ID: " << mostVotedId << " with " << maxVotesId << " votes." << std::endl;
            continue;
        }
        /*下面是正常流程*/
        /*get a NV12 frame*/
        if (video_buf_exposure.empty()) {
            continue;
        }
        video_buf_exposure.pop_front_clone(yuv_data);

        // calculate FPS
        double t_now_ = (double) cv::getTickCount();
        double t_s = (t_now_ - t_last) / cv::getTickFrequency();
        real_fps_NPU = 1 / t_s;
        t_last = t_now_;

        /*这步copy可能是不必要的 是否可以让tensor直接指向viraddr answer:不能，tensor只能指向nmem上的地址*/
        magik::venus::memcopy((void *) full_image.mudata<uint8_t>(), (void *) yuv_data.im_yuv.data, NV12_mem_size);

        /*padding & affine*/
        ret = warp_resize(full_image, padding_full_image, &padding_param);
        ret = warp_affine(padding_full_image, affine_full_image, full_rotation_matrices.at(rotation_angle / 45),
                          &full_rotation_param);

        cv::Mat gray = cv::Mat(padding_wh, padding_wh, CV_8UC1, (void *) affine_full_image.mudata<uint8_t>());
        gray.convertTo(gray, CV_32F, 1.0f / 255.0f);

        cv::Mat bgr;
        cv::Mat nv12(npu_size.height + npu_size.height * 0.5f, npu_size.width, CV_8UC1, (void *) yuv_data.im_yuv.data);
        cv::cvtColor(nv12, bgr, cv::COLOR_YUV2BGR_NV12);

        // detect_face_count == 0检测人脸
//        if (!detect_face_count) {
            rotation_frameinfo.width = padding_wh;
            rotation_frameinfo.height = padding_wh;
            rotation_frameinfo.virAddr = (uint32_t) affine_full_image.mudata<uint8_t>();
            rotation_frameinfo.pixfmt = PIX_FMT_NV12;

            /*detect face*/
            int ret = detectFace(facecap_interface, &rotation_frameinfo, &facedet_result);
            updateFaceBoxes(face_boxes, facedet_result);
            ret = releaseFaceDetectionResult(facecap_interface, &facedet_result);

            best_face_box = findLargestAndClosestCenterFace(face_boxes, padding_wh, padding_wh);//是不是padding size更合适

            roi = best_face_box.face_roi;

//            if (calculateArea(roi) != 0) {  // 检测到人脸
//                if (tracker.init_flag) {  // 如果已经初始化过tracker
//                    cv::Rect temp_rect = cv::Rect(roi.x0, roi.y0, roi.x1 - roi.x0, roi.y1 - roi.y0);
//                    cv::Rect intersection = temp_rect & roi_rect;
//                    cv::Rect unionRect = temp_rect | roi_rect;
//                    float iou = static_cast<float>(intersection.area()) / static_cast<float>(unionRect.area());
//                    if (iou > 0.6f) {  // 当交集/并集大于0.6时，更新tracker，否则重新初始化tracker
//                        roi_rect = tracker.update(gray);
//                        detect_face_count++;
//                    } else {
//                        roi_rect = temp_rect;
//                        tracker.init(roi_rect, gray);
//                    }
//                } else {
//                    roi_rect = cv::Rect(roi.x0, roi.y0, roi.x1 - roi.x0, roi.y1 - roi.y0);
//                    tracker.init(roi_rect, gray);
//                }
//            } else {
//                detect_face_count = 0;
//            }
//        } else {
//            // 更新Tracker
//            roi_rect = tracker.update(gray);
//
//            if (detect_face_count % 5 == 0 && detect_face_count != 0) {
//                // 睡眠检测
//                checkAndCorrectBox(roi, padding_wh, padding_wh);
//
//                /*start crop_resize*/
//                boxs.clear();
//                boxs.push_back(roi);
//
//                tensors.clear();
//                tensors.push_back(crop_resize_patch);//这里其实有一点笨
//                ret = crop_resize(affine_full_image, tensors, boxs, &crop_resize_param);//不支持灰度输出
//
//                uint8_t *gray_addr = crop_resize_patch.mudata<uint8_t>();
//                for (int i = 0; i < patch_mem_size; ++i)
//                    model_input_addr[i * 4] = gray_addr[i];
//
//                //debug看模型输入
////                cv::Mat im = cv::Mat(224, 224, CV_8UC4, model_input_ptr.get()->mudata<uint8_t>());
////                std::vector <cv::Mat> channels(3);
////                cv::split(im, channels);
////                std::string file_name = std::to_string(rotation_angle) + "crop.jpg";
////                cv::imwrite(file_name, channels.at(0));
////
////                struct timeval tv;
////                uint64_t time_last;
////                double time_ms;
////
////                gettimeofday(&tv, NULL);
////                time_last = tv.tv_sec * 1000000 + tv.tv_usec;
//
//                /*run mobile net*/
//                model->run();
//
////                gettimeofday(&tv, NULL);
////                time_last = tv.tv_sec * 1000000 + tv.tv_usec - time_last;
////                time_ms = time_last * 1.0 / 1000;
//
//                /*get output*/
//                std::unique_ptr<const venus::Tensor> output_ptr = model->get_output(0);
//                magik::venus::memcopy(scores, (void *) output_ptr.get()->mudata<float>(), 2 * sizeof(float));
//
//                softmax(scores);
//                voteSystem.updateVote(*scores);
//                vote_score = voteSystem.getCurrentVote();
//
////                std::cout << "direction = " << rotation_angle << "   run time = " << time_ms << "   score = "
////                          << scores->x
////                          << "," << scores->y << "," << (scores->x > scores->y ? "sleep" : "awake") << std::endl;
//                // 结束
//            }
//            detect_face_count++;
//        }
//        if (detect_face_count > 10) {
//            detect_face_count = 0;
//        }
//        roi.x0 = roi_rect.x;
//        roi.y0 = roi_rect.y;
//        roi.x1 = roi_rect.x + roi_rect.width;
//        roi.y1 = roi_rect.y + roi_rect.height;
        roi_nopad = roi;//要传给其他线程
        std::cout << "roi = " << roi.x0 << " " << roi.y0 << " " << roi.x1 << " " << roi.y1 << std::endl;
        int x = static_cast<int>(roi_nopad.x0);//npu的分辨率是960*540
        int y = static_cast<int>(roi_nopad.y0);
        int width = static_cast<int>(roi_nopad.x1 - roi_nopad.x0);
        int height = static_cast<int>(roi_nopad.y1 - roi_nopad.y0);//这里是按照大图算的坐标，得换算回去
        cv::Rect face_roi = rotateFaceBox(cv::Rect(x, y, width, height), rotation_angle, npu_size, padding_size);
        cv::Rect chest_roi = calculateChestBox(cv::Rect(x, y, width, height), rotation_angle, npu_size, padding_size);
        cv::Mat bgr_face = bgr(face_roi);
        cv::Mat yuv_image;
        if (night_flag) {
            skin_detection_result = 1;
        } else {
            if (!bgr_face.empty()) {
                try {
                    cv::cvtColor(bgr_face, yuv_image, cv::COLOR_BGR2YUV);
                    cv::Mat skin_mask;
                    cv::inRange(yuv_image, lower_yuv, upper_yuv, skin_mask);

                    // 计算肤色像素比例
                    float skin_ratio = cv::countNonZero(skin_mask) / static_cast<float>(face_roi.area());

                    // 打印肤色检测结果并更新 skin_detection_result
                    if (skin_ratio > 0.35) {
//                    std::cout << "Skin color detected" << std::endl;
                        skin_detection_result = 1; // 检测到
                    } else {
//                    std::cout << "Skin color not detected" << std::endl;
                        skin_detection_result = -1; // 未检测到
                    }
                }
                catch (const std::exception &e) {
                    std::cerr << "Exception during color conversion: " << e.what() << std::endl;
                    skin_detection_result = 0; // 在异常情况下设置为未检测
                }
            } else {
                skin_detection_result = 1;
            }
        }

//        std::cout << "real_fps_NPU = " << real_fps_NPU << std::endl;
        // 当你想写入或读取NPU_data时：
        {
            std::lock_guard <std::mutex> lock(npu_data_mutex);
            NPU_data.face_ROI = cv::Rect(face_roi.x, face_roi.y, face_roi.width, face_roi.height);//960 -> 960
            NPU_data.chest_ROI = cv::Rect(chest_roi.x, chest_roi.y, chest_roi.width, chest_roi.height);//960 -> 960
            NPU_data.rotation_angle = rotation_angle;
            NPU_data.vote_result = vote_score;
        }
    }

    sample_ivs_facedet_stop(chn_for_npu, facecap_interface
    );

    sample_ivs_facedet_exit(grp_num);

    ret = venus::venus_deinit();
    if (0 != ret) {
        fprintf(stderr,
                "venus deinit failed.\n");
        return
                ret;
    }

    return 0;
}

static int thread_read_raw() {
    /*set CPU affinity*/
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(0, &mask);
    if (sched_setaffinity(0, sizeof(mask), &mask) == -1) {
        printf("warning: could not set CPU affinity, continuing...\n");
    }

    prctl(PR_SET_NAME, "thread_read_raw");
    printf("\nRAW start!");

    IMPISPGETRawiConfig frame_raw;
    memset(&frame_raw, 0, sizeof(frame_raw));
    frame_raw.raw_bit = 8;
    frame_raw.raw_height = raw_size.height;
    frame_raw.raw_width = raw_size.width;

    static Data_of_raw raw_data;

    /*wait until algorithm is ready*/
    while (algorithm_init_done_flag == false)
        usleep(1000 * 1000);

    //cal fps
    struct timeval last;
    struct timeval now;
    gettimeofday(&last, NULL);

    // reading
    for (int frame_idx = 0; run_flag; frame_idx++) {
        /*calculate fps*/
        gettimeofday(&now, NULL);
        float t_s = 1000000 * (now.tv_sec - last.tv_sec) + now.tv_usec - last.tv_usec;
        float real_fps_read_raw = 1000000 / t_s;
        last = now;

        if (!det_angle_flag.load(std::memory_order_acquire)) {
            {
                std::lock_guard <std::mutex> lock(npu_raw_mutex);
                // read video frame raw
                IMP_ISP_GetRaw(IMPVI_MAIN, &frame_raw);
                raw_data.im_raw = cv::Mat(raw_size, CV_8UC1,
                                          (void *) frame_raw.buf.vaddr);//这里可以对比一下npu memcpy和cv::mat构造的速度
                raw_data.raw_FPS = real_fps_read_raw;
                raw_data.frame_idx = frame_idx;

                video_buf_raw.push_back(raw_data);//lock free
            }
        } else {
            video_buf_raw.clear();
        }

        /*  std::cout << "frame_idx = " << frame_idx << " FPS read_raw / pre_proc / algorithm / NPU = " << real_fps_read_raw << " / " << real_fps_pre_proc << " / " << real_fps_algorithm << " / "  << real_fps_NPU; */
//          std::cout << " buffersize RAW / BGR = " << video_buf_raw.size() << " / " << video_buf_bgr.size() << std::endl;
    }

    return 0;
}

// 调整矩形函数
cv::Rect adjust_rect(const cv::Rect &currentRect, const cv::Rect &detectedFaceRect, const cv::Size &boundarySize) {
    // 计算当前矩形和检测到的人脸矩形的中心点
    cv::Point currentCenter = (currentRect.br() + currentRect.tl()) * 0.5;
    cv::Point detectedCenter = (detectedFaceRect.br() + detectedFaceRect.tl()) * 0.5;

    // 确定更新阈值（例如，当前矩形大小的10%）
    int thresholdX = currentRect.width * 0.1;
    int thresholdY = currentRect.height * 0.1;

    // 检查是否需要更新位置或大小
    if (std::abs(currentCenter.x - detectedCenter.x) > thresholdX ||
        std::abs(currentCenter.y - detectedCenter.y) > thresholdY ||
        std::abs(currentRect.width - detectedFaceRect.width) > thresholdX ||
        std::abs(currentRect.height - detectedFaceRect.height) > thresholdY ||
        currentRect.empty()) {
        // 扩大当前矩形的尺寸
        int newWidth = static_cast<int>(detectedFaceRect.width * 1);
        int newHeight = static_cast<int>(detectedFaceRect.height * 1);

        // 根据新的尺寸计算调整后的矩形位置
        int x = detectedCenter.x - newWidth / 2;
        int y = detectedCenter.y - newHeight / 2;

        // 确保新的宽度和高度为偶数
        if (newWidth % 2 != 0) newWidth -= 1;
        if (newHeight % 2 != 0) newHeight -= 1;

        // 确保x和y为偶数
        if (x % 2 != 0) x -= 1;
        if (y % 2 != 0) y -= 1;

        // 创建新的矩形框，并确保其在图像边界内
        cv::Rect dst_rect = cv::Rect(x, y, newWidth, newHeight);
        cv::Rect boundaryRect = cv::Rect(0, 0, boundarySize.width, boundarySize.height);

        // 确保新的矩形框大部分在边界内
        if ((dst_rect & boundaryRect).area() > 0.2 * dst_rect.area())
            return dst_rect & boundaryRect;
        else
            return cv::Rect(0, 0, 0, 0);
    }

    // 否则返回当前矩形
    return currentRect;
}

void set_EXP(int exp) {
    IMPISPAEExprInfo EXP_info;

    IMP_ISP_Tuning_GetAeExprInfo(IMPVI_NUM::IMPVI_MAIN, &EXP_info);

//    std::cout << " exp = " << EXP_info.AeIntegrationTime << " total gain = " << EXP_info.TotalGainDb << " A = "
//              << EXP_info.AeAGain << " D = " << EXP_info.AeDGain << " isp D = " << EXP_info.AeIspDGain << std::endl;

    EXP_info.AeAGain = 1 * 1024;
    EXP_info.AeDGain = 1 * 1024;
    EXP_info.AeIntegrationTime = exp;
//    EXP_info.AeIspDGain = IspD_gain * 1024;
    EXP_info.AeIspDGain = 1 * 1024;
    EXP_info.AeMaxIspDGain = 10 * 1024;
    EXP_info.AeMode = IMPISPTuningOpsType::IMPISP_TUNING_OPS_TYPE_MANUAL;
    EXP_info.AeIntegrationTimeMode = IMPISPTuningOpsType::IMPISP_TUNING_OPS_TYPE_MANUAL;
    EXP_info.AeAGainManualMode = IMPISPTuningOpsType::IMPISP_TUNING_OPS_TYPE_MANUAL;
    EXP_info.AeDGainManualMode = IMPISPTuningOpsType::IMPISP_TUNING_OPS_TYPE_MANUAL;
    EXP_info.AeIspDGainManualMode = IMPISPTuningOpsType::IMPISP_TUNING_OPS_TYPE_MANUAL;//isp d gain 是给人看的 这破玩意完全没有自动调节
    EXP_info.AeMaxIspDGainMode = IMPISPTuningOpsType::IMPISP_TUNING_OPS_TYPE_MANUAL;//最大值手动加大来增加可调范围
    EXP_info.AeIntegrationTimeUnit = IMPISPAEIntegrationTimeUnit::ISP_CORE_EXPR_UNIT_LINE;

    IMP_ISP_Tuning_SetAeExprInfo(IMPVI_NUM::IMPVI_MAIN, &EXP_info);

}

// 计算胸部框函数
cv::Rect calculateChestBox_2(const cv::Rect &faceBox) {
    // 计算人脸框的中心点
    cv::Point2f center(faceBox.x + faceBox.width / 2.0f, faceBox.y + faceBox.height / 2.0f);

    // 定义胸部框的大小和位置
    int chestWidth = faceBox.width * 2;
    int chestHeight = faceBox.height * 2;
    cv::Point2f chestCenter(center.x, center.y);

    // 创建胸部框
    cv::Rect chestBox(chestCenter.x - chestWidth / 2.0f, chestCenter.y - chestHeight / 2.0f, chestWidth, chestHeight);

    return chestBox;
}

static int thread_pre_proc() {
    /*set CPU affinity*/
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(0, &mask);
    if (sched_setaffinity(0, sizeof(mask), &mask) == -1) {
        printf("warning: could not set CPU affinity, continuing...\n");
    }

    prctl(PR_SET_NAME, "thread_pre_proc");
    printf("\nDB start!");

    PIDController pid_controller(0.5, 0.01, 0.01); // PID 控制器参数

    static Data_of_raw raw_data;
    static Data_of_bgr bgr_data;
    uchar *buffer = new uchar[960 * 540 * 3]; // 输出图像尺寸
    static cv::Rect face_roi = cv::Rect(0, 0, 0, 0);
    static cv::Rect chest_roi = cv::Rect(0, 0, 0, 0);
    int angle = -1;
    float votescore = -2;//意义不明的-2

    cv::Rect face_rect, chest_rect;
    cv::Mat face_im, chest_im;

    while (run_flag) {
        if (video_buf_raw.empty()) {
            usleep(1000); // 1 millisecond
        } else {
            // calculate FPS
            double t_begin = (double) cv::getTickCount();

            // read data from buffer
            video_buf_raw.pop_front(raw_data);//read buffer

            {
                std::lock_guard <std::mutex> lock(npu_data_mutex);
                face_roi = cv::Rect(NPU_data.face_ROI.x, NPU_data.face_ROI.y, NPU_data.face_ROI.width,
                                    NPU_data.face_ROI.height);
                chest_roi = cv::Rect(NPU_data.chest_ROI.x, NPU_data.chest_ROI.y, NPU_data.chest_ROI.width,
                                     NPU_data.chest_ROI.height);
                angle = NPU_data.rotation_angle;
                votescore = NPU_data.vote_result;
            }

            if (!face_roi.empty() && (angle != -1)) {
                face_rect = adjust_rect(face_rect, face_roi, raw_size);
                chest_rect = adjust_rect(chest_rect, chest_roi, raw_size);

                bgr_data.raw_FPS = real_fps_algorithm;
                bgr_data.frame_idx = raw_data.frame_idx;
                bgr_data.votescore = votescore;
                bgr_data.face = face_rect;
                bgr_data.chest = chest_rect;
                if (!(face_rect).empty()) {
                    cv::Mat face_raw = raw_data.im_raw(face_rect & raw_imageRect).clone();//获取连续内存
                    raw2bgr(face_raw, face_raw.rows, face_raw.cols, buffer);
                    cv::Mat face_bgr = cv::Mat(face_raw.rows >> 1, face_raw.cols >> 1, CV_8UC3, buffer);
                    cv::resize(face_bgr, face_im, algorithm_size, cv::INTER_AREA);
                    bgr_data.im_face = face_im;

                    int exp = pid_controller.compute_new_exp(face_bgr, cv::Rect(0, 0, face_bgr.cols, face_bgr.rows),
                                                             raw_data.frame_idx, false);//不用全图
                    set_EXP(exp);
                    if (night_flag)
                        openHCG(true);
                    else
                        openHCG(false);
                    bgr_data.exposure_time = exp;
                }

                if (!(chest_rect.empty())) {
                    cv::Mat chest_raw = raw_data.im_raw(chest_rect & raw_imageRect).clone();//获取连续内存
                    raw2gray(chest_raw, chest_raw.rows, chest_raw.cols, buffer);
                    cv::Mat chest_gray = cv::Mat(chest_raw.rows >> 1, chest_raw.cols >> 1, CV_8UC1, buffer);
                    cv::resize(chest_gray, chest_im, algorithm_size, cv::INTER_NEAREST);
                    bgr_data.im_chest = chest_im;
                }

                if (!face_im.empty() || !chest_im.empty()) {
                    video_buf_bgr.push_back(bgr_data.clone());//lock free!
                    if (video_buf_bgr.size() > 5)
                        video_buf_bgr.pop_front(bgr_data);
                }
            } else {
                face_rect = cv::Rect(0, 0, 0, 0);
                if (!night_flag.load(std::memory_order_acquire)) {
                    int exp = pid_controller.compute_new_exp(raw_data.im_raw, cv::Rect(0, 0, 0, 0), raw_data.frame_idx,
                                                             true);//白天没人就用全图
                    set_EXP(exp);
                    bgr_data.exposure_time = exp;
                } else
                    set_Auto_EXP();//夜视全图我搞不定
            }

            // calculate FPS
            double t_end = (double) cv::getTickCount();
            double t_s = (t_end - t_begin) / cv::getTickFrequency();
            real_fps_pre_proc = 1 / t_s;
        }
    }

    return 0;
}

// 打包版本号函数
unsigned int pack_version(unsigned char major, unsigned char minor, unsigned char patch, unsigned char build) {
    return ((unsigned int) major << 24) | ((unsigned int) minor << 16) | ((unsigned int) patch << 8) |
           (unsigned int) build;
}

static int thread_algorithm() {
    /*set CPU affinity*/
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(1, &mask); // Set affinity to cpu1
    if (sched_setaffinity(0, sizeof(mask), &mask) == -1) {
        printf("warning: could not set CPU affinity, continuing...\n");
    }

    prctl(PR_SET_NAME, "thread_algorithm");
    printf("\nDET start!");

    //plug
    IBABY_MsgBreathResp_V7 ibaby123;
    memset(&ibaby123, 0, sizeof(ibaby123));//没有这个会导致无法传输的bug

    uint pack_idx = 0;

    // parallelizaiton
    breath bre(algorithm_size, fps);
    pulse pul(algorithm_size, fps);

#ifndef APP
    socket_client video_client(PORT_of_video, "192.168.3.122");
#endif
    static Data_of_bgr bgr_data;
    cv::Rect face_roi = cv::Rect(0, 0, 0, 0);
    cv::Rect chest_roi = cv::Rect(0, 0, 0, 0);
    float vote_score;
    float det;
    DataProcessor
    HRProcessor(fps * 10);
    DataProcessor
    RRProcessor(fps * 5);
    DataProcessor
    ACTProcessor(fps * 5);

    algorithm_init_done_flag.store(true, std::memory_order_release);

#ifdef LOG
    DataLogger logger("/mnt/sd/log/");
#endif // LOG

    while (run_flag.load(std::memory_order_acquire)) {
        // check
        if (video_buf_bgr.empty()) {
            usleep(1000); // 1 millisecond
        } else {
            // calculate FPS
            double t_begin = (double) cv::getTickCount();

            // read data from buffer
            video_buf_bgr.pop_front_clone(bgr_data);


            if (!det_angle_flag.load(std::memory_order_acquire)) {

//                breath_info bi = bre.gen_breath(bgr_data.im_chest, algorithm_imageRect);
                breath_info bi = bre.detect(bgr_data.im_chest, algorithm_imageRect);

                //breath_info bi;
                pulse_info pi = pul.detect(bgr_data.im_face, algorithm_imageRect, night_flag);

                ACTProcessor.addDataPoint(bi.activity_signal.back());
                HRProcessor.addDataPoint(pi.heartrate);
                RRProcessor.addDataPoint(bi.breath_rates.back());

                face_roi = bgr_data.face;
                chest_roi = bgr_data.chest;
                vote_score = bgr_data.votescore;
                float skin_result = skin_detection_result; // 获取肤色检测结果

                if (face_roi.empty())//这个没用了
                {
                    memset(&ibaby123, 0, sizeof(ibaby123));
                } else {
                    ibaby123.is_on_bed = 1;
#ifdef APP
                    ibaby123.face_x = static_cast<float>(face_roi.x) * 1.325;
                    ibaby123.face_y = static_cast<float>(face_roi.y) * 1.325;
                    ibaby123.face_w = static_cast<float>(face_roi.width) * 1.325;
                    ibaby123.face_h = static_cast<float>(face_roi.height) * 1.325;
                    ibaby123.chest_x = static_cast<float>(chest_roi.x) * 1.325;
                    ibaby123.chest_y = static_cast<float>(chest_roi.y) * 1.325;
                    ibaby123.chest_w = static_cast<float>(chest_roi.width) * 1.325;
                    ibaby123.chest_h = static_cast<float>(chest_roi.height) * 1.325;

#else
                    ibaby123.face_x = static_cast<float>(face_roi.x);
                    ibaby123.face_y = static_cast<float>(face_roi.y);
                    ibaby123.face_w = static_cast<float>(face_roi.width);
                    ibaby123.face_h = static_cast<float>(face_roi.height);
#endif // APP

                    ibaby123.avg_act = vote_score;

                    // 设定计数器的上下限
                    if (night_flag || bre.motion > 1) {
                        det = 1; // 直接置为1
                    } else {
                        if (pul.smoothed_ratio < ratio_threshold || skin_result == -1) {
                            live_counter--; // 不活跃，计数器减1
                        } else {
                            live_counter++; // 活跃，计数器加1
                        }

                        // 限制计数器在上下限范围内
                        if (live_counter > LIVE_UPPER_LIMIT) {
                            live_counter = LIVE_UPPER_LIMIT;
                        } else if (live_counter < LIVE_LOWER_LIMIT) {
                            live_counter = LIVE_LOWER_LIMIT;
                        }

                        // 检查计数器是否超过阈值
                        if (live_counter > live_threshold) {
                            det = 1; // 超过阈值后的最终结果
                        } else if (live_counter < -live_threshold) {
                            det = -1; // 低于负阈值后的最终结果
                        }
                    }
                    ibaby123.vote = det;

                    if (!bi.breath_signal.empty()) {
                        ibaby123.bpm_value = int(bi.breath_rates.back()) == 0 ? int(bi.breath_rates.back()) : int(
                                RRProcessor.calculateAverage());

                        ibaby123.bpm_pp = bi.breath_signal.back();
                        ibaby123.activity = bi.activity_signal.back();
                        // 设定计数器的上下限
                        if (vote_score != -2) {
                            if (vote_score > 0 || ACTProcessor.calculateAverage() > 3) {
                                sleep_counter++; // 增加计数器
                            } else {
                                sleep_counter--; // 减少计数器
                            }
                        } else {
                            if (ACTProcessor.calculateAverage() > 3) {
                                sleep_counter++; // 增加计数器
                            } else {
                                sleep_counter--; // 减少计数器
                            }
                        }

                        // 限制计数器在上下限范围内
                        if (sleep_counter > SLEEP_UPPER_LIMIT) {
                            sleep_counter = SLEEP_UPPER_LIMIT;
                        } else if (sleep_counter < SLEEP_LOWER_LIMIT) {
                            sleep_counter = SLEEP_LOWER_LIMIT;
                        }

                        // 检查计数器是否超过阈值
                        if (sleep_counter > sleep_threshold) {
                            ibaby123.sleep_score = 2; // 超过阈值后的最终结果
                        } else if (sleep_counter < -sleep_threshold) {
                            ibaby123.sleep_score = 1; // 低于负阈值后的最终结果
                        }
                    } else {
                        ibaby123.bpm_pp = 0.0f;
                    }

                    if (pi.ppg_signal.size() == 150) {
                        ibaby123.pul_value = pi.heartrate == 0 ? pi.heartrate : int(HRProcessor.calculateAverage());

                        memcpy(ibaby123.pul_pp, (float *) (pi.ppg_signal.data()), PPG_size * sizeof(float));
                    }
                }

                ibaby123.timestamp = cv::getTickCount() / cv::getTickFrequency();
                ibaby123.fps = bgr_data.raw_FPS;
                ibaby123.buffer_size = static_cast<unsigned int>(video_buf_bgr.size());
                ibaby123.sequence_number = static_cast<unsigned int>(pack_idx++);
                ibaby123.exposure_time = static_cast<unsigned short>(bgr_data.exposure_time);
                unsigned char major = 24;
                unsigned char minor = 8;
                unsigned char patch = 13;
                unsigned char build = 2;
                // 打包版本号
                unsigned int packed_version = pack_version(major, minor, patch, build);
                ibaby123.version = packed_version;
#ifdef LOG
                FrameData frame_data(ibaby123.bpm_value, ibaby123.pul_value, ibaby123.activity, ibaby123.sleep_score, ibaby123.is_on_bed);
                logger.accumulateAndProcessFrameData(frame_data);
                NotifyOverFile(logger.getAndClearProcessedFiles());
#endif
            } else {
                memset(&ibaby123, 0, sizeof(ibaby123));
            }

#ifndef APP
            data_to_pc.frame_idx = bgr_data.frame_idx;

            memcpy(data_to_pc.im_bgr, bgr_data.im_face.data, bgr_length);
            memcpy(&(data_to_pc.data_pack), &ibaby123, sizeof(ibaby123));
            video_client.send_data((char *) (&data_to_pc), sizeof(data_to_pc));
#else
            OnP2pWriteBreathe((uint8_t*)&ibaby123, sizeof(ibaby123));
#endif

            // calculate FPS
            double t_end = (double) cv::getTickCount();
            double t_s = (t_end - t_begin) / cv::getTickFrequency();
            real_fps_algorithm = 1 / t_s;
//            std::cout << "time:  " << t_s * 1000 << " ms" << std::endl;
        }
    }
#ifndef APP
    video_client.socket_close();
#endif
    return 0;
}

int main(int argc, char *argv[]) {
    run_flag = true;

    int ret = 0;
    uint fps_num = fps, fps_den = 1;

    /* Step.1 System init */
    ret = sample_system_init();
    if (ret < 0) {
        IMP_LOG_ERR(TAG, "IMP_System_Init() failed\n");
        return -1;
    }

    IMP_ISP_Tuning_SetSensorFPS(IMPVI_NUM(0), &fps_num, &fps_den);

    /* Step.2 FrameSource init */
    IMPFSChnAttr fs_chn_attr;
    memset(&fs_chn_attr, 0, sizeof(IMPFSChnAttr));
    fs_chn_attr.pixFmt = PIX_FMT_NV12;

    fs_chn_attr.outFrmRateNum = fps_num;
    fs_chn_attr.outFrmRateDen = fps_den;

    fs_chn_attr.nrVBs = 3;//buffer里只有一张图 可以保证每张图地址不变 现在是3张了 不重要 图一乐
    fs_chn_attr.type = FS_PHY_CHANNEL;

    fs_chn_attr.crop.enable = 0;//没用
    fs_chn_attr.crop.top = 0;
    fs_chn_attr.crop.left = 0;
    fs_chn_attr.crop.width = raw_size.width;
    fs_chn_attr.crop.height = raw_size.height;

    fs_chn_attr.scaler.enable = 0;//没用
    fs_chn_attr.scaler.outwidth = raw_size.width;
    fs_chn_attr.scaler.outheight = raw_size.height;

    fs_chn_attr.picWidth = raw_size.width;
    fs_chn_attr.picHeight = raw_size.height;

    //ret = sample_framesource_init(chn_for_npu, &fs_chn_attr);
    ret = sample_framesource_init(0, &fs_chn_attr);
    ret = sample_framesource_init(1, &fs_chn_attr);
    ret = sample_framesource_init(2, &fs_chn_attr);
    if (ret < 0) {
        IMP_LOG_ERR(TAG, "FrameSource init failed\n");
        return -1;
    }

    //ret = sample_framesource_streamon(chn_for_npu);
    ret = sample_framesource_streamon(0);
    ret = sample_framesource_streamon(1);
    ret = sample_framesource_streamon(2);
    if (ret < 0) {
        IMP_LOG_ERR(TAG, "ImpStreamOn failed\n");
        return -1;
    }

    /* Now start threads */
    // 启动一个新线程来处理客户端连接和消息
    /* std::thread server_thread([&server]() {
         server.run();
         });
     server_thread.detach();*/


    IMP_ISP_EnableTuning();//允许调整曝光

    std::thread *FACE = new std::thread(&thread_NPU);
    std::thread *RAW = new std::thread(&thread_read_raw);
    std::thread *PROC = new std::thread(&thread_pre_proc);
    std::thread *EXP = new std::thread(&thread_exposure);
    thread_algorithm();
    //thread_NPU();
    ret = sample_framesource_streamoff(chn_for_npu);
    if (ret < 0) {
        IMP_LOG_ERR(TAG, "FrameSource StreamOff failed\n");
        return -1;
    }

    ret = sample_framesource_exit(chn_for_npu);
    if (ret < 0) {
        IMP_LOG_ERR(TAG, "FrameSource(%d) exit failed\n", chn_for_npu);
        return -1;
    }

    ret = sample_system_exit();
    if (ret < 0) {
        IMP_LOG_ERR(TAG, "sample_system_exit() failed\n");
        return -1;
    }

    return 0;
}

/*使用APP时会调用下面的*/
#pragma mark - plugin

const char *GetPluginInfo() {
    return "Breath";
}

int GetPluginVer() {
    return 10000;
}

void OnPluginUnInit() {

}

typedef enum {
    IBABY_IOTYPE_REQ_BREATHE_CLOSE = 0x0152D,
    IBABY_IOTYPE_REQ_BREATHE_OPEN_V2 = 0x0a042,
    IBABY_IOTYPE_REQ_BREATHE_ON = 0x0a043,
    IBABY_IOTYPE_REQ_BREATHE_OFF = 0x0a044,

    IBABY_IOTYPE_REQ_BREATHE_night = 0xFFFF1,
    IBABY_IOTYPE_REQ_BREATHE_day = 0xFFFF0,
} IBABY_ENUM_MSGTYPE;

int OnBreatheCmd(int cmd) {
    if (cmd == IBABY_IOTYPE_REQ_BREATHE_OPEN_V2) {
        //if (run_flag == false)//如果没开算法
        //{

        //    run_flag = true;
        //    algorithm_init_done_flag = false;

        //    IMP_ISP_EnableTuning();//允许调整曝光

        //    /*开所有线程*/
        //    std::thread* FACE = new std::thread(&thread_NPU);
        //    std::thread* RAW = new std::thread(&thread_read_raw);
        //    std::thread* PROC = new std::thread(&thread_pre_proc);
        //    std::thread* DETE = new std::thread(&thread_algorithm);
        //    
        //}
        //else
        //{
        //    run_flag = true;
        //}
    }

/*上面是开APP，下面是关APP*/

    else if (cmd == IBABY_IOTYPE_REQ_BREATHE_CLOSE) {
        //run_flag = false;
    } else if (cmd == IBABY_IOTYPE_REQ_BREATHE_day) {
        night_flag = false;
        openHCG(false);
        std::cout << "DayLight" << std::endl;
    } else if (cmd == IBABY_IOTYPE_REQ_BREATHE_night) {
        night_flag = true;
        openHCG(true);
        std::cout << "Night mode" << std::endl;
    }
    return 0;
}

FpOnP2pWriteBreathe fpOnP2pWriteBreathe = 0;
FpOnFileNotity fpOnFileNotity;

void OnP2pWriteBreathe(uint8_t *data, int len) {
    if (fpOnP2pWriteBreathe)
        fpOnP2pWriteBreathe(-1, data, len);

//    printf("P2pw %u\n", fpOnP2pWriteBreathe);
}

void NotifyOverFile(std::vector <std::string> tmp) {
    if (!tmp.empty()) {
        for (const auto &name: tmp) {
            fpOnFileNotity(name.c_str());
            std::cout << "***************************** file name = " << name << "*****************************"
                      << std::endl;
        }
    }
}

extern "C"
{
int __attribute__((visibility("default"))) OnPluginInit(PluginInfo *plugin) {
    run_flag = true;
    algorithm_init_done_flag = false;

    IMP_ISP_EnableTuning();//允许调整曝光

    /*开所有线程*/
    std::thread *FACE = new std::thread(&thread_NPU);
//    std::thread *RAW = new std::thread(&thread_read_raw);
//    std::thread *PROC = new std::thread(&thread_pre_proc);
    std::thread *EXP = new std::thread(&thread_exposure);
//    std::thread *DETE = new std::thread(&thread_algorithm);

    //  printf("--------\n");
    plugin->fpGetPluginInfo = GetPluginInfo;
    plugin->fpGetPluginVer = GetPluginVer;
    plugin->fpOnBreatheCmd = OnBreatheCmd;
    fpOnP2pWriteBreathe = plugin->fpOnP2pWriteBreathe;
    fpOnFileNotity = plugin->fpOnFileNotity;
    plugin->fpOnPluginUnInit = OnPluginUnInit;
    //
    return 1;
}
}
