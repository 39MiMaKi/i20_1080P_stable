//
// Created by rfv56 on 2024/8/14.
//

#include "utils.h"
#include "AlgoOverrideCfgData.h"

extern std::atomic<bool> night_flag; // 确保内存对齐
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
    int chestWidth = faceBox.width * 4;
    int chestHeight = faceBox.height * 4;
    cv::Point2f chestCenter(center.x, center.y);

    // 计算旋转后的胸部框中心点
    cv::Point2f rotatedCenter = rotatePoint(chestCenter, angle, paddingSize);

    // 创建新的旋转后的胸部框
    cv::Rect rotatedChestBox(rotatedCenter.x - chestWidth / 2.0f, rotatedCenter.y - chestHeight / 2.0f, chestWidth,
                             chestHeight);

    rotatedChestBox = UnpadRect(rotatedChestBox, imageSize, paddingSize);

    return rotatedChestBox;
}

cv::Rect calculateChestBox(const cv::Rect &face_rect) {
    // 直接使用面部矩形框的位置和大小来生成胸部矩形框，并将其扩大四倍
    cv::Rect chest_rect = face_rect;
    chest_rect.width *= 4;
    chest_rect.height *= 4;

    // 确保胸部矩形框的中心点与面部矩形框的中心点一致
    cv::Point faceCenter = (face_rect.br() + face_rect.tl()) * 0.5;
    int chest_x = faceCenter.x - chest_rect.width / 2;
    int chest_y = faceCenter.y - chest_rect.height / 2;

    chest_rect = cv::Rect(chest_x, chest_y, chest_rect.width, chest_rect.height);
    // 注意这里要保证输出是偶数尺寸和位置
    return chest_rect;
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

void softmax(cv::Point2f *point) {//这个可以换成君正自己的
    float exp_x = std::exp(point->x);
    float exp_y = std::exp(point->y);
    float sum = exp_x + exp_y;

    point->x = exp_x / sum;
    point->y = exp_y / sum;
}

int openHCG(bool open) {
//    std::cout << "openHCG" << std::endl;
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

int readHCG() {
    const char *command = "echo r sen_reg 0x3030 > /proc/jz/isp/isp-w00";
    const char *filepath = "/proc/jz/isp/isp-w00";

    // 执行 echo 命令
    system(command);

    // 打开文件读取寄存器值
    std::ifstream file(filepath);
    if (!file) {
        std::cerr << "无法打开文件: " << filepath << std::endl;
        return 1;
    }

    std::string line;
    std::string value_str;
    while (std::getline(file, line)) {
        // 查找包含 "value:" 的行
        size_t pos = line.find("value:");
        if (pos != std::string::npos) {
            // 提取 "value:" 后的值
            value_str = line.substr(pos + 6); // 6 是 "value:" 的长度

            // 查找逗号的位置并截取之前的部分
            size_t comma_pos = value_str.find(',');
            if (comma_pos != std::string::npos) {
                value_str = value_str.substr(0, comma_pos);
            }

            // 去除可能的前后空格
            value_str.erase(0, value_str.find_first_not_of(" \t"));
            value_str.erase(value_str.find_last_not_of(" \t") + 1);
            break;
        }
    }
    file.close();
    // 将字符串转换为数字类型
    if (!value_str.empty()) {
        uint32_t value_num;
        std::stringstream ss;
        ss << std::hex << value_str; // 将字符串解释为十六进制
        ss >> value_num;
        return value_num;
    } else {
        std::cerr << "未找到寄存器的 value 值" << std::endl;
        return 0;
    }
}

float Auto_IspD_gain_control(cv::Mat gray) {
    static float currentGain = 1.0; // ��ǰ����ֵ
    const float minGain = 1.0f; // �������Сֵ
    const float maxGain = 10.0f; // ��������ֵ
    const float targetBrightness = night_flag.load(std::memory_order_acquire) ? 120 : 120;
    const float threshold = 20.0f; // ���ȵ�����ֵ

    // ����ֱ��ͼ
    int histSize = 256;
    float range[] = {0, 256};
    const float *histRange = {range};
    cv::Mat hist;
    cv::calcHist(&gray, 1, 0, cv::Mat(), hist, 1, &histSize, &histRange, true, false);

    // �����Ȩƽ������
    float weightedSum = 0;
    int totalPixels = gray.rows * gray.cols;
    for (int i = 0; i < histSize; ++i) {
        weightedSum += i * hist.at<float>(i);
    }
    float averageBrightness = weightedSum / totalPixels;
//    std::cout << "averageBrightness:  " << averageBrightness << std::endl;
    // ���ݼ�Ȩƽ��������Ŀ�����ȵĲ�ֵ�����Ƿ��������
    if (std::abs(averageBrightness - targetBrightness) > threshold) {
        if (averageBrightness < targetBrightness) {
            currentGain += 0.2; // ������������
        } else {
            currentGain -= 0.2; // ���Լ�������
        }
    }

    // ��������ֵ�ں���ķ�Χ��
    currentGain = std::max(minGain, std::min(currentGain, maxGain));

    return currentGain;
}

void set_EXP(int exp, int current_brightness) {
    IMPISPAEExprInfo EXP_info;

    IMP_ISP_Tuning_GetAeExprInfo(IMPVI_NUM::IMPVI_MAIN, &EXP_info);
//    if (!night_flag){
//        if (current_brightness > 120) {
//            openHCG(false);
//        } else if (current_brightness < 60 && EXP_info.AeAGain > 3800 && exp == 7496) {
//            openHCG(true);
//        }
//    }

//    if (EXP_info.AeAGain < 4212)
//        EXP_info.AeAGain = EXP_info.AeAGain + 256;
//    else
//        EXP_info.AeAGain = 4352;
//    if (EXP_info.AeAGain < 17000)
//        EXP_info.AeAGain = EXP_info.AeAGain + 1024;
//    else
//        EXP_info.AeAGain = 18475;

//    std::cout << " exp = " << EXP_info.AeIntegrationTime << " total gain = " << EXP_info.TotalGainDb << " A = "
//              << EXP_info.AeAGain << " D = " << EXP_info.AeDGain << " isp D = " << EXP_info.AeIspDGain <<               std::endl;
//    std::cout << "currentBrightness:  " << current_brightness << std::endl;
    EXP_info.AeDGain = 1 * 1024;
    EXP_info.AeIntegrationTime = exp;
    EXP_info.AeIspDGain = 1 * 1024;
    EXP_info.AeMaxIspDGain = 10 * 1024;
    EXP_info.AeMode = IMPISPTuningOpsType::IMPISP_TUNING_OPS_TYPE_MANUAL;
    EXP_info.AeIntegrationTimeMode = IMPISPTuningOpsType::IMPISP_TUNING_OPS_TYPE_MANUAL;
    EXP_info.AeAGainManualMode = IMPISPTuningOpsType::IMPISP_TUNING_OPS_TYPE_MANUAL;
    EXP_info.AeDGainManualMode = IMPISPTuningOpsType::IMPISP_TUNING_OPS_TYPE_MANUAL;
    EXP_info.AeIspDGainManualMode = IMPISPTuningOpsType::IMPISP_TUNING_OPS_TYPE_MANUAL;//isp d gain 是给人看的 这破玩意完全没有自动调节
    EXP_info.AeMaxIspDGainMode = IMPISPTuningOpsType::IMPISP_TUNING_OPS_TYPE_MANUAL;//最大值手动加大来增加可调范围
    EXP_info.AeIntegrationTimeUnit = IMPISPAEIntegrationTimeUnit::ISP_CORE_EXPR_UNIT_LINE;

    IMP_ISP_Tuning_SetAeExprInfo(IMPVI_NUM::IMPVI_MAIN, &EXP_info
    );

}

void set_Auto_EXP() {
    IMPISPAEExprInfo EXP_info;

    IMP_ISP_Tuning_GetAeExprInfo(IMPVI_NUM::IMPVI_MAIN, &EXP_info);

//    std::cout << " exp = " << EXP_info.AeIntegrationTime << " total gain = " << EXP_info.TotalGainDb << " A = "
//              << EXP_info.AeAGain << " D = " << EXP_info.AeDGain << " isp D = " << EXP_info.AeIspDGain << std::endl;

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


// 打包版本号函数
unsigned int pack_version(unsigned char major, unsigned char minor, unsigned char patch, unsigned char build) {
    return ((unsigned int) major << 24) | ((unsigned int) minor << 16) | ((unsigned int) patch << 8) |
           (unsigned int) build;
}


float calculateWeightedStd(const std::unordered_map<int, int> &peak_counts) {
    if (peak_counts.empty()) return 0.0f;

    float sum = 0, sum_sq = 0;
    int total_count = 0;

    for (const auto &peak : peak_counts) {
        int value = peak.first;
        int count = peak.second;
        sum += value * count;
        sum_sq += value * value * count;
        total_count += count;
    }

    float mean = sum / total_count;
    float variance = (sum_sq / total_count) - (mean * mean);

    return std::sqrt(variance);
}

cv::Rect mapFaceRectToResized(const cv::Rect& face_rect, const cv::Rect& chest_rect, const cv::Size& target_size) {
    // 相对位置
    int rel_x = face_rect.x - chest_rect.x;
    int rel_y = face_rect.y - chest_rect.y;

    // 缩放比例
    float scale_x = static_cast<float>(target_size.width) / chest_rect.width;
    float scale_y = static_cast<float>(target_size.height) / chest_rect.height;

    // 映射后的位置
    int resized_x = static_cast<int>(rel_x * scale_x);
    int resized_y = static_cast<int>(rel_y * scale_y);
    int resized_w = static_cast<int>(face_rect.width * scale_x);
    int resized_h = static_cast<int>(face_rect.height * scale_y);

    return cv::Rect(resized_x, resized_y, resized_w, resized_h);
}

// 将归一化ROI坐标转换为像素坐标
cv::Rect convertNormalizedRoiToPixel(const IBABY_Rect& normalized_roi, const cv::Size& image_size) {
    if (normalized_roi.width > 0 && normalized_roi.height > 0) {
        int x = static_cast<int>(normalized_roi.x * image_size.width);
        int y = static_cast<int>(normalized_roi.y * image_size.height);
        int width = static_cast<int>(normalized_roi.width * image_size.width);
        int height = static_cast<int>(normalized_roi.height * image_size.height);
        return cv::Rect(x, y, width, height);
    } else {
        return cv::Rect(0, 0, 0, 0);
    }
}